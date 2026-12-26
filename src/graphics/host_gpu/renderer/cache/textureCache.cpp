#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/alignment.h"
#include "common/experiments.h"
#include "graphics/host_gpu/renderer/nativeIndirect.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/depthAliasLog.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/frameBreakdown.h"
#include "graphics/host_gpu/renderer/frameDump.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

namespace {
[[nodiscard]] bool DepthGrowRecreate() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DEPTH_GROW_RECREATE");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}


constexpr uint64_t NumFramesBeforeRemoval = 32;
// Largest GPU-written tiled image (in texels) that is written back to guest memory on submit.
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;

// KYTY_READBACK_STILLS=0 leaves large linear images to --readback-linear-images.
bool ReadbackStillsEnabled() {
	const char* value = std::getenv("KYTY_READBACK_STILLS");
	return value == nullptr || value[0] != '0';
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                  vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : code == 0x20) {
		// Register clears belong to the color buffer; the texture pipe cannot decode them.
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodeRegisterColorClear(format, static_cast<uint32_t>(metadata.clear_word),
		                                static_cast<uint32_t>(metadata.clear_word >> 32u),
		                                clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	// DCC clear decoding clamps missing lanes before applying the format swizzle.
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

// KYTY_PANELTRACE (panel lifecycle probe branch D + composite300 + board301, log-only,
// default on,
// KYTY_PANELTRACE=0 kills it): #297 acquitted draw state -- the crest is
// drawn into the board panel (1024x512 R8G8B8A8Unorm, one guest address all
// session) with state field-identical to shift-bar good draws, yet the
// playing-team slots render blank (boards 75 defective / 0 clean). The
// fault is downstream of the compose draw: a clear/overwrite after compose,
// sampling before compose completes, stale host panel content (upload over
// compose, refresh on dirty bits), or the display composite elsewhere.
// #299 branch 4 acquitted the lifecycle at state level (one board address
// 0x1191930000 all session, no upload/copy/delete, refresh skip_clean,
// constant backing/view, first cycle compose->bind_tex->clear->compose)
// but panel_tex=0 on all 8546 draw lines: the final composite sampling
// the board panel into the main RT was unlogged, and dedup left
// steady-state ordering unproven. #300 adds (a) composite draw logging
// in renderDraw.cpp and (b) a no-dedup board-class ordering ring here
// and in the draw TU. #300 r1: composite distinct cap hit by scene
// churn (board_tex 530/20000 pre-cap), ring windows tick-disjoint,
// sampling not acquitted. #301: board_composite own budget + small-
// quad scene qualifier (draw TU), generation-synchronized ring dumps
// (shared counter in experiments.h; this TU dumps after the first
// board push past a draw-requested generation), content hash kept.
// This probe logs every lifecycle event of the panel family in the texture
// cache (clear, materialized color clear, copy, refresh outcome,
// initialize/upload, download enqueue, texture/render-target binds with
// pre-refresh state and returned view, insert/delete/free) with the
// scheduler tick, so one session orders compose vs clear vs sample vs
// upload for the exact panel address on a defective board. The draw side
// (renderDraw.cpp, src=draw) logs panel-target draws on the same tick.
// Predicate first everywhere: family check before enabled check, lock,
// hash, or printf. State bits: 1 cpu-dirty, 2 maybe-cpu-dirty,
// 4 buffer-modified, 8 gpu-modified, 16 registered, 32 usage render-target,
// 64 usage texture, 128 usage storage, 256 usage depth, 512 usage video-out,
// 1024 needs-rebind, 2048 download-still. Metadata kind: 0 none, 1 htile,
// 2 dcc, 3 cmask. No rendering behaviour changes: reads only.
// NHL27PANELTRACE pure core (panel lifecycle probe branch D + composite300 +
// board301: board-tex-priority composite budget, small-quad scene qualifier,
// generation-synchronized ring dumps, after #300 cap-hit + disjoint rings).
// This text is
// inserted verbatim into both textureCache.cpp (src=cache) and renderDraw.cpp
// (src=draw); each TU owns its own dedup table and sequence, and the shared
// scheduler tick correlates the two streams. Fixture includes this file
// directly, so what is tested is what ships.
//
// Panel family v2 (#298 gate flood): R8G8B8A8Unorm/Srgb, extent
// 512..1024 x 256..512. v1's 512..2048x256..1024 admitted the 1708x960
// main render target (5834 of 9399 cache lines in 4m45s, one address
// 4945) and repeat lines were 7694 of 12397. Board panel 1024x512 was
// only 266 lines. v2 keeps board extent plus 512-class hub comparison,
// excludes main RT / 1024x1024 / 2048 lanes by construction.
// Format codes: 1 R8G8B8A8Unorm, 2 R8G8B8A8Srgb, 0 anything else.
[[nodiscard]] constexpr bool PanelTraceFamily(int format_code, uint32_t width, uint32_t height) {
	return (format_code == 1 || format_code == 2) && width >= 512u && width <= 1024u &&
	       height >= 256u && height <= 512u;
}

// Board class (#300 ring + board_tex flag): exactly the board panel extent
// 1024x512 R8G8B8A8 (Unorm/Srgb codes 1/2). Narrower than the family on
// purpose: the ordering ring is board-only so hub churn cannot evict the
// board sequence, and board_tex names the exact panel #297/#299 convicted.
[[nodiscard]] constexpr bool PanelTraceBoardClass(int format_code, uint32_t width, uint32_t height) {
	return (format_code == 1 || format_code == 2) && width == 1024u && height == 512u;
}

[[nodiscard]] constexpr uint64_t PanelTraceHash(uint64_t seed, uint64_t value) {
	uint64_t hash = seed ^ value;
	hash *= 0x100000001b3ull;
	return hash ^ (hash >> 29u);
}

// Event classes: budgets are per class so a flood in one (bind/refresh
// repeats in navigation) cannot starve another (clear/copy/lifecycle).
enum PanelTraceClass : int {
	PanelTraceDraw = 0,
	PanelTraceClear,
	PanelTraceMaterialize,
	PanelTraceCopy,
	PanelTraceRefresh,
	PanelTraceInitialize,
	PanelTraceUpload,
	PanelTraceDownload,
	PanelTraceBindTex,
	PanelTraceBindRt,
	PanelTraceLifecycle,
	PanelTraceComposite,
	PanelTraceBoardComposite,
	PanelTraceClassCount,
};

inline const char* PanelTraceClassName(int cls) {
	static const char* names[PanelTraceClassCount] = {
	    "draw",     "clear",    "materialize", "copy",      "refresh", "initialize",
	    "upload",   "download", "bind_tex",    "bind_rt",   "lifecycle", "composite",
    "board_composite",
	};
	return cls >= 0 && cls < PanelTraceClassCount ? names[cls] : "?";
}

// Per-class dedup budgets (#301). #300: the single composite class hit
// its 20000 distinct cap ~55 min in; 18712/20000 lines were >1000-vertex
// scene draws binding a 512x512 panel-family texture (~440 distinct/min
// churn), board_tex composite only 530/20000, and game-2 board episodes
// fell post-cap. So board composite (exact 1024x512 bound, non-panel RT)
// gets its OWN budget (distinct 20000 / class 30000 / repeat 3000) that
// scene churn cannot spend, and the remaining scene composite class is
// capped low (distinct 2000 / class 3000 / repeat 500) AND qualified to
// small quads only (index_count <= 3000, i.e. <=1000 triangles): scene
// draws are excluded by construction, hub small-quad composites (758 in
// #300) still log. Panel-target compose (class draw) is unchanged.
// Repeat budget keeps the #299/#300 semantics: repeat lines stop once
// the class has logged that many lines total.
struct PanelTraceClassCaps {
	uint64_t class_cap;
	uint64_t distinct_cap;
	uint64_t repeat_budget;
};

[[nodiscard]] constexpr PanelTraceClassCaps PanelTraceCapsForClass(int cls) {
	if (cls == PanelTraceBoardComposite) {
		return {30000, 20000, 3000};
	}
	if (cls == PanelTraceComposite) {
		return {3000, 2000, 500};
	}
	return {30000, 20000, 3000};
}

[[nodiscard]] constexpr bool PanelTraceSmallQuad(uint32_t index_count) {
	return index_count <= 3000u;
}

// Draw-side class (#301): panel target = compose (draw, unchanged, any
// index_count); non-panel target with the exact board panel bound =
// board_composite (any index_count -- the board sample is the surface
// under test); non-panel target with a non-board panel texture bound =
// composite only for small quads; anything else is not logged (-1).
[[nodiscard]] constexpr int PanelTraceDrawClass(bool rt_panel, bool board_tex, bool panel_tex,
                                                uint32_t index_count) {
	if (rt_panel) {
		return PanelTraceDraw;
	}
	if (board_tex) {
		return PanelTraceBoardComposite;
	}
	if (panel_tex && PanelTraceSmallQuad(index_count)) {
		return PanelTraceComposite;
	}
	return -1;
}

// Dedup v2: first occurrence always logs; repeats every 65536th only
// (v1 every-1024th flooded: occurrences run to millions, suppressed
// 6.6M in 5 min, so 1024th repeats alone were 7694 lines). State hash
// excludes tick/seq/push/index/view. Budgets per class via
// PanelTraceCapsForClass (#301 board/scene split above; defaults
// 30000 lines / 20000 distinct / repeats stop at 3000 lines), one
// cap line per class;
// clear/copy/sample classes are separate so bind/refresh churn cannot
// starve branch-deciding events. Sample simulation v2 family+first:
// 1360 lines in #298's 4m45s navigation vs 12397 v1.
struct PanelTraceDedup {
	static constexpr uint64_t kClassCap     = 30000;
	static constexpr uint64_t kDistinctCap  = 20000;
	static constexpr uint64_t kRepeatBudget = 3000;
	static constexpr uint64_t kRepeatEvery  = 65536;

	enum class Decision { Suppress, First, Repeat, CapReached };

	struct ClassState {
		std::unordered_map<uint64_t, uint64_t> seen;
		uint64_t                               lines      = 0;
		bool                                   cap_logged = false;
	};

	ClassState classes[PanelTraceClassCount];
	uint64_t   seq        = 0;
	uint64_t   suppressed = 0;
	bool       enabled    = true;

	Decision Offer(int cls, uint64_t state_hash, uint64_t& occ_out) {
		occ_out = 0;
		if (!enabled || cls < 0 || cls >= PanelTraceClassCount) {
			++suppressed;
			return Decision::Suppress;
		}
		auto&    state = classes[cls];
		const PanelTraceClassCaps caps = PanelTraceCapsForClass(cls);
		Decision decision;
		const auto it = state.seen.find(state_hash);
		if (it != state.seen.end()) {
			occ_out = ++it->second;
			if (occ_out % kRepeatEvery != 0 || state.lines >= caps.repeat_budget) {
				++suppressed;
				return Decision::Suppress;
			}
			decision = Decision::Repeat;
		} else if (state.seen.size() >= caps.distinct_cap) {
			++suppressed;
			return Decision::Suppress;
		} else {
			state.seen.emplace(state_hash, 1);
			occ_out  = 1;
			decision = Decision::First;
		}
		if (state.lines >= caps.class_cap) {
			++suppressed;
			if (!state.cap_logged) {
				state.cap_logged = true;
				return Decision::CapReached;
			}
			return Decision::Suppress;
		}
		++state.lines;
		++seq;
		return decision;
	}
};

// Ordering ring (#300, synchronized #301): board-class events only, NO
// dedup, fixed 1024 entries {tick,kind,addr,aux}. #299's dedup (hash
// excludes tick, repeats every 65536th) cannot prove steady-state
// ordering: a wrong-order clear in a board episode creates no new
// distinct line. #300 dumped each TU's ring at independent geometric
// push counts and the windows came out tick-disjoint (zero overlap), so
// compose->sample->clear still could not be reconstructed. #301: Push
// never self-triggers. The draw TU counts board_tex composite
// occurrences and at milestones 1/64/512/4096/32768/262144 requests a
// dump through the shared generation counter in experiments.h
// (PanelTraceRequestRingDump) and dumps its own ring immediately; the
// cache TU checks the generation on each board ring push and dumps
// after that push when it has advanced, so both windows end at the same
// board episode and overlap. Cap 8 dumps per TU by construction
// (<= 8 x 1025 lines/TU), however many pushes occur.
// Cache kinds come from the event class; compose/composite are draw-side.
enum PanelTraceRingKind : int {
	PanelTraceRingClear = 0,
	PanelTraceRingMaterialize,
	PanelTraceRingBindTex,
	PanelTraceRingBindRt,
	PanelTraceRingRefresh,
	PanelTraceRingCopy,
	PanelTraceRingUpload,
	PanelTraceRingCompose,
	PanelTraceRingComposite,
	PanelTraceRingKindCount,
};

inline const char* PanelTraceRingKindName(int kind) {
	static const char* names[PanelTraceRingKindCount] = {
	    "clear", "materialize", "bind_tex", "bind_rt", "refresh",
	    "copy",  "upload",      "compose",  "composite",
	};
	return kind >= 0 && kind < PanelTraceRingKindCount ? names[kind] : "?";
}

// Cache event class -> ring kind, -1 = not ringed (draw/composite classes
// are pushed by the draw TU with their own kinds; initialize/download/
// lifecycle are outside the #300 ordering question).
[[nodiscard]] constexpr int PanelTraceRingKindForClass(int cls) {
	switch (cls) {
		case PanelTraceClear: return PanelTraceRingClear;
		case PanelTraceMaterialize: return PanelTraceRingMaterialize;
		case PanelTraceBindTex: return PanelTraceRingBindTex;
		case PanelTraceBindRt: return PanelTraceRingBindRt;
		case PanelTraceRefresh: return PanelTraceRingRefresh;
		case PanelTraceCopy: return PanelTraceRingCopy;
		case PanelTraceUpload: return PanelTraceRingUpload;
		default: return -1;
	}
}

struct PanelTraceRing {
	static constexpr uint64_t kSize     = 1024;
	static constexpr uint64_t kMaxDumps = 8;

	struct Entry {
		uint64_t tick = 0;
		uint64_t addr = 0;
		uint64_t aux  = 0;
		int      kind = -1;
	};

	Entry    entries[kSize] {};
	uint64_t pushes    = 0;
	uint64_t dumps     = 0;
	uint64_t last_tick = 0;
	bool     enabled   = true;

	// Records one entry; never self-triggers a dump (#301 sync above).
	// The caller decides dumps via PanelTraceRingSyncDue / milestones
	// and prints SnapshotCount() entries oldest-first via At().
	void Push(uint64_t tick, int kind, uint64_t addr, uint64_t aux) {
		if (!enabled || kind < 0 || kind >= PanelTraceRingKindCount) {
			return;
		}
		entries[pushes % kSize] = {tick, addr, aux, kind};
		++pushes;
		last_tick = tick;
	}

	// Counts one dump against the per-TU cap; false = cap reached, the
	// caller must not print. Call before printing so dumps is 1-based.
	bool NoteDump() {
		if (dumps >= kMaxDumps) {
			return false;
		}
		++dumps;
		return true;
	}

	[[nodiscard]] uint64_t SnapshotCount() const { return pushes < kSize ? pushes : kSize; }

	// i in [0, SnapshotCount()): oldest retained entry first.
	[[nodiscard]] const Entry& At(uint64_t i) const {
		const uint64_t oldest = pushes - SnapshotCount();
		return entries[(oldest + i) % kSize];
	}
};

// Board-composite occurrence milestones that request a synchronized
// ring dump (#301): first board sample, then geometric so early hub
// episodes and late steady-state board episodes both get windows.
[[nodiscard]] constexpr bool PanelTraceBoardCompositeMilestone(uint64_t occ) {
	return occ == 1 || occ == 64 || occ == 512 || occ == 4096 || occ == 32768 ||
	       occ == 262144;
}

// Synchronized-dump decision (#301), pure so the fixture can simulate
// both TUs: a TU dumps when the shared generation has advanced past
// the last generation it dumped for, until its 8-dump cap. The caller
// records last_seen = generation whether or not it printed, so a
// capped TU does not re-check the same generation on every push.
[[nodiscard]] constexpr bool PanelTraceRingSyncDue(uint64_t generation, uint64_t last_seen,
                                                   uint64_t dumps_done) {
	return generation > last_seen && dumps_done < PanelTraceRing::kMaxDumps;
}

int PanelTraceFormatCode(vk::Format format) {
	switch (format) {
		case vk::Format::eR8G8B8A8Unorm: return 1;
		case vk::Format::eR8G8B8A8Srgb: return 2;
		case vk::Format::eBc3UnormBlock: return 3;
		case vk::Format::eBc3SrgbBlock: return 4;
		case vk::Format::eBc5UnormBlock: return 5;
		case vk::Format::eBc5SnormBlock: return 6;
		case vk::Format::eR16G16B16A16Sfloat: return 7; // #310 g71
		case vk::Format::eR32G32Uint: return 8;         // #310 g62
		case vk::Format::eR16G16B16A16Uint: return 9;   // #314 g62 host
		default: return 0;
	}
}

[[nodiscard]] bool PanelTraceIsFamily(const ImageInfo& info) {
	return PanelTraceFamily(PanelTraceFormatCode(info.pixel_format), info.extent.width,
	                        info.extent.height);
}

[[nodiscard]] bool PanelTraceEnabled() {
	return Common::Experiments::Enabled(Common::Experiments::PanelTraceProbe);
}

[[nodiscard]] uint32_t PanelTraceStateBits(const Image& image) {
	uint32_t bits = 0;
	if (image.IsDefinitelyCpuDirty()) bits |= 1u;
	if (image.IsMaybeCpuDirty()) bits |= 2u;
	if (image.IsBufferModified()) bits |= 4u;
	if (image.IsGpuModified()) bits |= 8u;
	if (image.registered) bits |= 16u;
	if (image.usage.render_target) bits |= 32u;
	if (image.usage.texture) bits |= 64u;
	if (image.usage.storage) bits |= 128u;
	if (image.usage.depth_target) bits |= 256u;
	if (image.usage.video_out) bits |= 512u;
	if (image.binding.needs_rebind) bits |= 1024u;
	if (image.download_still) bits |= 2048u;
	return bits;
}

// Identity hash: guest range, extent, format, image incarnation (id +
// backing handle, so a replaced host image at the same guest address is a
// new state), metadata kind, and state bits. Excludes tick/seq/view handle.
[[nodiscard]] uint64_t PanelTraceHashImage(uint64_t seed, const Image& image, ImageId id) {
	const auto& info = image.info;
	uint64_t    hash = PanelTraceHash(seed, info.data.address);
	hash = PanelTraceHash(hash, info.data.size);
	hash = PanelTraceHash(hash, info.extent.width);
	hash = PanelTraceHash(hash, info.extent.height);
	hash = PanelTraceHash(hash, static_cast<uint32_t>(info.pixel_format));
	hash = PanelTraceHash(hash, static_cast<uint32_t>(info.guest_format));
	hash = PanelTraceHash(hash, info.resources.levels);
	hash = PanelTraceHash(hash, info.resources.layers);
	hash = PanelTraceHash(hash, id.index);
	hash = PanelTraceHash(hash, id.generation);
	hash = PanelTraceHash(hash, static_cast<uint64_t>(
	                                reinterpret_cast<uintptr_t>(static_cast<VkImage>(image.backing.image))));
	hash = PanelTraceHash(hash, static_cast<uint32_t>(info.metadata.kind));
	hash = PanelTraceHash(hash, PanelTraceStateBits(image));
	return hash;
}

[[nodiscard]] uint64_t PanelTraceHashDesc(uint64_t seed, const TextureCache::ImageDesc& desc) {
	uint64_t hash = PanelTraceHash(seed, desc.info.data.address);
	hash = PanelTraceHash(hash, desc.info.data.size);
	hash = PanelTraceHash(hash, desc.info.extent.width);
	hash = PanelTraceHash(hash, desc.info.extent.height);
	hash = PanelTraceHash(hash, static_cast<uint32_t>(desc.info.pixel_format));
	hash = PanelTraceHash(hash, static_cast<uint32_t>(desc.info.metadata.kind));
	hash = PanelTraceHash(hash, static_cast<uint32_t>(desc.type));
	hash = PanelTraceHash(hash, static_cast<uint32_t>(desc.view_info.format));
	hash = PanelTraceHash(hash, desc.view_info.base_level);
	hash = PanelTraceHash(hash, desc.view_info.level_count);
	hash = PanelTraceHash(hash, desc.view_info.base_layer);
	hash = PanelTraceHash(hash, desc.view_info.layer_count);
	hash = PanelTraceHash(hash, static_cast<uint32_t>(desc.view_info.type));
	return hash;
}

// TU-wide dedup + mutex: namespace scope, NOT function statics inside the
// template below -- each hook site is a distinct instantiation and would
// otherwise get its own table, sequence, and caps.
std::mutex      g_paneltrace_cache_mutex;
PanelTraceDedup g_paneltrace_cache_dedup;
PanelTraceRing  g_paneltrace_cache_ring;
uint64_t        g_paneltrace_cache_ring_last_gen = 0;

// Ring dump (#301 synchronized): header + last <=1024 board-class
// entries oldest-first. Ring lines carry no seq (the gate counts dedup
// seq lines); a dump is a bounded burst of <=1025 lines, at most 8 per
// TU per session, and the verdict sheet excludes identified ring bursts
// from the rate gate. Header carries the shared generation, the draw
// TU's trigger tick, and this ring's last tick so window overlap with
// the draw dump of the same generation is checkable from the log alone.
// Caller holds g_paneltrace_cache_mutex and counted the dump via
// ring.NoteDump() before calling.
void PanelTraceCacheRingDump(uint64_t generation, uint64_t trigger_tick) {
	const PanelTraceRing& ring  = g_paneltrace_cache_ring;
	const uint64_t        count = ring.SnapshotCount();
	std::printf("NHL27PANELTRACE: src=cache ring-dump dump=%llu gen=%llu "
	            "trigger_tick=%llu last_tick=%llu pushes=%llu count=%llu\n",
	            static_cast<unsigned long long>(ring.dumps),
	            static_cast<unsigned long long>(generation),
	            static_cast<unsigned long long>(trigger_tick),
	            static_cast<unsigned long long>(ring.last_tick),
	            static_cast<unsigned long long>(ring.pushes),
	            static_cast<unsigned long long>(count));
	for (uint64_t i = 0; i < count; i++) {
		const auto& entry = ring.At(i);
		std::printf("NHL27PANELTRACE: src=cache ring dump=%llu i=%llu tick=%llu kind=%s "
		            "addr=0x%llx aux=0x%llx\n",
		            static_cast<unsigned long long>(ring.dumps),
		            static_cast<unsigned long long>(i),
		            static_cast<unsigned long long>(entry.tick),
		            PanelTraceRingKindName(entry.kind),
		            static_cast<unsigned long long>(entry.addr),
		            static_cast<unsigned long long>(entry.aux));
	}
	std::fflush(stdout);
}

// One cache event. Predicate and enabled checks run before either lambda,
// so a non-panel image costs two integer compares. hash_fn builds the
// state hash (identity + event fields, never tick/seq/view handle);
// extra_fn builds the trailing fields and runs only when the line logs.
template <typename HashFn, typename ExtraFn>
void PanelTraceCacheEvent(int cls, const char* event, const Image& image, ImageId id,
                          const CommandScheduler& scheduler, HashFn&& hash_fn,
                          ExtraFn&& extra_fn, bool desc_family = false) {
	if ((!desc_family && !PanelTraceIsFamily(image.info)) || !PanelTraceEnabled()) {
		return;
	}
	const uint64_t tick       = scheduler.CurrentTick();
	const uint64_t state_hash = hash_fn();
	PanelTraceDedup&        dedup = g_paneltrace_cache_dedup;
	std::lock_guard         lock {g_paneltrace_cache_mutex};
	// Ordering ring (#300): board-class only, pushed before the dedup
	// decision so suppressed repeats still record their true position in
	// the sequence. aux = state bits at event time. bind_tex/bind_rt
	// view-return events share their class kind with the pre-refresh
	// bind, so a bind appears as a consecutive pair.
	const int ring_kind = PanelTraceRingKindForClass(cls);
	if (ring_kind >= 0 &&
	    PanelTraceBoardClass(PanelTraceFormatCode(image.info.pixel_format),
	                         image.info.extent.width, image.info.extent.height)) {
		g_paneltrace_cache_ring.Push(tick, ring_kind, image.info.data.address,
		                             PanelTraceStateBits(image));
		// Synchronized dump (#301): if the draw TU requested a dump at a
		// board-composite milestone since our last dump, dump now -- after
		// this push -- so this window ends at the same board episode as
		// the draw window of the same generation.
		const uint64_t generation = Common::Experiments::PanelTraceRingDumpGeneration();
		if (generation > g_paneltrace_cache_ring_last_gen) {
			const bool due = PanelTraceRingSyncDue(generation,
			                                       g_paneltrace_cache_ring_last_gen,
			                                       g_paneltrace_cache_ring.dumps);
			g_paneltrace_cache_ring_last_gen = generation;
			if (due && g_paneltrace_cache_ring.NoteDump()) {
				PanelTraceCacheRingDump(
				    generation, Common::Experiments::PanelTraceRingDumpTick());
			}
		}
	}
	uint64_t                occ = 0;
	const auto              decision = dedup.Offer(cls, state_hash, occ);
	if (decision == PanelTraceDedup::Decision::CapReached) {
		std::printf("NHL27PANELTRACE: src=cache cap-reached class=%s cap=%llu suppressed=%llu\n",
		            PanelTraceClassName(cls),
		            static_cast<unsigned long long>(PanelTraceCapsForClass(cls).class_cap),
		            static_cast<unsigned long long>(dedup.suppressed));
		std::fflush(stdout);
		return;
	}
	if (decision == PanelTraceDedup::Decision::Suppress) {
		return;
	}
	if (dedup.seq == 1 || dedup.seq % 10000 == 0) {
		std::printf("NHL27PANELTRACE: src=cache verify-live seq=%llu classcap=%llu "
		            "distinctcap=%llu repeatbudget=%llu ring=%llu composite=1 contenthash=1 "
		            "board301=1 paneldump302=1 episodedump303=1 hashdump304=1 "
		            "companion305=1 companion306=1 composite307=1 g177dump308=1 g177first309=1 "
		            "outfix338=1 "
		            "boarddistinct=%llu "
		            "scenedistinct=%llu\n",
		            static_cast<unsigned long long>(dedup.seq),
		            static_cast<unsigned long long>(PanelTraceDedup::kClassCap),
		            static_cast<unsigned long long>(PanelTraceDedup::kDistinctCap),
		            static_cast<unsigned long long>(PanelTraceDedup::kRepeatBudget),
		            static_cast<unsigned long long>(PanelTraceRing::kSize),
		            static_cast<unsigned long long>(
		                PanelTraceCapsForClass(PanelTraceBoardComposite).distinct_cap),
		            static_cast<unsigned long long>(
		                PanelTraceCapsForClass(PanelTraceComposite).distinct_cap));
	}
	const std::string extra = extra_fn();
	const auto&       info  = image.info;
	std::printf(
	    "NHL27PANELTRACE: src=cache seq=%llu tick=%llu event=%s class=%s reason=%s occ=%llu "
	    "suppressed=%llu addr=0x%llx size=%llu extent=%ux%u fmt=%s levels=%u layers=%u "
	    "image_id=%u:%u backing=0x%llx state=%u metakind=%u %s\n",
	    static_cast<unsigned long long>(dedup.seq), static_cast<unsigned long long>(tick), event,
	    PanelTraceClassName(cls),
	    decision == PanelTraceDedup::Decision::First ? "first" : "repeat",
	    static_cast<unsigned long long>(occ),
	    static_cast<unsigned long long>(dedup.suppressed),
	    static_cast<unsigned long long>(info.data.address),
	    static_cast<unsigned long long>(info.data.size), info.extent.width, info.extent.height,
	    vk::to_string(info.pixel_format).c_str(), info.resources.levels, info.resources.layers,
	    id.index, id.generation,
	    static_cast<unsigned long long>(
	        reinterpret_cast<uintptr_t>(static_cast<VkImage>(image.backing.image))),
	    PanelTraceStateBits(image), static_cast<uint32_t>(info.metadata.kind), extra.c_str());
	std::fflush(stdout);
}

// #327 exact-extent cache census: copy/clear/materialize/
// upload/refresh/storage/gpu-mark events whose src or dst
// is exactly 1281x720 (scene lane) or 684x384 (mid lane),
// episode-window gated. Separate from PanelTraceCacheEvent:
// 1281x720 is outside the panel family (scene copy/clear
// was invisible) and the family dedup caps must not widen.
// Own mutex/state, never held across PanelTraceCacheEvent
// or any cache call; counters published to experiments.h
// atomics for the draw-TU outsummary. storage_bind = write
// intent, not proof of write; gpu_mark caller set is
// mostly outside this TU (one visible: ResolveColorTargets,
// which also logs a bypass line -- not independent compute
// evidence). No compute dispatch hook exists in the staged
// files: silence here does NOT acquit guest compute.
std::mutex g_out332_cache_mutex;
Common::Experiments::PanelTraceOut332CacheState
    g_out332_cache_state;
static const char* Out332CacheOpName(uint64_t op) {
	static const char* names[] = {
	    "copy_in",   "copy_out", "copy_mip",  "clear",
	    "materialize", "upload", "refresh",  "storage_bind",
	    "gpu_mark",  "initialize"};
	return op < Common::Experiments::kPanelOut332CacheOpCount
	           ? names[op]
	           : "?";
}
// src/dst may be null (single-image ops pass dst only).
// op is the dst-side op; for CopyImage/CopyImageMip an
// exact src with non-exact dst counts copy_out/copy_mip
// on the src lane, exact dst counts copy_in/copy_mip on
// the dst lane, both exact counts both lanes.
// Widened writer census (#333 outfix338), cache side: copy /
// copy-mip / clear / upload / initialize / materialize /
// refresh / storage-bind / gpu-mark writers to the four board
// extents, feeding the shared state in experiments.h. Env exact
// "1" (cache TU pattern, as the #332 cell grid); a malformed
// magenta env elsewhere still disables the draw side via
// parse_error. storage_bind/gpu_mark are write intent, not
// proof. Ring dump + summary print from the draw TU.
static void WriterCensusCacheEvent(uint64_t op, const ImageInfo* src,
                                   const ImageInfo* dst, uint32_t mip,
                                   uint32_t layer,
                                   uint64_t clear_class, uint64_t path,
                                   uint64_t tick) {
	namespace Exp = Common::Experiments;
	static const bool enabled = [] {
		const char* v = std::getenv("KYTY_MAGENTA_WRITERCENSUS");
		return v != nullptr && v[0] == '1' && v[1] == '\0';
	}();
	if (!enabled || dst == nullptr) {
		return;
	}
	static constexpr uint32_t kKindOfOp[10] = {
	    Exp::WriterCopy,     Exp::WriterCopy,    Exp::WriterCopyMip,
	    Exp::WriterClear,    Exp::WriterMaterialize, Exp::WriterUpload,
	    Exp::WriterRefresh,  Exp::WriterStorageBind, Exp::WriterGpuMark,
	    Exp::WriterInitialize};
	if (op >= 10) {
		return;
	}
	Exp::WriterCensusKey key;
	key.kind    = kKindOfOp[op];
	key.subkind = op == Exp::kPanelOut332CacheCopyOut ? 1u : 0u;
	key.lane    = Exp::WriterExtentLane(dst->extent.width,
	                                    dst->extent.height);
	if (key.lane < 0 && src != nullptr &&
	    (key.kind == Exp::WriterCopy ||
	     key.kind == Exp::WriterCopyMip)) {
		// Copy-out: board surface is the source, not written.
		key.lane    = Exp::WriterExtentLane(src->extent.width,
		                                    src->extent.height);
		key.subkind = 1;
	}
	if (key.lane < 0) {
		return;
	}
	key.dst_addr    = dst->data.address;
	key.dst_size    = dst->data.size;
	key.dst_fmt     = static_cast<uint32_t>(dst->guest_format);
	key.dst_w       = dst->extent.width;
	key.dst_h       = dst->extent.height;
	if (src != nullptr) {
		key.src_addr = src->data.address;
		key.src_size = src->data.size;
		key.src_fmt  = static_cast<uint32_t>(src->guest_format);
		key.src_w    = src->extent.width;
		key.src_h    = src->extent.height;
	}
	key.mip         = mip;
	key.layer       = layer;
	key.clear_class = clear_class;
	key.path        = path;
	uint64_t episode   = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	std::lock_guard lock {Exp::g_writer_census_mutex};
	auto&           state = Exp::g_writer_census;
	state.RegisterRt(key.dst_addr,
	                 Exp::WriterExtentLane(key.dst_w, key.dst_h));
	uint64_t count  = 0;
	uint64_t seq    = 0;
	bool     log    = false;
	bool     detail = false;
	state.Offer(key, episode, tick, count, log, detail, seq);
	if (log) {
		std::printf(
		    "NHL27WRITERCENSUS first kind=%s sub=- subkind=%u "
		    "lane=%d episode=%llu seq=%llu tick=%llu "
		    "ps=0x%016llx vs=0x%016llx ps_active=0 "
		    "dst=0x%llx:%ux%u:g%u dst_size=%llu "
		    "src=0x%llx:%ux%u:g%u src_size=%llu mip=%u layer=%u "
		    "clear=%llu path=%llu index=0 instances=0 "
		    "first_instance=0 vertex_offset=0 first_vertex=0 "
		    "indexed=0 indirect=0 indirect_args=0x0 "
		    "indirect_count=0x0 indirect_stride=0 indirect_max=0 "
		    "indirect_indexed=0 colors=0 sig_count=%llu "
		    "distinct=%u overflow=%llu viewport=0,0,0,0 "
		    "scissor=0,0,0,0 blend=0 src_blend=0 dst_blend=0 "
		    "comb=0 cull_front=0 cull_back=0 bindings=0 trunc=0 "
		    "binds=[]\n",
		    Exp::WriterKindName(key.kind), key.subkind, key.lane,
		    static_cast<unsigned long long>(episode),
		    static_cast<unsigned long long>(seq),
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(key.ps_hash),
		    static_cast<unsigned long long>(key.vs_hash),
		    static_cast<unsigned long long>(key.dst_addr),
		    key.dst_w, key.dst_h, key.dst_fmt,
		    static_cast<unsigned long long>(key.dst_size),
		    static_cast<unsigned long long>(key.src_addr),
		    key.src_w, key.src_h, key.src_fmt,
		    static_cast<unsigned long long>(key.src_size), key.mip,
		    key.layer,
		    static_cast<unsigned long long>(key.clear_class),
		    static_cast<unsigned long long>(key.path),
		    static_cast<unsigned long long>(count), state.key_count,
		    static_cast<unsigned long long>(state.OverflowTotal()));
		std::fflush(stdout);
	}
}
static void Out332CacheCensus(
    uint64_t op, const ImageInfo* src, const ImageInfo* dst,
    uint32_t mip, uint32_t layer, uint64_t clear_class,
    uint64_t path, const CommandScheduler& scheduler) {
	namespace Exp = Common::Experiments;
	// #333: board-extent writers from session start, before the
	// scene/mid lane + episode-window gates below.
	WriterCensusCacheEvent(op, src, dst, mip, layer, clear_class,
	                       path, scheduler.CurrentTick());
	const int64_t src_lane =
	    src != nullptr
	        ? Exp::PanelTraceOut332LaneOf(src->extent.width,
	                                     src->extent.height)
	        : -1;
	const int64_t dst_lane =
	    dst != nullptr
	        ? Exp::PanelTraceOut332LaneOf(dst->extent.width,
	                                     dst->extent.height)
	        : -1;
	if (src_lane < 0 && dst_lane < 0) {
		return;
	}
	if (!PanelTraceEnabled()) {
		return;
	}
	uint64_t episode   = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	if (episode == 0 || accept_ms < 0) {
		return;
	}
	const int64_t now_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count();
	const int64_t ms = now_ms - accept_ms;
	if (ms < 0 || ms > Exp::kPanelOut332WindowMs) {
		return;
	}
	const uint64_t tick = scheduler.CurrentTick();
	std::lock_guard lock {g_out332_cache_mutex};
	for (int side = 0; side < 2; side++) {
		const int64_t lane = side == 0 ? dst_lane : src_lane;
		if (lane < 0) {
			continue;
		}
		if (side == 1 && op != Exp::kPanelOut332CacheCopyIn &&
		    op != Exp::kPanelOut332CacheCopyMip) {
			continue;
		}
		const uint64_t lane_op =
		    side == 1 && op == Exp::kPanelOut332CacheCopyIn
		        ? Exp::kPanelOut332CacheCopyOut
		        : op;
		const uint64_t sig =
		    Exp::PanelTraceOut332CacheSignature(
		        static_cast<uint64_t>(lane), lane_op,
		        side == 1 ? 1 : 0,
		        src != nullptr ? src->extent.width : 0,
		        src != nullptr ? src->extent.height : 0,
		        src != nullptr
		            ? static_cast<uint32_t>(src->guest_format)
		            : 0,
		        src != nullptr
		            ? static_cast<uint32_t>(src->pixel_format)
		            : 0,
		        dst != nullptr ? dst->extent.width : 0,
		        dst != nullptr ? dst->extent.height : 0,
		        dst != nullptr
		            ? static_cast<uint32_t>(dst->guest_format)
		            : 0,
		        dst != nullptr
		            ? static_cast<uint32_t>(dst->pixel_format)
		            : 0,
		        mip, layer, clear_class, path);
		uint64_t   occ    = 0;
		const auto result = g_out332_cache_state.Offer(
		    episode, static_cast<uint64_t>(lane), lane_op, sig,
		    occ);
		Exp::PanelTraceOut332PublishCache(g_out332_cache_state);
		if (result != Exp::PanelTraceOut332Registry<
		                  Exp::kPanelOut332CacheDistinctCap,
		                  Exp::kPanelOut332CacheTableSize>::Offer::
		                  Log) {
			continue;
		}
		std::printf(
		    "NHL27PANELTRACE: src=cache outfix338-cache "
		    "outfix338=1 episode=%llu ms=%lld tick=%llu "
		    "lane=%s op=%s "
		    "src=0x%llx:%llu:%ux%u:g%u:p%u "
		    "dst=0x%llx:%llu:%ux%u:g%u:p%u mip=%u "
		    "layer=%u clear_class=%llu path=%llu "
		    "sig=0x%016llx occ=%llu count_ep=%llu "
		    "logged_ep=%llu overflow_distinct_ep=%llu "
		    "distinct=%llu registry_full=%u\n",
		    static_cast<unsigned long long>(episode),
		    static_cast<long long>(ms),
		    static_cast<unsigned long long>(tick),
		    lane == 0 ? "scene" : "mid",
		    Out332CacheOpName(lane_op),
		    static_cast<unsigned long long>(
		        src != nullptr ? src->data.address : 0),
		    static_cast<unsigned long long>(
		        src != nullptr ? src->data.size : 0),
		    src != nullptr ? src->extent.width : 0,
		    src != nullptr ? src->extent.height : 0,
		    src != nullptr
		        ? static_cast<uint32_t>(src->guest_format)
		        : 0,
		    src != nullptr
		        ? static_cast<uint32_t>(src->pixel_format)
		        : 0,
		    static_cast<unsigned long long>(
		        dst != nullptr ? dst->data.address : 0),
		    static_cast<unsigned long long>(
		        dst != nullptr ? dst->data.size : 0),
		    dst != nullptr ? dst->extent.width : 0,
		    dst != nullptr ? dst->extent.height : 0,
		    dst != nullptr
		        ? static_cast<uint32_t>(dst->guest_format)
		        : 0,
		    dst != nullptr
		        ? static_cast<uint32_t>(dst->pixel_format)
		        : 0,
		    mip, layer,
		    static_cast<unsigned long long>(clear_class),
		    static_cast<unsigned long long>(path),
		    static_cast<unsigned long long>(sig),
		    static_cast<unsigned long long>(occ),
		    static_cast<unsigned long long>(
		        g_out332_cache_state
		            .counts_ep[lane][lane_op]),
		    static_cast<unsigned long long>(
		        g_out332_cache_state.registries[lane].logged_ep),
		    static_cast<unsigned long long>(
		        g_out332_cache_state.registries[lane]
		            .overflow_distinct_ep),
		    static_cast<unsigned long long>(
		        g_out332_cache_state.registries[lane].distinct),
		    g_out332_cache_state.registries[lane].registry_full
		        ? 1u
		        : 0u);
		std::fflush(stdout);
	}
}

// NHL27PANELTRACE content-hash pure core (#300 branch-3 pre-stage: composite
// identical + ordering correct, boards still defective -> is the host panel
// content itself wrong?). Inserted verbatim into textureCache.cpp only
// (src=cache); fixture includes this file directly, so what is tested is
// what ships. Log-only; KYTY_PANELTRACE=0 kills it with the rest of the
// instrument. No guest writes, no state mutation beyond the download copy
// the caller records (see REPORT.md perturbation note).
//
// Points: bind_tex = composite-sample point (FindTexture, after refresh,
// before the composite draw is recorded: copy is ordered after compose,
// before sample). pre_clear = ClearImage entry, before the clear is
// recorded (composed+sampled content). bind_rt = FindRenderTarget after
// refresh/commit (post-clear baseline before recompose).
enum PanelContentPoint : int {
	PanelContentBindTex     = 0,
	PanelContentPreClear    = 1,
	PanelContentBindRt      = 2,
	// #311: storage bind in FindTexture (g71/g62 shapes only; the
	// #310 g62 chain break was a texture-only hook). The download
	// copy is recorded before the writing draw, so it witnesses
	// pre-write content for that draw; the next bind sees the
	// prior write. per_point/last_ms below are sized by
	// PanelContentPointCount, so the new point gets its own
	// 350 point cap and 500 ms gap; total/per-key caps unchanged.
	PanelContentBindStorage = 3,
	// #312: draw-requested g62 witness. g62 never re-enters
	// FindTexture (#311: zero cache lines in 150 min while
	// board_composite sampled it), so the draw TU requests a
	// witness at a bounded cadence and FindTexture entry polls
	// it, scans for the registered g62 image and hashes/dumps
	// it here. The copy is recorded just after the requesting
	// board draw was recorded (post-sample for that draw);
	// first-16 + episode burst witness the content classes.
	// Own per-point cap and 500 ms gap via PanelContentPointCount.
	PanelContentBindDraw    = 4,
	PanelContentPointCount,
};

inline const char* PanelContentPointName(int point) {
	static const char* names[PanelContentPointCount] = {"bind_tex", "pre_clear", "bind_rt",
	                                                    "bind_storage", "bind_draw"};
	return point >= 0 && point < PanelContentPointCount ? names[point] : "?";
}

// Throttle: occurrences run to millions (#299 bind_tex occ 393,216, clear
// 327,680, refresh 720,896 per session), hashing every cycle would record
// a 2 MiB GPU->host copy per frame. Per (addr,point,extent) key: milestone
// occurrences 1,2,4,8,16,64,256,1024 (early cycles + first board window),
// then every 2048th. Caps: 900 hashes/session global, 350/point, 160/key --
// worst-case lines 2 per hash (enqueue + deferred result) = 1800, worst
// copy volume 900 x 2 MiB = 1.8 GiB/session. Wall guard: >=500 ms between
// hashes globally (occ==1 exempt so first sight of each panel/point is
// never lost to another panel's hash); a wall-suppressed milestone is
// lost, the every-2048th cadence continues. now_ms is caller-supplied
// (steady_clock in the TU, synthetic in the fixture).
struct PanelContentThrottle {
	static constexpr uint64_t kGlobalCap   = 900;
	static constexpr uint64_t kPointCap    = 350;
	static constexpr uint64_t kPerKeyCap   = 160;
	static constexpr uint64_t kEvery       = 2048;
	static constexpr int64_t  kMinGapMs    = 500;
	static constexpr uint64_t kMilestones[8] = {1, 2, 4, 8, 16, 64, 256, 1024};

	std::unordered_map<uint64_t, uint64_t> occ_by_key;
	std::unordered_map<uint64_t, uint64_t> hashes_by_key;
	uint64_t                               per_point[PanelContentPointCount] = {};
	uint64_t                               total      = 0;
	uint64_t                               suppressed = 0;
	uint64_t                               seq        = 0;
	int64_t                                last_ms[PanelContentPointCount] = {
	    -kMinGapMs, -kMinGapMs, -kMinGapMs, -kMinGapMs, -kMinGapMs};
	bool                                   enabled    = true;

	// True = hash this occurrence. occ_out = occurrence count for the key.
	bool Offer(uint64_t key, int point, int64_t now_ms, uint64_t& occ_out) {
		occ_out = 0;
		if (!enabled || point < 0 || point >= PanelContentPointCount) {
			++suppressed;
			return false;
		}
		const uint64_t occ = ++occ_by_key[key];
		occ_out            = occ;
		bool wanted        = occ % kEvery == 0;
		for (uint64_t milestone: kMilestones) {
			wanted = wanted || occ == milestone;
		}
		if (!wanted || total >= kGlobalCap || per_point[point] >= kPointCap ||
		    hashes_by_key[key] >= kPerKeyCap ||
		    (occ != 1 && now_ms - last_ms[point] < kMinGapMs)) {
			++suppressed;
			return false;
		}
		++hashes_by_key[key];
		++per_point[point];
		++total;
		++seq;
		last_ms[point] = now_ms;
		return true;
	}
};

// Content stats over RGBA8 texel dwords. Full hash is FNV-1a 64 over every
// texel dword in band order -- no sampling: a sampled hash's worst-case
// miss is a crest-sized write between samples (the #283 coverage hole);
// full hash of 2 MiB is ~0.5M dwords, priced in REPORT.md. Bands: 8 row
// bands when the downloaded layout is linear with a known pitch (padding
// texels excluded), else 8 byte-range bands over the guest-layout bytes
// (tiled: tiling permutes texels, so nonzero/alpha counts stay exact and
// band hashes still localize change in guest layout; row identity is not
// claimed). Crest region is not identifiable from cache-side data (no
// panel-to-screen mapping here), so bands + alpha stats carry the signal:
// rgb present with alpha==0 = crest drawn but invisible; band uniform =
// crest never landed / was cleared.
struct PanelContentStats {
	static constexpr int kBands = 8;

	uint64_t hash            = 0xcbf29ce484222325ull;
	uint64_t band_hash[kBands];
	uint32_t texels          = 0;
	uint32_t nonzero         = 0;
	uint32_t alpha_nz        = 0;
	uint32_t rgb_nz_alpha0   = 0;
	uint32_t band_nonzero[kBands]      = {};
	uint32_t band_rgb_alpha0[kBands]   = {};
	uint32_t first_dword     = 0;
	uint8_t  alpha_min       = 0xff;
	uint8_t  alpha_max       = 0;
	bool     uniform         = true;
	bool     row_bands       = false;

	PanelContentStats() {
		for (int i = 0; i < kBands; i++) {
			band_hash[i] = 0xcbf29ce484222325ull;
		}
	}
};

inline uint64_t PanelContentFnv(uint64_t hash, uint32_t dword) {
	hash ^= dword;
	hash *= 0x100000001b3ull;
	return hash;
}

inline void PanelContentAddTexel(PanelContentStats& stats, int band, uint32_t dword) {
	if (stats.texels == 0) {
		stats.first_dword = dword;
	} else if (dword != stats.first_dword) {
		stats.uniform = false;
	}
	++stats.texels;
	stats.hash            = PanelContentFnv(stats.hash, dword);
	stats.band_hash[band] = PanelContentFnv(stats.band_hash[band], dword);
	const uint32_t alpha  = dword >> 24u;
	const uint32_t rgb    = dword & 0x00ffffffu;
	if (dword != 0) {
		++stats.nonzero;
		++stats.band_nonzero[band];
	}
	if (alpha != 0) {
		++stats.alpha_nz;
	} else if (rgb != 0) {
		++stats.rgb_nz_alpha0;
		++stats.band_rgb_alpha0[band];
	}
	if (alpha < stats.alpha_min) {
		stats.alpha_min = static_cast<uint8_t>(alpha);
	}
	if (alpha > stats.alpha_max) {
		stats.alpha_max = static_cast<uint8_t>(alpha);
	}
}

// pitch_texels: row pitch in texels for linear layout, 0/ignored if tiled.
// Linear path requires size >= pitch*height*4; otherwise byte bands.
inline PanelContentStats ComputePanelContentStats(const uint8_t* data, uint64_t size,
                                                  uint32_t width, uint32_t height,
                                                  uint32_t pitch_texels, bool tiled) {
	PanelContentStats stats;
	if (data == nullptr || size < 4) {
		stats.uniform = size == 0;
		return stats;
	}
	const bool linear = !tiled && pitch_texels >= width && width != 0 && height != 0 &&
	                    size >= static_cast<uint64_t>(pitch_texels) * height * 4u;
	stats.row_bands = linear;
	if (linear) {
		for (uint32_t y = 0; y < height; y++) {
			const int band = static_cast<int>(
			    std::min<uint64_t>(y * PanelContentStats::kBands / height,
			                       PanelContentStats::kBands - 1));
			const uint8_t* row = data + static_cast<uint64_t>(y) * pitch_texels * 4u;
			for (uint32_t x = 0; x < width; x++) {
				uint32_t dword = 0;
				std::memcpy(&dword, row + static_cast<uint64_t>(x) * 4u, 4);
				PanelContentAddTexel(stats, band, dword);
			}
		}
		return stats;
	}
	const uint64_t dwords = size / 4u;
	for (uint64_t i = 0; i < dwords; i++) {
		const int band = static_cast<int>(
		    std::min<uint64_t>(i * PanelContentStats::kBands / dwords,
		                       PanelContentStats::kBands - 1));
		uint32_t dword = 0;
		std::memcpy(&dword, data + i * 4u, 4);
		PanelContentAddTexel(stats, band, dword);
	}
	return stats;
}


// Panel texel dump pure core (#302). #301: composite state matches hub,
// ring order regular, content hash at bind_tex fully opaque
// rgb_alpha0=0 (154/154) -- alpha-0 acquitted, but aggregate hash over
// tiled guest-layout bytes cannot localize the crest slot, so crest
// absent in host panel vs present-but-lost-downstream stayed open
// (boards 89 defective / 0 clean). #302 dumps the actual host panel
// texels: a direct linear vk copy (rowLength=width, mip0/layer0) at the
// bind_tex content-hash point, written as raw RGBA + PPM sidecars in
// the deferred op, plus region stats (slot column x<w/8 vs name region
// w/8<=x<w/2 vs right half). Crest pixels in the slot region of the
// dump + blank slot on screen = downstream display/composite fault;
// slot region background-only in the dump = compose/write fault.
// Hub (non-board family) panels dump too (cap 4) as the positive
// control: crests render there, so a crestless hub dump invalidates
// the dump pipeline instead of convicting compose.
// Trigger: board bind_tex hash events only, cap 8/session; a dump is
// due on the first such event, on the first after each synchronized
// ring generation bump (board_composite milestones 1/64/512/4096/
// 32768/262144, 6 reached in #301), or after a 10-min gap. Hub:
// first + 5-min gap, cap 4. Volume on #301 rates: <=12 dumps,
// <=12 x 2 MiB sidecars, <=12 header lines; gate seq impact nil
// (dump lines carry no dedup seq). Worst-case miss: a board episode
// with no hash event after a generation bump and inside the 10-min
// gap is not dumped; milestones make that unlikely, cap bounds cost.
// Perturbation: one extra linear copy + barrier on dump cycles only
// (<=12/session), same masking caveat as the content hash.
//
// #303: branch 6 coverage failure in #302 -- the 1024x512 family is a
// generic panel (crest splash / ice scene / fabric), and cap-8 board
// dumps were spent on splash/scene content before either leaders
// episode (boards 91 defective / 0 clean, crest-in-panel still
// unproven). Board dumps are therefore episode-triggered only: the
// harness writes a trigger file (epoch-ms token) at LEADERS-F2
// sequence start, this TU polls it rate-limited (100 ms) on board
// bind_tex and dumps the board panel on the next eligible bind,
// plus burst repeats at +600/+1800 ms (content rotation between
// trigger and bind, board category rotation inside the episode).
// Cap 8 episodes/session, 4 s debounce between accepted episodes.
// A token present at the first poll is stale (prior session) and
// only sets the baseline; epoch-ms tokens are monotonic across
// sessions, so a stale file can never block a fresh trigger, and
// the arm script also clears the file. Episode binds bypass the
// content-hash throttle (milestone/cap/wall) -- the dump must not
// depend on hash cadence. Hub control unchanged (first + 5-min
// gap, cap 4). Volume on #302 rates (2 episodes/150 min): 6 board
// + 4 hub dumps, <=28 MiB sidecars; cap worst case 24 board + 4
// hub, <=91 MiB. Trigger/paneldump lines carry no dedup seq;
// forced hashes add <=24 seq/session, gate impact nil.
//
// #304: #303 r2 branch 6(e) -- the episode chain worked (3
// triggers, 3 accepted, 9 burst dumps) but every board dump was
// splash/scene pixels, never leaders content: trigger latency
// ~4 s lets the board rotate away, or leaders content never sits
// in this panel at bind time during the episode. #304 therefore
// also dumps the board panel on content-hash change, independent
// of episode timing: every board bind_tex content-hash event
// records the linear dump copy speculatively (the hash is only
// known in the deferred op, after the copy must be recorded),
// and the deferred op writes the sidecars only if the content
// hash is unseen this session and admitted. Admission is capped
// in two pools because dedup alone does not bound volume: in
// #303 r2 all 147 board bind_tex hash events were distinct
// hashes, so a first-N cap would exhaust in the first third of
// the session. Stride pool: hash % 5 == 0, cap 26 (pseudo-random
// sampling of distinct contents, no phase aliasing against a
// rotating panel). Episode pool: unseen hash within 120 s after
// an accepted episode trigger, cap 4/episode and 8/session,
// bypassing the stride so leaders-window content is not crowded
// out. Episode burst and hub control unchanged; burst hashes
// enter the seen set so the hash pools never re-dump them.
// Volume replayed on the #303 r2 real sample (volume-sim304.py):
// 34 hash dumps expected, <=119 MiB hash sidecars, ~158 MiB
// session total with burst + hub; cap worst case 34 hash + 24
// burst + 4 hub. Speculative copies: <=147/session at #303 r2
// rates (throttle point cap 350 bounds the worst case), on
// cycles that already record a 2 MiB download + barrier.
// Refused unseen hashes log one hashdump304 line each (no dedup
// seq, gate impact nil) so coverage is auditable from the log.
//
// #305: #304 r1 branch 6(f) -- 41 board dumps (stride 21,
// episode 5, burst 15) all splash/scene, zero leaders content;
// the 1024x512 panel at bind_tex never holds leaders. The
// board_composite draws sample tex_count=2: the board panel
// plus ONE companion 1024x1024 BC3 texture (guest fmt 174, 11
// levels, view fmt 138), only 2 addresses all session
// (12c3f3a000, then 12dee5a000; 1 switch). #305 dumps that
// companion instead of the board panel: the draw TU registers
// its address (experiments.h registry, cap 4 -- extent alone
// names 49 distinct 1024x1024 BC3 textures in sampled lists),
// this TU dumps registered addresses at bind_tex with the
// #303 episode burst (0/+600/+1800 ms, cap 8 episodes, same
// trigger file) plus #304 hash pools (stride hash%5==0 cap
// 26, episode pool 4/episode + 8/session within 120 s) on a
// companion-only throttle/hash state, so board/hub hash
// cadence cannot starve it and vice versa. Board dump pools
// retire (board contenthash logging continues); hub cap-4
// control unchanged. Companion mip0 is BC3: 1 MiB raw .bc3
// sidecar + pure-decoded PPM (4 MiB/dump). Volume replayed on
// the #304 r1 real sample (volume-sim305.py): >=262144
// board-composite draws proven by ring milestone gen 6;
// 135-252 companion hash events across bind scenarios,
// ~48-49 companion dumps, <=203 MiB session; cap worst case
// 26+8+24 companion + 4 hub <=239 MiB. Refused unseen hashes
// log one companion305 line each (no dedup seq). Verify-live
// gains companion305=1 companion306=1, keeping hashdump304=1/episodedump303=1;
// sidecar prefix and dump dir move to companion305, trigger
// filename unchanged (harness v106 compatible).
// #308: #307 branch 2 -- board_composite pshash
// 0xf6d59530ca065410 samples a NEW 1024x1024 guest-fmt-177
// texture at slot 0 (ep1 0x12d1d0a000, ep3 0x12e390a000) besides
// companion g174 s5 (halftone, acquitted #306) and panel g56 s6
// (acquitted #304); crest draws never enter board windows.
// Fmt 177 = kBc5UNorm (gpu_defs.h), host eBc5UnormBlock
// (vulkanCommon.cpp): two-channel BC5, 16 bytes per 4x4 block,
// same mip0 size as BC3 (1 MiB). #308 dumps/hashes that surface
// with the companion machinery re-pointed: draw TU registers it
// (extent+fmt+slot0, board co-bound, non-panel RT, census
// pshash; experiments.h registry cap 4), this TU dumps
// registered addresses at bind_tex. Own episode-burst state
// (second EpisodeDumpState observing the same trigger polls),
// own throttle and own hash state with the same named caps
// (burst 3/episode, cap 8 episodes; stride hash%5==0 cap 26;
// episode pool 4/episode + 8/session within 120 s; throttle
// point cap 350) so companion/hub cadence and dumps are
// unchanged and neither surface starves the other. Gate: g177
// state bits are unmeasured in #307 (its addresses appear only
// in census lines), so -- the #305 miss, where SafeToDownload's
// GPU-modified requirement blocked the upload-only companion
// 100% -- the gate is relaxed for g177 exactly like companion306
// (!cpu_dirty && !buffer_modified, GPU-modified not required)
// and state bits log on every g177 skip/enqueue line so the
// verdict can see the actual state. Sidecars move to prefix
// g177dump308 (g177/companion/hub) in KYTY_PANELDUMP_DIR
// (arm: D:\Downloads\captures\g177dump308); raw .bc5 sidecar
// + BC5-decoded PPM (R/G channels, B=0) per dump. Census
// (#307) stays live for pshash/slot drift diagnosis.
struct PanelDumpState {
	static constexpr uint64_t kBoardCap   = 8;
	static constexpr uint64_t kHubCap     = 4;
	static constexpr int64_t  kBoardGapMs = 600000;
	static constexpr int64_t  kHubGapMs   = 300000;

	uint64_t board_dumps   = 0;
	uint64_t hub_dumps     = 0;
	uint64_t last_gen      = 0;
	int64_t  last_board_ms = -kBoardGapMs;
	int64_t  last_hub_ms   = -kHubGapMs;
	uint64_t suppressed    = 0;
	bool     enabled       = true;

	// True = dump this bind_tex hash event. index_out is 1-based per kind.
	bool Offer(bool board, int64_t now_ms, uint64_t generation, uint64_t& index_out) {
		index_out = 0;
		if (!enabled) {
			++suppressed;
			return false;
		}
		if (board) {
			// #303: no board dumps from hash cadence (the #302 coverage
			// failure); EpisodeDumpState owns board dumps. The board
			// fields above stay for the record and stay unused.
			(void)generation;
			++suppressed;
			return false;
		}
		const bool due = hub_dumps == 0 || now_ms - last_hub_ms >= kHubGapMs;
		if (!due || hub_dumps >= kHubCap) {
			++suppressed;
			return false;
		}
		last_hub_ms = now_ms;
		index_out   = ++hub_dumps;
		return true;
	}
};

struct PanelDumpRegion {
	uint32_t texels     = 0;
	uint32_t nonzero    = 0;
	uint32_t alpha_nz   = 0;
	uint32_t rgb_alpha0 = 0;
	uint32_t distinct   = 0;
};

struct PanelDumpRegions {
	PanelDumpRegion slot;
	PanelDumpRegion name;
	PanelDumpRegion right;
};

// Region stats over linear RGBA8 texels (pitch_texels row pitch,
// padding excluded). Distinct counts are exact (hash set per region).
inline PanelDumpRegions ComputePanelDumpRegions(const uint8_t* data, uint64_t size,
                                                uint32_t width, uint32_t height,
                                                uint32_t pitch_texels) {
	PanelDumpRegions regions;
	if (data == nullptr || width == 0 || height == 0 || pitch_texels < width ||
	    size < static_cast<uint64_t>(pitch_texels) * height * 4u) {
		return regions;
	}
	std::unordered_map<uint32_t, uint8_t> seen[3];
	for (uint32_t y = 0; y < height; y++) {
		const uint8_t* row = data + static_cast<uint64_t>(y) * pitch_texels * 4u;
		for (uint32_t x = 0; x < width; x++) {
			uint32_t dword = 0;
			std::memcpy(&dword, row + static_cast<uint64_t>(x) * 4u, 4);
			const int idx = x * 8u < width ? 0 : (x * 2u < width ? 1 : 2);
			PanelDumpRegion& region = idx == 0 ? regions.slot
			                        : idx == 1 ? regions.name
			                                   : regions.right;
			++region.texels;
			if (dword != 0) {
				++region.nonzero;
			}
			if ((dword >> 24u) != 0) {
				++region.alpha_nz;
			} else if ((dword & 0x00ffffffu) != 0) {
				++region.rgb_alpha0;
			}
			if (seen[idx].emplace(dword, uint8_t {1}).second) {
				++region.distinct;
			}
		}
	}
	return regions;
}

// Linear RGBA8 -> packed RGB (alpha dropped, pitch padding excluded).
inline std::vector<uint8_t> PanelDumpLinearToRgb(const uint8_t* data, uint64_t size,
                                                 uint32_t width, uint32_t height,
                                                 uint32_t pitch_texels) {
	std::vector<uint8_t> rgb;
	if (data == nullptr || width == 0 || height == 0 || pitch_texels < width ||
	    size < static_cast<uint64_t>(pitch_texels) * height * 4u) {
		return rgb;
	}
	rgb.resize(static_cast<size_t>(width) * height * 3u);
	for (uint32_t y = 0; y < height; y++) {
		const uint8_t* row = data + static_cast<uint64_t>(y) * pitch_texels * 4u;
		uint8_t*       dst = rgb.data() + static_cast<size_t>(y) * width * 3u;
		for (uint32_t x = 0; x < width; x++) {
			dst[x * 3u + 0u] = row[x * 4u + 0u];
			dst[x * 3u + 1u] = row[x * 4u + 1u];
			dst[x * 3u + 2u] = row[x * 4u + 2u];
		}
	}
	return rgb;
}

inline std::string PanelDumpFileName(bool board, uint64_t index, uint64_t tick,
                                     const char* ext) {
	char buf[128];
	std::snprintf(buf, sizeof(buf), "outfix338-%s-%llu-tick%llu.%s",
	              board ? "companion" : "hub",
	              static_cast<unsigned long long>(index),
	              static_cast<unsigned long long>(tick), ext);
	return buf;
}


// Episode trigger token: first unsigned integer in the trigger file
// (harness writes "<epoch-ms> <label>"). Trailing text is ignored.
inline bool ParseEpisodeToken(const char* text, uint64_t& token_out) {
	token_out = 0;
	if (text == nullptr) {
		return false;
	}
	const char* p = text;
	while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
		++p;
	}
	if (*p < '0' || *p > '9') {
		return false;
	}
	uint64_t value = 0;
	while (*p >= '0' && *p <= '9') {
		const uint64_t digit = static_cast<uint64_t>(*p - '0');
		if (value > (UINT64_MAX - digit) / 10u) {
			return false;
		}
		value = value * 10u + digit;
		++p;
	}
	token_out = value;
	return value != 0;
}

// Episode-triggered board dump state (#303, design note above).
// Pure: caller supplies now_ms and the polled file state, so the
// fixture drives every branch without touching the filesystem.
struct EpisodeDumpState {
	static constexpr uint64_t kEpisodeCap    = 8;
	static constexpr uint64_t kBurstDumps    = 3;
	static constexpr int64_t  kBurstOffsetMs[kBurstDumps] = {0, 600, 1800};
	static constexpr int64_t  kDebounceMs    = 4000;
	static constexpr int64_t  kBurstExpiryMs = 10000;
	static constexpr int64_t  kPollGapMs     = 100;

	enum Action : int {
		kNone      = 0,
		kAccepted  = 1,
		kStale     = 2,
		kDebounced = 3,
		kCap       = 4,
	};

	bool     enabled           = true;
	bool     baseline_set      = false;
	uint64_t max_token         = 0;
	uint64_t last_observed     = 0;
	uint64_t episodes_accepted = 0;
	uint64_t board_dumps       = 0;
	uint64_t debounced         = 0;
	uint64_t stale_ignored     = 0;
	uint64_t cap_refused       = 0;
	uint64_t burst_expired     = 0;
	uint64_t polls             = 0;
	uint64_t current_episode   = 0;
	uint64_t current_token     = 0;
	uint64_t burst_remaining   = 0;
	uint64_t burst_index       = 0; // dumps already taken in this burst
	int64_t  accept_ms         = 0;
	int64_t  last_accept_ms    = -kDebounceMs;
	int64_t  last_poll_ms      = -kPollGapMs;

	bool PollDue(int64_t now_ms) const {
		return enabled && now_ms - last_poll_ms >= kPollGapMs;
	}
	void MarkPolled(int64_t now_ms) {
		last_poll_ms = now_ms;
		++polls;
	}
	void ExpireBurst(int64_t now_ms) {
		if (burst_remaining > 0 && now_ms - accept_ms > kBurstExpiryMs) {
			burst_expired += burst_remaining;
			burst_remaining = 0;
		}
	}
	// One polled trigger-file observation. A token present at the
	// first observation is stale (left by a prior session): it sets
	// the baseline and never dumps. Only a strictly larger token is
	// a new episode; debounced/cap-refused tokens are consumed so
	// they cannot fire late.
	Action Observe(int64_t now_ms, bool present, uint64_t token) {
		if (!enabled) {
			return kNone;
		}
		ExpireBurst(now_ms);
		if (!baseline_set) {
			baseline_set  = true;
			max_token     = present ? token : 0;
			last_observed = present ? token : 0;
			if (present && token != 0) {
				++stale_ignored;
				return kStale;
			}
			return kNone;
		}
		if (!present || token == last_observed) {
			return kNone;
		}
		last_observed = token;
		if (token <= max_token) {
			++stale_ignored;
			return kStale;
		}
		max_token = token;
		if (episodes_accepted >= kEpisodeCap) {
			++cap_refused;
			return kCap;
		}
		if (episodes_accepted > 0 && now_ms - last_accept_ms < kDebounceMs) {
			++debounced;
			return kDebounced;
		}
		++episodes_accepted;
		current_episode = episodes_accepted;
		current_token   = token;
		burst_remaining = kBurstDumps;
		burst_index     = 0;
		accept_ms       = now_ms;
		last_accept_ms  = now_ms;
		return kAccepted;
	}
	bool BurstDue(int64_t now_ms) {
		ExpireBurst(now_ms);
		return enabled && burst_remaining > 0 &&
		       now_ms - accept_ms >= kBurstOffsetMs[burst_index];
	}
	// #315: burst still pending inside the expiry window,
	// offsets ignored. Only the g62 bind_draw witness consumes
	// this way (its serves are episode-forced by the draw TU at
	// the burst offsets, but a serve landing early/late inside
	// the window must still dump, never die on offset/wall/
	// milestone/dedup -- the #314 zero-burst break). Every
	// other surface keeps BurstDue/ConsumeBurst unchanged.
	bool BurstPending(int64_t now_ms) {
		ExpireBurst(now_ms);
		return enabled && burst_remaining > 0;
	}
	bool TakeBurst(uint64_t& episode_out, uint64_t& burst_out,
	               uint64_t& index_out, uint64_t& token_out) {
		--burst_remaining;
		episode_out = current_episode;
		burst_out   = ++burst_index;
		index_out   = ++board_dumps;
		token_out   = current_token;
		return true;
	}
	// Take the due burst dump. index_out is the session board-dump
	// index (1-based), burst_out the 1-based position in the burst.
	bool ConsumeBurst(int64_t now_ms, uint64_t& episode_out, uint64_t& burst_out,
	                  uint64_t& index_out, uint64_t& token_out) {
		episode_out = burst_out = index_out = token_out = 0;
		if (!BurstDue(now_ms)) {
			return false;
		}
		return TakeBurst(episode_out, burst_out, index_out, token_out);
	}
	// #315: take a pending burst dump immediately (g62
	// bind_draw only, see BurstPending above).
	bool ConsumeBurstImmediate(int64_t now_ms, uint64_t& episode_out,
	                           uint64_t& burst_out, uint64_t& index_out,
	                           uint64_t& token_out) {
		episode_out = burst_out = index_out = token_out = 0;
		if (!BurstPending(now_ms)) {
			return false;
		}
		return TakeBurst(episode_out, burst_out, index_out, token_out);
	}
};

inline std::string EpisodeDumpFileName(const char* surface, uint64_t episode,
                                       uint64_t burst, uint64_t tick,
                                       const char* ext) {
	char buf[128];
	std::snprintf(buf, sizeof(buf), "outfix338-%s-e%llu-b%llu-tick%llu.%s",
	              surface,
	              static_cast<unsigned long long>(episode),
	              static_cast<unsigned long long>(burst),
	              static_cast<unsigned long long>(tick), ext);
	return buf;
}

// #309 g177first309: #308 registered g177 x2 and hashed 5 unseen
// contents, but all 5 were stride_refused (hash%5 = 2,1,2,2,2) and
// no bind landed in a burst/episode window, so zero g177 dumps --
// a stride lottery, not evidence about the surface. HashDumpState
// therefore gains a deterministic "first" pool: the first
// first_cap unseen contents dump unconditionally (action kFirst,
// pool=first), ahead of episode/stride, so a sparse surface
// cannot be starved by hash arithmetic. first_cap defaults to 0
// and only g_g177_hash_state sets it (16); companion/board hash
// state is byte-identical to #308. Burst/episode/stride pools and
// caps are unchanged and take over once the first pool is spent;
// a repeat is still kSeen and never spends first_cap, and content
// dumped by the burst pool (NoteSeen) never reaches OfferHash.
// Sidecar filename prefix stays g177dump308-... (minimal diff);
// the arm step separates runs by KYTY_PANELDUMP_DIR=g177first309.
//
// Hash-change board dump state (#304, design note above). Pure:
// caller supplies the deferred content hash and the episode snapshot
// taken at enqueue (episode id + ms since that episode was accepted,
// -1 when no episode has been accepted), so the fixture drives every
// branch without GPU or filesystem. Dedup key is the contenthash
// stats.hash (guest-layout FNV), the same hash family the trace logs;
// the linear dump hash is logged separately as hash= on the
// paneldump line.
struct HashDumpState {
	static constexpr uint64_t kStrideMod        = 5;
	static constexpr uint64_t kStrideCap        = 26;
	static constexpr uint64_t kEpisodePoolCap   = 8;
	static constexpr uint64_t kPerEpisodeCap    = 4;
	static constexpr int64_t  kEpisodeWindowMs  = 120000;
	static constexpr uint64_t kSeenCap          = 512;

	enum Action : int {
		kSeen           = 0,
		kStride         = 1,
		kEpisode        = 2,
		kStrideRefused  = 3,
		kCapRefused     = 4,
		kSeenOverflow   = 5,
		kFirst          = 6, // #309 first pool
	};

	bool     enabled          = true;
	uint64_t first_cap        = 0; // #309: 0 = first pool off
	std::unordered_set<uint64_t> seen {};
	uint64_t offered          = 0;
	uint64_t unseen           = 0;
	uint64_t seen_repeat      = 0;
	uint64_t first_dumps      = 0; // #309
	uint64_t stride_dumps     = 0;
	uint64_t episode_dumps    = 0;
	uint64_t stride_refused   = 0;
	uint64_t cap_refused      = 0;
	uint64_t seen_overflow    = 0;
	uint64_t hash_dumps       = 0; // session hash-dump index source
	uint64_t pool_episode_id  = 0;
	uint64_t pool_episode_used = 0;

	// Record a hash dumped by another pool (episode burst) so the
	// hash pools never re-dump the same content.
	void NoteSeen(uint64_t hash) {
		if (seen.size() < kSeenCap) {
			seen.insert(hash);
		}
	}
	// One board bind_tex content hash. index_out is the 1-based
	// session hash-dump index when admitted, else 0. Every offered
	// hash enters the seen set (admitted or refused) so a repeat is
	// always kSeen, never a second admission chance.
	Action OfferHash(uint64_t hash, uint64_t episode_id,
	                 int64_t ms_since_episode, uint64_t& index_out) {
		index_out = 0;
		if (!enabled) {
			return kSeen;
		}
		++offered;
		if (seen.find(hash) != seen.end()) {
			++seen_repeat;
			return kSeen;
		}
		if (seen.size() >= kSeenCap) {
			++seen_overflow;
			return kSeenOverflow;
		}
		seen.insert(hash);
		++unseen;
		if (first_dumps < first_cap) {
			++first_dumps;
			index_out = ++hash_dumps;
			return kFirst;
		}
		if (episode_id != pool_episode_id) {
			pool_episode_id   = episode_id;
			pool_episode_used = 0;
		}
		const bool in_window = episode_id != 0 && ms_since_episode >= 0 &&
		                       ms_since_episode <= kEpisodeWindowMs;
		if (in_window && pool_episode_used < kPerEpisodeCap &&
		    episode_dumps < kEpisodePoolCap) {
			++pool_episode_used;
			++episode_dumps;
			index_out = ++hash_dumps;
			return kEpisode;
		}
		if (hash % kStrideMod == 0) {
			if (stride_dumps < kStrideCap) {
				++stride_dumps;
				index_out = ++hash_dumps;
				return kStride;
			}
			++cap_refused;
			return kCapRefused;
		}
		++stride_refused;
		return kStrideRefused;
	}
};

inline std::string HashDumpFileName(const char* surface, uint64_t index,
                                    uint64_t tick, const char* ext) {
	char buf[128];
	std::snprintf(buf, sizeof(buf), "outfix338-%s-h%llu-tick%llu.%s", surface,
	              static_cast<unsigned long long>(index),
	              static_cast<unsigned long long>(tick), ext);
	return buf;
}

// Companion dump pure core (#305, design note above). Shape is the
// sampled board_composite companion: guest BC3, exactly 1024x1024.
// Registration (experiments.h) decides which such address is the
// companion; shape alone admits 49 distinct textures in the sample.
[[nodiscard]] constexpr bool CompanionShape(bool guest_bc3, uint32_t width,
                                            uint32_t height) {
	return guest_bc3 && width == 1024u && height == 1024u;
}

// Dump kind from host format code (PanelTraceFormatCode): 1 = BC3
// block host image (raw .bc3 sidecar + decoded PPM), 2 = RGBA8 host
// image (raw .rgba + PPM, the #302 path), 0 = not dumpable. The
// sample's view fmt 138 is BC3 sRGB block, so kind 1 is expected;
// kind 2 covers a host-side expansion, kind 0 logs a bounded skip
// instead of silently dumping nothing.
[[nodiscard]] constexpr int CompanionDumpKind(bool guest_bc3, int format_code,
                                              uint32_t width, uint32_t height) {
	if (!CompanionShape(guest_bc3, width, height)) {
		return 0;
	}
	if (format_code == 3 || format_code == 4) {
		return 1;
	}
	if (format_code == 1 || format_code == 2) {
		return 2;
	}
	return 0;
}

// Linear mip0 copy size: BC3 is 16 bytes per 4x4 block; RGBA8 is
// 4 bytes per texel. 1024x1024 -> 1 MiB / 4 MiB.
[[nodiscard]] constexpr uint64_t CompanionDumpSize(int kind, uint32_t width,
                                                   uint32_t height) {
	if (kind == 1) {
		return static_cast<uint64_t>((width + 3u) / 4u) * ((height + 3u) / 4u) * 16u;
	}
	if (kind == 2) {
		return static_cast<uint64_t>(width) * height * 4u;
	}
	return 0;
}

// G177 dump pure core (#308, design note above). Shape is the
// census board_composite slot-0 texture: guest BC5 UNorm (fmt
// 177), exactly 1024x1024. Registration (experiments.h) decides
// which such address is the board surface; shape alone names
// hundreds of addresses in the #307 census.
[[nodiscard]] constexpr bool G177Shape(bool guest_bc5, uint32_t width,
                                       uint32_t height) {
	return guest_bc5 && width == 1024u && height == 1024u;
}

// Dump kind from host format code (PanelTraceFormatCode): 3 = BC5
// block host image (raw .bc5 sidecar + decoded PPM), 2 = RGBA8
// host image (raw .rgba + PPM, host-side expansion), 0 = not
// dumpable (bounded skip logs guest/host format instead of
// silently dumping nothing). Codes 5/6 are BC5 UNorm/SNorm.
[[nodiscard]] constexpr int G177DumpKind(bool guest_bc5, int format_code,
                                         uint32_t width, uint32_t height) {
	if (!G177Shape(guest_bc5, width, height)) {
		return 0;
	}
	if (format_code == 5 || format_code == 6) {
		return 3;
	}
	if (format_code == 1 || format_code == 2) {
		return 2;
	}
	return 0;
}

// Linear mip0 copy size: BC5 is 16 bytes per 4x4 block (same as
// BC3); RGBA8 is 4 bytes per texel. 1024x1024 -> 1 MiB / 4 MiB.
[[nodiscard]] constexpr uint64_t G177DumpSize(int kind, uint32_t width,
                                              uint32_t height) {
	if (kind == 3) {
		return static_cast<uint64_t>((width + 3u) / 4u) * ((height + 3u) / 4u) * 16u;
	}
	if (kind == 2) {
		return static_cast<uint64_t>(width) * height * 4u;
	}
	return 0;
}

[[nodiscard]] constexpr bool G177Eligible(int kind, uint32_t samples,
                                          uint32_t backing_samples,
                                          uint32_t levels, uint32_t layers) {
	return kind != 0 && samples == 1 && backing_samples == 1 && levels >= 1 &&
	       layers >= 1;
}

// G71/G62 dump pure core (#310, design note in experiments.h).
// Shapes are the census board_composite textures: g71 guest fmt
// 71 (k16_16_16_16Float, host eR16G16B16A16Sfloat, fmtcode 7)
// exactly 128x128; g62 guest fmt 62 (k32_32UInt, host
// eR32G32Uint, fmtcode 8) exactly 64x4. Both are 8 bytes/texel
// uncompressed, so mip0 is 128 KiB / 2 KiB. Registration
// (experiments.h) decides which such address is the board
// surface; shape alone is common scene-wide for g71. Dump kinds:
// 4 = RGBA16F (raw .rgba16f + decoded PPM), 5 = g62 8 B/texel
// (fmtcode 8 RG32UI: raw .rg32ui + PPM visualisation; #314
// fmtcode 9 RGBA16UI via id-match only: raw .rgba16ui, no
// decode/PPM; the raw sidecar is the evidence either way).
[[nodiscard]] constexpr bool G71Shape(bool guest_fmt71, uint32_t width,
                                      uint32_t height) {
	return guest_fmt71 && width == 128u && height == 128u;
}
[[nodiscard]] constexpr bool G62Shape(bool guest_fmt62, uint32_t width,
                                      uint32_t height) {
	return guest_fmt62 && width == 64u && height == 4u;
}
[[nodiscard]] constexpr int G71DumpKind(bool guest_fmt71, int format_code,
                                        uint32_t width, uint32_t height) {
	return G71Shape(guest_fmt71, width, height) && format_code == 7 ? 4 : 0;
}
[[nodiscard]] constexpr int G62DumpKind(bool guest_fmt62, int format_code,
                                        uint32_t width, uint32_t height) {
	return G62Shape(guest_fmt62, width, height) && format_code == 8 ? 5 : 0;
}
[[nodiscard]] constexpr uint64_t G71G62DumpSize(int kind, uint32_t width,
                                                uint32_t height) {
	return kind == 4 || kind == 5
	           ? static_cast<uint64_t>(width) * height * 8u
	           : 0;
}

// #311 instrument fix (pure core; #310 verdict in REPORT.md).
// g71/g62 shapes are witnessed at bind_tex AND bind_storage
// (g62 never texture-bound in #310; g71 s2 state=216 carries
// the storage bit and texture-bound once vs s9's 163).
// Companion/g177/board shapes stay bind_tex-only at their call
// sites; this predicate gates only the g71/g62 shapes.
[[nodiscard]] constexpr bool G71G62PointAccepted(int point) {
	return point == PanelContentBindTex || point == PanelContentBindStorage;
}
// #312: g62 additionally at bind_draw (draw-requested witness,
// see experiments.h); g71 acceptance unchanged, companion/
// g177/board shapes stay bind_tex-only at their call sites.
[[nodiscard]] constexpr bool G62PointAccepted(int point) {
	return G71G62PointAccepted(point) || point == PanelContentBindDraw;
}
// #313 branch-3 fix pure core (design in experiments.h).
// Census over ALL slot images per drawpoll serve: id-match
// (slot_id equality, generation included so slot reuse after
// delete cannot false-match; packed 0 = unpublished, never
// matches) vs legacy match (guest fmt62 + 64x4 + registered
// address, the #312 predicate), plus near-miss counts that
// separate the found=0 hypotheses: n_addr (registered
// address, any shape/fmt), n_shapefmt (fmt62 64x4, any
// address), n_addrshape (registered address + 64x4, any
// guest fmt). Offer returns capture flags for the first
// id-match (1) and first legacy-match (2) row so the caller
// snapshots those rows' stored identity; id priority over
// legacy is G62FoundViaName. usable = registered &&
// !depth_id && !data.Empty() for the captured row (the
// RefreshImage guard), so a present-but-unusable row is
// named, not silent.
struct G62CensusRow {
	uint32_t index           = 0;
	uint32_t generation      = 0;
	uint64_t addr            = 0;
	uint32_t width           = 0;
	uint32_t height          = 0;
	bool     guest_fmt62     = false;
	bool     addr_registered = false;
	bool     usable          = false;
};
struct G62SlotCensus {
	uint64_t n_slots     = 0;
	uint64_t n_id        = 0;
	uint64_t n_addr      = 0;
	uint64_t n_shapefmt  = 0;
	uint64_t n_addrshape = 0;
	bool     id_seen     = false;
	bool     legacy_seen = false;
	bool     id_usable   = false;
	bool     legacy_usable = false;
	uint32_t Offer(const G62CensusRow& row, uint64_t want_packed) {
		++n_slots;
		const bool id_match =
		    want_packed != 0 &&
		    Common::Experiments::PanelTracePackG62DrawImageId(
		        row.index, row.generation) == want_packed;
		const bool shapefmt = G62Shape(row.guest_fmt62, row.width, row.height);
		const bool addrshape =
		    row.addr_registered && row.width == 64u && row.height == 4u;
		const bool legacy = shapefmt && row.addr_registered;
		n_id += id_match ? 1u : 0u;
		n_addr += row.addr_registered ? 1u : 0u;
		n_shapefmt += shapefmt ? 1u : 0u;
		n_addrshape += addrshape ? 1u : 0u;
		uint32_t flags = 0;
		if (id_match && !id_seen) {
			id_seen   = true;
			id_usable = row.usable;
			flags |= 1u;
		}
		if (legacy && !legacy_seen) {
			legacy_seen   = true;
			legacy_usable = row.usable;
			flags |= 2u;
		}
		return flags;
	}
};
[[nodiscard]] constexpr const char* G62FoundViaName(bool id_seen,
                                                    bool legacy_seen) {
	return id_seen ? "id" : legacy_seen ? "legacy" : "none";
}
// Drawpoll audit gate: cap-16 regular lines plus at most 2
// transition lines beyond the cap (first found=1, first
// n_id>=1), so a late flip after identical found=0 lines
// spent the cap is never silent. A transition already seen
// inside the cap never re-logs.
struct G62DrawpollAuditGate {
	static constexpr uint64_t kCap = 16;
	uint64_t                  lines       = 0;
	bool                      found_logged = false;
	bool                      nid_logged   = false;
	bool Offer(bool found, uint64_t n_id) {
		const bool regular    = lines < kCap;
		const bool transition = !regular &&
		                        ((found && !found_logged) ||
		                         (n_id >= 1 && !nid_logged));
		if (!regular && !transition) {
			return false;
		}
		if (regular) {
			++lines;
		}
		if (found) {
			found_logged = true;
		}
		if (n_id >= 1) {
			nid_logged = true;
		}
		return true;
	}
};
// Eligibility override: exact packed published id at
// bind_draw only (never bind_tex/bind_storage, never the
// 0 sentinel). Finding the image is not enough --
// PanelContentHashMaybe re-gates on stored shape/address
// and derives kind/size/copy extent from the stored row,
// so a non-canonical id-match forces the canonical 64x4
// geometry only when the host texel is provably 8 bytes
// (format_code 8 = eR32G32Uint or, #314, 9 =
// eR16G16B16A16Uint -- #313 census pixfmt=95 fmtcode=0
// blocked every dump on this guard), the stored extent
// contains 64x4, and the backing holds 2048 bytes. Each
// guard independently blocks (kind 0, bounded
// reason=g62_idmatch_shape skip at the call site); a 2048
// copy is never issued out of a smaller extent or a
// different texel size. Canonical legacy rows keep the
// #312 geometry byte-identical (forced=false).
[[nodiscard]] constexpr bool G62IdMatch(int point, uint64_t published_packed,
                                        uint32_t index, uint32_t generation) {
	return point == PanelContentBindDraw && published_packed != 0 &&
	       published_packed ==
	           Common::Experiments::PanelTracePackG62DrawImageId(index,
	                                                             generation);
}
// #319 board_tex dump pure core: guest fmt 56 (k8_8_8_8UNorm)
// exactly 1024x512, host RGBA8 (fmtcode 1/2). Kind 6 = RGBA8
// linear mip0 (raw .rgba + PPM, 2 MiB). Identity at bind_draw is
// the exact published image_id (G62IdMatch predicate reused: point
// + packed id equality); shape guards below decide dumpability.
[[nodiscard]] constexpr bool BoardTexShape(bool guest_fmt56, uint32_t width,
                                           uint32_t height) {
	return guest_fmt56 && width == 1024u && height == 512u;
}
[[nodiscard]] constexpr int BoardTexDumpKind(bool guest_fmt56, int format_code,
                                             uint32_t width, uint32_t height) {
	return BoardTexShape(guest_fmt56, width, height) &&
	               (format_code == 1 || format_code == 2)
	           ? 6
	           : 0;
}
[[nodiscard]] constexpr uint64_t BoardTexDumpSize(int kind, uint32_t width,
                                                  uint32_t height) {
	return kind == 6 ? static_cast<uint64_t>(width) * height * 4u : 0;
}
[[nodiscard]] constexpr bool G62IdMatchForceDumpOk(int format_code,
                                                   uint32_t stored_width,
                                                   uint32_t stored_height,
                                                   uint64_t data_size) {
	return (format_code == 8 || format_code == 9) && stored_width >= 64u &&
	       stored_height >= 4u && data_size >= 2048u;
}
// #314 dump decode/label pure core: kind 5 + fmtcode 8 is
// RG32UI (decode + .rg32ui, as #313); kind 5 + fmtcode 9 is
// RGBA16UI raw-only (.rgba16ui sidecar verbatim, no RG32UI
// decode, no PPM -- decode offline as 4x u16/texel). Any
// other kind-5 fmtcode cannot arise (legacy kind 5 requires
// fmtcode 8, forced kind 5 requires 8-or-9) and is labelled
// raw, never rg32ui.
[[nodiscard]] constexpr bool G62DecodeRg32uiOk(int kind, int format_code) {
	return kind == 5 && format_code == 8;
}
[[nodiscard]] constexpr bool G62RawOnlyDump(int kind, int format_code) {
	return kind == 5 && format_code == 9;
}
[[nodiscard]] constexpr const char* G62RawKindName(int kind,
                                                   int format_code) {
	if (kind != 5) {
		return "rgba";
	}
	return format_code == 9 ? "rgba16ui"
	       : format_code == 8 ? "rg32ui"
	                          : "raw";
}
[[nodiscard]] constexpr bool G62CopyExtentWithinStored(uint32_t copy_width,
                                                       uint32_t copy_height,
                                                       uint32_t stored_width,
                                                       uint32_t stored_height) {
	return copy_width <= stored_width && copy_height <= stored_height;
}
struct G62DumpGeometry {
	int      kind   = 0;
	uint32_t width  = 0;
	uint32_t height = 0;
	uint64_t size   = 0;
	bool     forced = false;
};
[[nodiscard]] constexpr G62DumpGeometry G62Geometry(bool legacy_g62,
                                                    bool g62_idmatch,
                                                    bool guest_fmt62,
                                                    int format_code,
                                                    uint32_t stored_width,
                                                    uint32_t stored_height,
                                                    uint64_t data_size) {
	if (legacy_g62 &&
	    G62DumpKind(guest_fmt62, format_code, stored_width, stored_height) ==
	        5) {
		return {5, stored_width, stored_height,
		        G71G62DumpSize(5, stored_width, stored_height), false};
	}
	if (g62_idmatch &&
	    G62IdMatchForceDumpOk(format_code, stored_width, stored_height,
	                          data_size)) {
		return {5, 64u, 4u, 2048u, true};
	}
	return {0, stored_width, stored_height, 0, false};
}
// Mip0-capped effective size for eligible g71/g62: the size
// gate, guest snapshot, download, barrier, stats and deferred
// op all run on the linear mip0 bytes (g71 128 KiB, g62 2 KiB),
// never the backing (g71 s2 backing is 16 MiB vs mip0 128 KiB;
// #310 skipped it reason=size). Non-g71/g62 kinds (kind 0 =
// ineligible or another surface) keep the backing size, so
// normal sizes are unchanged.
[[nodiscard]] constexpr uint64_t G71G62EffectiveSize(int kind, uint32_t width,
                                                     uint32_t height,
                                                     uint64_t backing_size) {
	return kind == 4 || kind == 5 ? G71G62DumpSize(kind, width, height)
	                               : backing_size;
}
// Bounded audit-line cap, one instance per surface per audit
// class (#311: the shared cap 16 was wholly consumed by
// pre-register g71 s9 lines in #310, leaving g62/s2 with no
// audit visibility). Caller holds m_lock; no synchronization.
struct PanelAuditCap {
	static constexpr uint64_t kCap = 16;
	uint64_t                  lines = 0;
	bool Offer() {
		if (lines >= kCap) {
			return false;
		}
		++lines;
		return true;
	}
};

// Half-float -> float (IEEE 754 binary16, incl. subnormal/inf/nan).
[[nodiscard]] constexpr float PanelHalfToFloat(uint16_t h) {
	const uint32_t sign = static_cast<uint32_t>(h >> 15u) & 1u;
	const uint32_t exp  = static_cast<uint32_t>(h >> 10u) & 31u;
	const uint32_t frac = static_cast<uint32_t>(h) & 1023u;
	float          v;
	if (exp == 0) {
		v = static_cast<float>(frac) * (1.0f / 16777216.0f); // frac * 2^-24
	} else if (exp == 31) {
		v = frac != 0 ? 0.0f : 1.0e30f; // nan -> 0, inf -> clamp-high
	} else {
		float scale = 1.0f;
		const int e = static_cast<int>(exp) - 15;
		for (int i = 0; i < (e < 0 ? -e : e); i++) {
			scale = e < 0 ? scale * 0.5f : scale * 2.0f;
		}
		v = (1.0f + static_cast<float>(frac) / 1024.0f) * scale;
	}
	return sign != 0 ? -v : v;
}
[[nodiscard]] constexpr uint8_t PanelFloatToByte(float v) {
	if (!(v > 0.0f)) {
		return 0;
	}
	if (v >= 1.0f) {
		return 255;
	}
	return static_cast<uint8_t>(v * 255.0f + 0.5f);
}
// RGBA16F mip0 -> packed RGBA8 (clamp 0..1), row pitch = width.
inline std::vector<uint8_t> DecodeRgba16fToRgba(const uint8_t* data,
                                                uint64_t size, uint32_t width,
                                                uint32_t height) {
	std::vector<uint8_t> rgba;
	if (data == nullptr || width == 0 || height == 0 ||
	    size < G71G62DumpSize(4, width, height)) {
		return rgba;
	}
	rgba.resize(static_cast<size_t>(width) * height * 4u);
	for (uint64_t i = 0; i < static_cast<uint64_t>(width) * height; i++) {
		for (uint32_t c = 0; c < 4; c++) {
			uint16_t h = 0;
			std::memcpy(&h, data + i * 8u + c * 2u, 2);
			rgba[static_cast<size_t>(i) * 4u + c] =
			    PanelFloatToByte(PanelHalfToFloat(h));
		}
	}
	return rgba;
}
// RG32UI mip0 -> packed RGBA8 visualisation: R/G = low bytes of
// the two uint32 channels, B = second byte of R, A = 255. The raw
// .rg32ui sidecar carries the exact values; this only makes
// structure (flat vs patterned vs text-like) visible in the PPM.
inline std::vector<uint8_t> DecodeRg32uiToRgba(const uint8_t* data,
                                               uint64_t size, uint32_t width,
                                               uint32_t height) {
	std::vector<uint8_t> rgba;
	if (data == nullptr || width == 0 || height == 0 ||
	    size < G71G62DumpSize(5, width, height)) {
		return rgba;
	}
	rgba.resize(static_cast<size_t>(width) * height * 4u);
	for (uint64_t i = 0; i < static_cast<uint64_t>(width) * height; i++) {
		uint32_t r = 0, g = 0;
		std::memcpy(&r, data + i * 8u, 4);
		std::memcpy(&g, data + i * 8u + 4u, 4);
		rgba[static_cast<size_t>(i) * 4u + 0u] = static_cast<uint8_t>(r);
		rgba[static_cast<size_t>(i) * 4u + 1u] = static_cast<uint8_t>(g);
		rgba[static_cast<size_t>(i) * 4u + 2u] =
		    static_cast<uint8_t>(r >> 8u);
		rgba[static_cast<size_t>(i) * 4u + 3u] = 255;
	}
	return rgba;
}

// Relaxed download gate for registered companion/g177 surfaces
// (#306/#308): host copy is current when not cpu/buffer dirty;
// GPU-modified is not required (upload-only textures never set
// it, and requiring it blocked every companion bind in #305).
[[nodiscard]] constexpr bool PanelSurfaceDownloadSafe(bool cpu_dirty,
                                                      bool buffer_modified) {
	return !cpu_dirty && !buffer_modified;
}

// BC3 (DXT5) mip0 decode to packed RGBA8, row pitch = width texels.
// Alpha block: endpoints a0/a1 + 3-bit indices (8-value ramp when
// a0 > a1, 6-value + 0/255 otherwise). Color block: RGB565 endpoints
// c0/c1 + 2-bit indices, always the 4-color ramp (BC3 has no
// 1-bit-alpha mode). Returns empty on a short buffer; the raw .bc3
// sidecar is written regardless, so a decode failure loses only
// the PPM/region stats, never the evidence.
inline std::vector<uint8_t> DecodeBc3ToRgba(const uint8_t* data, uint64_t size,
                                            uint32_t width, uint32_t height) {
	std::vector<uint8_t> rgba;
	if (data == nullptr || width == 0 || height == 0 ||
	    size < CompanionDumpSize(1, width, height)) {
		return rgba;
	}
	rgba.resize(static_cast<size_t>(width) * height * 4u);
	const uint32_t blocks_x = (width + 3u) / 4u;
	const uint32_t blocks_y = (height + 3u) / 4u;
	for (uint32_t by = 0; by < blocks_y; by++) {
		for (uint32_t bx = 0; bx < blocks_x; bx++) {
			const uint8_t* block =
			    data + (static_cast<uint64_t>(by) * blocks_x + bx) * 16u;
			uint8_t alpha[8];
			alpha[0] = block[0];
			alpha[1] = block[1];
			if (alpha[0] > alpha[1]) {
				for (int i = 1; i <= 6; i++) {
					alpha[1 + i] = static_cast<uint8_t>(
					    ((7 - i) * alpha[0] + i * alpha[1]) / 7);
				}
			} else {
				for (int i = 1; i <= 4; i++) {
					alpha[1 + i] = static_cast<uint8_t>(
					    ((5 - i) * alpha[0] + i * alpha[1]) / 5);
				}
				alpha[6] = 0;
				alpha[7] = 255;
			}
			uint64_t alpha_bits = 0;
			for (int i = 0; i < 6; i++) {
				alpha_bits |= static_cast<uint64_t>(block[2 + i]) << (8 * i);
			}
			const uint16_t c0 = static_cast<uint16_t>(block[8] | (block[9] << 8u));
			const uint16_t c1 = static_cast<uint16_t>(block[10] | (block[11] << 8u));
			uint8_t        color[4][3];
			const auto     expand = [](uint16_t c, uint8_t* rgb) {
				const uint32_t r = (c >> 11u) & 31u;
				const uint32_t g = (c >> 5u) & 63u;
				const uint32_t b = c & 31u;
				rgb[0]           = static_cast<uint8_t>((r << 3u) | (r >> 2u));
				rgb[1]           = static_cast<uint8_t>((g << 2u) | (g >> 4u));
				rgb[2]           = static_cast<uint8_t>((b << 3u) | (b >> 2u));
			};
			expand(c0, color[0]);
			expand(c1, color[1]);
			for (int ch = 0; ch < 3; ch++) {
				color[2][ch] = static_cast<uint8_t>(
				    (2 * color[0][ch] + color[1][ch]) / 3);
				color[3][ch] = static_cast<uint8_t>(
				    (color[0][ch] + 2 * color[1][ch]) / 3);
			}
			uint32_t color_bits = 0;
			for (int i = 0; i < 4; i++) {
				color_bits |= static_cast<uint32_t>(block[12 + i]) << (8 * i);
			}
			for (uint32_t y = 0; y < 4; y++) {
				for (uint32_t x = 0; x < 4; x++) {
					const uint32_t px = bx * 4u + x;
					const uint32_t py = by * 4u + y;
					if (px >= width || py >= height) {
						continue;
					}
					const uint32_t texel     = y * 4u + x;
					const uint32_t a_index   = static_cast<uint32_t>(
					    (alpha_bits >> (3u * texel)) & 7u);
					const uint32_t c_index   = (color_bits >> (2u * texel)) & 3u;
					uint8_t*       dst       =
					    rgba.data() + (static_cast<size_t>(py) * width + px) * 4u;
					dst[0] = color[c_index][0];
					dst[1] = color[c_index][1];
					dst[2] = color[c_index][2];
					dst[3] = alpha[a_index];
				}
			}
		}
	}
	return rgba;
}

// BC5 mip0 decode to packed RGBA8, row pitch = width texels.
// Two BC4 blocks per 4x4 block: R channel bytes 0-7, G channel
// bytes 8-15; each is endpoints e0/e1 + 3-bit indices (8-value
// ramp when e0 > e1, 6-value + 0/255 otherwise, the BC3 alpha
// ramp). Output R/G carry the two channels, B=0, A=255, so the
// PPM shows each channel in its own colour. Returns empty on a
// short buffer; the raw .bc5 sidecar is written regardless, so
// a decode failure loses only the PPM/region stats.
inline std::vector<uint8_t> DecodeBc5ToRgba(const uint8_t* data, uint64_t size,
                                            uint32_t width, uint32_t height) {
	std::vector<uint8_t> rgba;
	if (data == nullptr || width == 0 || height == 0 ||
	    size < G177DumpSize(3, width, height)) {
		return rgba;
	}
	rgba.resize(static_cast<size_t>(width) * height * 4u);
	const uint32_t blocks_x = (width + 3u) / 4u;
	const uint32_t blocks_y = (height + 3u) / 4u;
	const auto     channel  = [](const uint8_t* block, uint32_t texel) {
		uint8_t ramp[8];
		ramp[0] = block[0];
		ramp[1] = block[1];
		if (ramp[0] > ramp[1]) {
			for (int i = 1; i <= 6; i++) {
				ramp[1 + i] = static_cast<uint8_t>(
				    ((7 - i) * ramp[0] + i * ramp[1]) / 7);
			}
		} else {
			for (int i = 1; i <= 4; i++) {
				ramp[1 + i] = static_cast<uint8_t>(
				    ((5 - i) * ramp[0] + i * ramp[1]) / 5);
			}
			ramp[6] = 0;
			ramp[7] = 255;
		}
		uint64_t bits = 0;
		for (int i = 0; i < 6; i++) {
			bits |= static_cast<uint64_t>(block[2 + i]) << (8 * i);
		}
		return ramp[static_cast<uint32_t>((bits >> (3u * texel)) & 7u)];
	};
	for (uint32_t by = 0; by < blocks_y; by++) {
		for (uint32_t bx = 0; bx < blocks_x; bx++) {
			const uint8_t* block =
			    data + (static_cast<uint64_t>(by) * blocks_x + bx) * 16u;
			for (uint32_t y = 0; y < 4; y++) {
				for (uint32_t x = 0; x < 4; x++) {
					const uint32_t px = bx * 4u + x;
					const uint32_t py = by * 4u + y;
					if (px >= width || py >= height) {
						continue;
					}
					const uint32_t texel = y * 4u + x;
					uint8_t*       dst =
					    rgba.data() + (static_cast<size_t>(py) * width + px) * 4u;
					dst[0] = channel(block, texel);
					dst[1] = channel(block + 8, texel);
					dst[2] = 0;
					dst[3] = 255;
				}
			}
		}
	}
	return rgba;
}

// Content-hash throttle + panel-dump state: TU-wide, not function
// statics (same reasoning as the dedup table above).
std::mutex           g_panelcontent_mutex;
PanelContentThrottle g_panelcontent_throttle;
PanelDumpState       g_paneldump_state;
EpisodeDumpState     g_episodedump_state;
HashDumpState        g_hashdump_state;
// #305: companion-only throttle + hash state (board/hub keep the
// pair above; episode state is shared, burst consumed only on
// companion binds). Separate caps so neither surface starves
// the other's hash cadence.
PanelContentThrottle g_companion_throttle;
HashDumpState        g_companion_hash_state {.first_cap = 16}; // #319: sparse-surface first pool, atlas lane
// #308: g177-only episode burst + throttle + hash state (same
// named caps as companion; separate state so companion/hub
// cadence and dumps are unchanged). The g177 episode state
// observes the same trigger polls as the companion one.
// #309: g177 hash state alone gets first_cap=16 (deterministic
// first pool); companion/board keep the first_cap=0 default.
EpisodeDumpState     g_g177_episode_state;
PanelContentThrottle g_g177_throttle;
HashDumpState        g_g177_hash_state {.first_cap = 16};
// #310: g71/g62 each get own episode-burst + throttle + hash
// state at the same named caps, first_cap=16 per surface
// (sparse-surface rule: first 16 unseen contents dump
// unconditionally, no stride lottery), so companion/g177/hub
// cadence and dumps are unchanged and no surface starves another.
EpisodeDumpState     g_g71_episode_state;
PanelContentThrottle g_g71_throttle;
HashDumpState        g_g71_hash_state {.first_cap = 16};
EpisodeDumpState     g_g62_episode_state;
// #319: board_tex own episode-burst + throttle + hash state
// (first_cap=16), observing the same trigger polls; atlas s5
// reuses the companion lane + shared episode burst above.
EpisodeDumpState     g_boardtex_episode_state;
PanelContentThrottle g_boardtex_throttle;
HashDumpState        g_boardtex_hash_state {.first_cap = 16};
PanelContentThrottle g_g62_throttle;
HashDumpState        g_g62_hash_state {.first_cap = 16};

} // namespace

// Panel content hash (#300 branch-3 pre-stage). Caller holds m_lock
// (FindTexture / FindRenderTarget / ClearImage all do). Records a
// download copy of the host panel into the shared Download utility
// buffer -- the same path DownloadImageMemory uses, minus the guest
// write -- snapshots guest bytes at enqueue, and hashes both in a
// priority deferred operation (runs after the GPU completes the
// submission containing the copy; m_master.Wait(tick) in
// PriorityOperationsThread). Never EXITs: every refusal is a bounded
// contenthash-skip line so a blind probe is visible at the gate.
// Perturbation, stated plainly: Image::Download ends rendering and
// transitions the panel to TransferSrcOptimal with AllCommands->Copy
// barriers; the next compose/sample transits back. A missing-barrier /
// layout race could therefore be masked on hashed cycles -- boards
// going clean only in this session is itself a branch (REPORT.md).
// #334 frame-witness readback band line (strip/panel host copy).
static bool FrameWitnessCacheOn() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_MAGENTA_FRAMEWITNESS");
		return v != nullptr && v[0] == '1' && v[1] == '\0';
	}();
	return on;
}
static void FrameWitnessReadbackLine(const char* surface, int point,
                                     uint64_t address, uint64_t tick,
                                     const uint8_t* host,
                                     uint64_t size, uint32_t width) {
	namespace Exp = Common::Experiments;
	if (!FrameWitnessCacheOn()) {
		return;
	}
	uint64_t bands[Exp::kFrameBandCount] = {};
	uint64_t nonzero = 0;
	int32_t  bx0 = -1, by0 = -1, bx1 = -1, by1 = -1;
	Exp::FrameWitnessBandCensus(host, size, width, bands, nonzero,
	                            bx0, by0, bx1, by1);
	std::printf(
	    "NHL27FRAMEWITNESS readback surface=%s point=%s addr=0x%llx "
	    "tick=%llu nonzero=%llu bbox=%d,%d,%d,%d "
	    "bands=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
	    "%llu,%llu\n",
	    surface, PanelContentPointName(point),
	    static_cast<unsigned long long>(address),
	    static_cast<unsigned long long>(tick),
	    static_cast<unsigned long long>(nonzero), bx0, by0, bx1, by1,
	    static_cast<unsigned long long>(bands[0]),
	    static_cast<unsigned long long>(bands[1]),
	    static_cast<unsigned long long>(bands[2]),
	    static_cast<unsigned long long>(bands[3]),
	    static_cast<unsigned long long>(bands[4]),
	    static_cast<unsigned long long>(bands[5]),
	    static_cast<unsigned long long>(bands[6]),
	    static_cast<unsigned long long>(bands[7]),
	    static_cast<unsigned long long>(bands[8]),
	    static_cast<unsigned long long>(bands[9]),
	    static_cast<unsigned long long>(bands[10]),
	    static_cast<unsigned long long>(bands[11]));
	std::fflush(stdout);
}
void TextureCache::PanelContentHashMaybe(ImageId id, int point) {
	auto&       image = m_slot_images[id];
	const auto& info  = image.info;
	// Strip content witness (#330 outfix338): a registered
	// 832x112 strip at the composite bind_tex point (copy ordered
	// after compose, before sample) or pre_clear. Linear mip0
	// copy of every layer (cap 4) into the Download utility
	// buffer, magenta-texel census in the deferred host op:
	// magenta present here + blank board slot = downstream
	// composite/address/layer fault; absent = quad never landed
	// or was overwritten before this point (sequence + clear/
	// upload census bound by what; compute has no hook).
	// Perturbation as panel hash: download ends rendering and
	// transits to TransferSrcOptimal; boards clean only in this
	// session is itself a branch. Cap 256 (#331), gap 500 ms, first per
	// address exempt; refusals are bounded skip lines.
	if ((point == PanelContentBindTex || point == PanelContentPreClear) &&
	    info.extent.width == 832 && info.extent.height == 112 &&
	    Common::Experiments::MagentaStripKnown(info.data.address)) {
		namespace Exp = Common::Experiments;
		static Exp::MagentaWitnessState hash_state;
		static Exp::SeenAddrSet<64> seen_set; // claudefix332
		const bool first_for_addr =
		    seen_set.FirstForAddr(info.data.address);
		const int64_t now_ms = static_cast<int64_t>(
		    std::chrono::duration_cast<std::chrono::milliseconds>(
		        std::chrono::steady_clock::now().time_since_epoch())
		        .count());
		const uint32_t layers = info.resources.layers;
		const uint64_t layer_size =
		    static_cast<uint64_t>(info.extent.width) * info.extent.height * 4u;
		const char* refuse = nullptr;
		if (info.samples != 1 || image.backing.samples != 1) {
			refuse = "msaa";
		} else if (info.bytes_per_block != 4) {
			refuse = "bytes_per_block";
		} else if (layers == 0 || layers > 4) {
			refuse = "layers";
		} else if (image.IsCpuDirty() || image.IsBufferModified()) {
			refuse = "cpu_or_buffer_dirty";
		}
		if (refuse != nullptr) {
			++hash_state.read_fail;
			if (hash_state.read_fail <= 16) {
				std::printf("NHL27MAGENTA witness-hash-skip point=%s "
				            "addr=0x%llx reason=%s samples=%u bpb=%u "
				            "layers=%u read_fail=%llu\n",
				            PanelContentPointName(point),
				            static_cast<unsigned long long>(info.data.address),
				            refuse, info.samples, info.bytes_per_block,
				            layers,
				            static_cast<unsigned long long>(hash_state.read_fail));
				std::fflush(stdout);
			}
			return;
		}
		if (!hash_state.OfferHash(now_ms, first_for_addr)) {
			return;
		}
		if (first_for_addr) {
			const bool recorded = seen_set.Record(info.data.address);
			static uint64_t seen_overflow = 0;
			if (!recorded) {
				// #331: visible, never silent -- this address gets
				// first_for_addr treatment every hash offer.
				++seen_overflow;
				if (seen_overflow <= 16) {
					std::printf("NHL27MAGENTA witness-hash-skip point=%s "
					            "addr=0x%llx reason=seen_overflow "
					            "seen_overflow=%llu\n",
					            PanelContentPointName(point),
					            static_cast<unsigned long long>(
					                info.data.address),
					            static_cast<unsigned long long>(
					                seen_overflow));
					std::fflush(stdout);
				}
			}
		}
		const uint64_t total_size = layer_size * layers;
		auto&          download =
		    m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download);
		auto [mapped, offset] = download.Map(total_size, 4);
		if (mapped == nullptr) {
			++hash_state.read_fail;
			std::printf("NHL27MAGENTA witness-hash-skip point=%s "
			            "addr=0x%llx reason=map_fail read_fail=%llu\n",
			            PanelContentPointName(point),
			            static_cast<unsigned long long>(info.data.address),
			            static_cast<unsigned long long>(hash_state.read_fail));
			std::fflush(stdout);
			return;
		}
		download.Commit();
		std::array<vk::BufferImageCopy, 4> copies {};
		for (uint32_t layer = 0; layer < layers; layer++) {
			auto extent   = info.extent;
			extent.depth  = 1;
			copies[layer] = vk::BufferImageCopy {
			    offset + layer * layer_size, info.extent.width,
			    info.extent.height,
			    {vk::ImageAspectFlagBits::eColor, 0, layer, 1}, {}, extent};
		}
		image.Download(std::span<const vk::BufferImageCopy>(copies.data(),
		                                                    layers),
		               download.Handle(), offset, total_size);
		vk::BufferMemoryBarrier barrier {};
		barrier.srcAccessMask =
		    vk::AccessFlagBits::eMemoryWrite |
		    vk::AccessFlagBits::eTransferWrite |
		    vk::AccessFlagBits::eShaderWrite;
		barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.buffer = download.Handle();
		barrier.offset = offset;
		barrier.size   = total_size;
		m_scheduler.EndRendering();
		m_scheduler.Current().Handle().pipelineBarrier(
		    vk::PipelineStageFlagBits::eAllCommands,
		    vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1, &barrier,
		    0, nullptr);
		const uint64_t address  = info.data.address;
		const uint64_t tick     = m_scheduler.CurrentTick();
		const uint64_t hash_seq = hash_state.hash_logged;
		std::printf("NHL27MAGENTA witness-hash-enqueue seq=%llu point=%s "
		            "addr=0x%llx layers=%u tick=%llu\n",
		            static_cast<unsigned long long>(hash_seq),
		            PanelContentPointName(point),
		            static_cast<unsigned long long>(address), layers,
		            static_cast<unsigned long long>(tick));
		std::fflush(stdout);
		m_scheduler.DeferHostOperation(
		    [&download, mapped, offset, total_size, layer_size, layers,
		     address, tick, point, hash_seq] {
			    download.Invalidate(offset, total_size);
			    const auto* host = static_cast<const uint8_t*>(mapped);
			    uint64_t exact = 0, near_magenta = 0, nonzero = 0;
			    int32_t bbox_x0 = -1, bbox_y0 = -1, bbox_x1 = -1,
			            bbox_y1 = -1;
			    Common::Experiments::MagentaTexelCensusBox(
			        host, total_size, 832, exact, near_magenta, nonzero,
			        bbox_x0, bbox_y0, bbox_x1, bbox_y1);
			    char layer_exact[128] = {};
			    size_t len            = 0;
			    for (uint32_t layer = 0; layer < layers; layer++) {
				    uint64_t le = 0, ln = 0, lz = 0;
				    Common::Experiments::MagentaTexelCensus(
				        host + layer * layer_size, layer_size, le, ln, lz);
				    const int n = std::snprintf(
				        layer_exact + len, sizeof(layer_exact) - len,
				        "%s%llu", layer == 0 ? "" : ",",
				        static_cast<unsigned long long>(le));
				    if (n <= 0) {
					    break;
				    }
				    len += static_cast<size_t>(n);
				    if (len >= sizeof(layer_exact)) {
					    break;
				    }
			    }
			    std::printf(
			        "NHL27MAGENTA witness-hash seq=%llu point=%s "
			        "addr=0x%llx layers=%u tick=%llu magenta_exact=%llu "
			        "magenta_near=%llu nonzero=%llu bbox=%d,%d,%d,%d "
			        "layer_exact=%s hash=0x%016llx\n",
			        static_cast<unsigned long long>(hash_seq),
			        PanelContentPointName(point),
			        static_cast<unsigned long long>(address), layers,
			        static_cast<unsigned long long>(tick),
			        static_cast<unsigned long long>(exact),
			        static_cast<unsigned long long>(near_magenta),
			        static_cast<unsigned long long>(nonzero), bbox_x0,
			        bbox_y0, bbox_x1, bbox_y1, layer_exact,
			        static_cast<unsigned long long>(
			            Common::Experiments::MagentaBytesHash(host,
			                                                 total_size)));
			    FrameWitnessReadbackLine("strip", point, address, tick,
			                             host, layer_size, 832);
			    std::fflush(stdout);
		    });
		return;
	}
	// Panel cell-grid readback (#332 outfix338): 1440x1232 panel
	// at bind_tex (after compose, before composite sample),
	// pre_clear, or bind_rt, only when KYTY_MAGENTA_PANELCENSUS=1
	// exactly (malformed env never enables it here either).
	// Same host-download machinery as the strip witness above:
	// linear mip0 layer0 copy into the Download utility buffer,
	// deferred 12x11 cell hashes + changed-cell list vs the last
	// check of the same address. Cap 96 checks/session, >=500 ms
	// apart (first per address exempt); refusals are bounded
	// skip lines. Perturbation as panel hash: download ends
	// rendering and transits to TransferSrcOptimal; boards clean
	// only in this session is itself a branch. This is episode/
	// point-boundary readback, never per-draw: it names which
	// panel region changed between points, not which draw
	// covered a cell.
	if ((point == PanelContentBindTex || point == PanelContentPreClear ||
	     point == PanelContentBindRt) &&
	    info.extent.width == 1440 && info.extent.height == 1232) {
		namespace Exp = Common::Experiments;
		static const bool panelcensus_on = [] {
			const char* v = std::getenv("KYTY_MAGENTA_PANELCENSUS");
			return v != nullptr && v[0] == '1' && v[1] == '\0';
		}();
		if (panelcensus_on || FrameWitnessCacheOn()) {
			static Exp::PanelCellLogState cell_log;
			static Exp::SeenAddrSet<Exp::PanelCellWatch::kAddrCap>
			    seen_set; // claudefix332 known/has_free
			const bool first_for_addr =
			    seen_set.FirstForAddr(info.data.address);
			uint64_t cell_episode = 0;
			int64_t  cell_accept_ms = -1;
			Exp::PanelTraceEpisodeSnapshot(cell_episode,
			                               cell_accept_ms);
			const bool cell_armed = cell_episode != 0;
			const int64_t now_ms = static_cast<int64_t>(
			    std::chrono::duration_cast<std::chrono::milliseconds>(
			        std::chrono::steady_clock::now().time_since_epoch())
			        .count());
			const uint64_t layer_size =
			    static_cast<uint64_t>(info.extent.width) *
			    info.extent.height * 4u;
			const char* refuse = nullptr;
			if (info.samples != 1 || image.backing.samples != 1) {
				refuse = "msaa";
			} else if (info.bytes_per_block != 4) {
				refuse = "bytes_per_block";
			} else if (info.resources.layers == 0) {
				refuse = "layers";
			} else if (image.IsCpuDirty() || image.IsBufferModified()) {
				refuse = "cpu_or_buffer_dirty";
			}
			static uint64_t cell_read_fail = 0;
			if (refuse != nullptr) {
				if (++cell_read_fail <= 16) {
					std::printf(
					    "NHL27PANELCENSUS cell-skip point=%s "
					    "addr=0x%llx reason=%s samples=%u bpb=%u "
					    "layers=%u read_fail=%llu\n",
					    PanelContentPointName(point),
					    static_cast<unsigned long long>(
					        info.data.address),
					    refuse, info.samples, info.bytes_per_block,
					    info.resources.layers,
					    static_cast<unsigned long long>(cell_read_fail));
					std::fflush(stdout);
				}
				return;
			}
			if (!cell_log.Offer(now_ms, first_for_addr, cell_armed)) {
				return;
			}
			if (first_for_addr) {
				(void)seen_set.Record(info.data.address);
			}
			auto& download =
			    m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download);
			auto [mapped, offset] = download.Map(layer_size, 4);
			if (mapped == nullptr) {
				if (++cell_read_fail <= 16) {
					std::printf(
					    "NHL27PANELCENSUS cell-skip point=%s "
					    "addr=0x%llx reason=map_fail read_fail=%llu\n",
					    PanelContentPointName(point),
					    static_cast<unsigned long long>(
					        info.data.address),
					    static_cast<unsigned long long>(cell_read_fail));
					std::fflush(stdout);
				}
				return;
			}
			download.Commit();
			auto extent  = info.extent;
			extent.depth = 1;
			const vk::BufferImageCopy copy {
			    offset, info.extent.width, info.extent.height,
			    {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {}, extent};
			image.Download(std::span<const vk::BufferImageCopy>(&copy, 1),
			               download.Handle(), offset, layer_size);
			vk::BufferMemoryBarrier barrier {};
			barrier.srcAccessMask =
			    vk::AccessFlagBits::eMemoryWrite |
			    vk::AccessFlagBits::eTransferWrite |
			    vk::AccessFlagBits::eShaderWrite;
			barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
			barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barrier.buffer              = download.Handle();
			barrier.offset              = offset;
			barrier.size                = layer_size;
			m_scheduler.EndRendering();
			m_scheduler.Current().Handle().pipelineBarrier(
			    vk::PipelineStageFlagBits::eAllCommands,
			    vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
			    &barrier, 0, nullptr);
			const uint64_t address  = info.data.address;
			const uint64_t tick     = m_scheduler.CurrentTick();
			const uint32_t cell_seq = cell_log.logged;
			std::printf("NHL27PANELCENSUS cell-enqueue seq=%u point=%s "
			            "addr=0x%llx tick=%llu\n",
			            cell_seq, PanelContentPointName(point),
			            static_cast<unsigned long long>(address),
			            static_cast<unsigned long long>(tick));
			std::fflush(stdout);
			m_scheduler.DeferHostOperation(
			    [&download, mapped, offset, layer_size, address, tick,
			     point, cell_seq] {
				    download.Invalidate(offset, layer_size);
				    const auto* host =
				        static_cast<const uint8_t*>(mapped);
				    uint64_t hashes[Exp::PanelCellWatch::kCells]  = {};
				    uint64_t nonzero[Exp::PanelCellWatch::kCells] = {};
				    const bool ok = Exp::PanelCellHashes(
				        host, layer_size, hashes, nonzero);
				    static Exp::PanelCellWatch watch;
				    static std::mutex          watch_mutex;
				    uint32_t changed[Exp::PanelCellWatch::kCells] = {};
				    uint32_t changed_count = 0;
				    int      watch_result  = 2;
				    uint64_t watch_overflow = 0;
				    if (ok) {
					    std::lock_guard lock {watch_mutex};
					    watch_result = watch.Offer(address, hashes,
					                               changed,
					                               changed_count);
					    watch_overflow = watch.overflow;
				    }
				    uint64_t nonzero_cells = 0;
				    uint64_t nonzero_texels = 0;
				    for (uint32_t c = 0;
				         c < Exp::PanelCellWatch::kCells; c++) {
					    nonzero_cells += nonzero[c] != 0 ? 1u : 0u;
					    nonzero_texels += nonzero[c];
				    }
				    char   cells[1024] = {};
				    size_t len         = 0;
				    const uint32_t shown =
				        changed_count < 48 ? changed_count : 48;
				    for (uint32_t i = 0; i < shown; i++) {
					    const int n = std::snprintf(
					        cells + len, sizeof(cells) - len, "%s%u,%u",
					        i == 0 ? "" : " ",
					        changed[i] % Exp::PanelCellWatch::kCols,
					        changed[i] / Exp::PanelCellWatch::kCols);
					    if (n <= 0) {
						    break;
					    }
					    len += static_cast<size_t>(n);
					    if (len >= sizeof(cells)) {
						    break;
					    }
				    }
				    std::printf(
				        "NHL27PANELCENSUS cell seq=%u point=%s "
				        "addr=0x%llx tick=%llu ok=%u first=%u "
				        "changed=%u changed_more=%u nonzero_cells=%llu "
				        "nonzero_texels=%llu watch_overflow=%llu "
				        "hash=0x%016llx cells=[%s]\n",
				        cell_seq, PanelContentPointName(point),
				        static_cast<unsigned long long>(address),
				        static_cast<unsigned long long>(tick),
				        ok ? 1u : 0u, watch_result == 1 ? 1u : 0u,
				        changed_count, changed_count - shown,
				        static_cast<unsigned long long>(nonzero_cells),
				        static_cast<unsigned long long>(nonzero_texels),
				        static_cast<unsigned long long>(watch_overflow),
				        static_cast<unsigned long long>(
				            Exp::MagentaBytesHash(host, layer_size)),
				        cells);
				    FrameWitnessReadbackLine("panel", point, address,
				                             tick, host, layer_size,
				                             1440);
				    std::fflush(stdout);
			    });
			return;
		}
	}
	if (!PanelTraceEnabled()) {
		return;
	}
	// #305 companion: guest-BC3 1024x1024 at bind_tex whose address
	// the draw TU registered from a board-composite draw. Shape
	// check first (two compares + guest format), registry scan
	// only for shape matches, so non-companion binds stay cheap.
	// #319: s5 atlas also at bind_draw when the exact published
	// draw image_id matches (episode-forced serve); identity is
	// the id, registration/shape guards decide dumpability.
	const bool atlas_idmatch = G62IdMatch(
	    point, Common::Experiments::PanelTraceAtlasDrawImageId(), id.index,
	    id.generation);
	const bool companion_shape =
	    (point == PanelContentBindTex || atlas_idmatch) &&
	    CompanionShape(info.guest_format == Prospero::BufferFormat::kBc3UNorm ||
	                       info.guest_format == Prospero::BufferFormat::kBc3Srgb,
	                   info.extent.width, info.extent.height);
	const bool companion =
	    companion_shape &&
	    (atlas_idmatch ||
	     Common::Experiments::PanelTraceIsCompanion(info.data.address));
	// #319: s6 board_tex at bind_draw only (episode-forced serve,
	// exact published image_id + guest fmt 56 1024x512 shape).
	const bool boardtex_idmatch = G62IdMatch(
	    point, Common::Experiments::PanelTraceBoardTexDrawImageId(), id.index,
	    id.generation);
	const bool boardtex_shape =
	    boardtex_idmatch &&
	    BoardTexShape(info.guest_format ==
	                      Prospero::BufferFormat::k8_8_8_8UNorm,
	                  info.extent.width, info.extent.height);
	const bool boardtex = boardtex_shape;
	// #308 g177: guest BC5-UNorm (fmt 177) 1024x1024 at bind_tex
	// whose address the draw TU registered from the census
	// board_composite draw. Same shape-first cost as companion.
	const bool g177_shape =
	    point == PanelContentBindTex &&
	    G177Shape(info.guest_format == Prospero::BufferFormat::kBc5UNorm,
	              info.extent.width, info.extent.height);
	const bool g177 =
	    g177_shape && Common::Experiments::PanelTraceIsG177(info.data.address);
	// #310 g71/g62: guest fmt 71 128x128 / fmt 62 64x4 whose
	// address the draw TU registered from the census
	// board_composite draw. Same shape-first cost as companion.
	// #311: bind_tex or bind_storage (G71G62PointAccepted); a
	// storage-bind copy witnesses pre-write content for that
	// draw, the next bind sees the prior write. Companion/g177
	// shapes above stay bind_tex-only.
	const bool g71_shape =
	    G71G62PointAccepted(point) &&
	    G71Shape(info.guest_format == Prospero::BufferFormat::k16_16_16_16Float,
	             info.extent.width, info.extent.height);
	const bool g71 =
	    g71_shape && Common::Experiments::PanelTraceIsG71(info.data.address);
	const bool g62_shape =
	    G62PointAccepted(point) &&
	    G62Shape(info.guest_format == Prospero::BufferFormat::k32_32UInt,
	             info.extent.width, info.extent.height);
	const bool g62_legacy =
	    g62_shape && Common::Experiments::PanelTraceIsG62(info.data.address);
	// #313: exact published draw image_id at bind_draw is
	// identity even when the stored row differs from the
	// draw descriptor (the #312 found=0 hypotheses); the
	// geometry guards below decide whether it may dump.
	const bool g62_idmatch = G62IdMatch(
	    point, Common::Experiments::PanelTraceG62DrawImageId(), id.index,
	    id.generation);
	const bool g62 = g62_legacy || g62_idmatch;
	// #311 bindtype audit (cap 16/surface): a g71/g62 shape that
	// reaches FindTexture names its bind type and registration,
	// so a still-zero surface next run is definite either way --
	// audit lines present = reached FindTexture (then the
	// skip/enqueue chain names the break); no audit lines with
	// census presence = never reached FindTexture at all.
	if (g71_shape || g62_shape || g62_idmatch) {
		static PanelAuditCap g71_bindtype_audit;
		static PanelAuditCap g62_bindtype_audit;
		if ((g71_shape ? g71_bindtype_audit : g62_bindtype_audit).Offer()) {
			std::printf("NHL27PANELTRACE: src=cache outfix338-bindtype "
			            "surface=%s addr=0x%llx bindtype=%s point=%s "
			            "registered=%u extent=%ux%u guestfmt=%u pixfmt=%u "
			            "fmtcode=%d state=%u size=%llu idmatch=%u\n",
			            g71_shape ? "g71" : "g62",
			            static_cast<unsigned long long>(info.data.address),
			            point == PanelContentBindStorage ? "storage"
			            : point == PanelContentBindDraw  ? "draw"
			                                             : "texture",
			            PanelContentPointName(point),
			            (g71 || g62) ? 1u : 0u, info.extent.width,
			            info.extent.height,
			            static_cast<uint32_t>(info.guest_format),
			            static_cast<uint32_t>(info.pixel_format),
			            PanelTraceFormatCode(info.pixel_format),
			            PanelTraceStateBits(image),
			            static_cast<unsigned long long>(info.data.size),
			            g62_idmatch ? 1u : 0u);
			std::fflush(stdout);
		}
	}
	if (!companion && !g177 && !g71 && !g62 && !boardtex && !PanelTraceIsFamily(info)) {
		// Bounded skip audit: a shape match that is never registered
		// (registry full, or board-composite co-binding changed) must
		// not fail silently. Cap 16 lines/session; caller holds
		// m_lock, so the statics need no extra synchronization.
		if (companion_shape) {
			static uint64_t skip_lines = 0;
			if (skip_lines < 16) {
				++skip_lines;
				std::printf("NHL27PANELTRACE: src=cache companion305-skip "
				            "addr=0x%llx extent=%ux%u guestfmt=%u "
				            "registered=%llu reason=unregistered\n",
				            static_cast<unsigned long long>(info.data.address),
				            info.extent.width, info.extent.height,
				            static_cast<uint32_t>(info.guest_format),
				            static_cast<unsigned long long>(
				                Common::Experiments::PanelTraceCompanionCount()));
				std::fflush(stdout);
			}
		}
		if (g71_shape || g62_shape || g62_idmatch) {
			// #311: per-surface cap (shared cap starved g62 in #310).
			static PanelAuditCap g71_skip_audit;
			static PanelAuditCap g62_skip_audit;
			if ((g71_shape ? g71_skip_audit : g62_skip_audit).Offer()) {
				std::printf("NHL27PANELTRACE: src=cache outfix338-skip "
				            "surface=%s addr=0x%llx extent=%ux%u guestfmt=%u "
				            "pixfmt=%u fmtcode=%d state=%u registered=%llu "
				            "reason=unregistered\n",
				            g71_shape ? "g71" : "g62",
				            static_cast<unsigned long long>(info.data.address),
				            info.extent.width, info.extent.height,
				            static_cast<uint32_t>(info.guest_format),
				            static_cast<uint32_t>(info.pixel_format),
				            PanelTraceFormatCode(info.pixel_format),
				            PanelTraceStateBits(image),
				            static_cast<unsigned long long>(
				                g71_shape
				                    ? Common::Experiments::PanelTraceG71Count()
				                    : Common::Experiments::PanelTraceG62Count()));
				std::fflush(stdout);
			}
		}
		if (g177_shape) {
			static uint64_t g177_skip_lines = 0;
			if (g177_skip_lines < 16) {
				++g177_skip_lines;
				std::printf("NHL27PANELTRACE: src=cache g177dump308-skip "
				            "addr=0x%llx extent=%ux%u guestfmt=%u pixfmt=%u "
				            "fmtcode=%d state=%u registered=%llu "
				            "reason=unregistered\n",
				            static_cast<unsigned long long>(info.data.address),
				            info.extent.width, info.extent.height,
				            static_cast<uint32_t>(info.guest_format),
				            static_cast<uint32_t>(info.pixel_format),
				            PanelTraceFormatCode(info.pixel_format),
				            PanelTraceStateBits(image),
				            static_cast<unsigned long long>(
				                Common::Experiments::PanelTraceG177Count()));
				std::fflush(stdout);
			}
		}
		return;
	}
	const uint64_t tick = m_scheduler.CurrentTick();
	const int64_t  now_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count();
	uint64_t key = PanelTraceHash(0xcbf29ce484222325ull, info.data.address);
	key          = PanelTraceHash(key, static_cast<uint64_t>(point + 1));
	key          = PanelTraceHash(key, info.extent.width);
	key          = PanelTraceHash(key, info.extent.height);
	const bool board = PanelTraceBoardClass(PanelTraceFormatCode(info.pixel_format),
	                                        info.extent.width, info.extent.height);
	// Panel texel dump eligibility (#302 conditions, computed before
	// the throttle from #303: an episode bind must bypass hash
	// cadence, so eligibility and the trigger poll come first).
	const bool dump_eligible =
	    point == PanelContentBindTex && info.bytes_per_block == 4 &&
	    info.samples == 1 && image.backing.samples == 1 &&
	    info.resources.levels >= 1 && info.resources.layers >= 1 &&
	    info.extent.width != 0 && info.extent.height != 0 &&
	    (info.pixel_format == vk::Format::eR8G8B8A8Unorm ||
	     info.pixel_format == vk::Format::eR8G8B8A8Srgb);
	const uint32_t guest_fmt   = static_cast<uint32_t>(info.guest_format);
	const int      format_code = PanelTraceFormatCode(info.pixel_format);
	const int companion_kind =
	    companion ? CompanionDumpKind(true, format_code, info.extent.width,
	                                  info.extent.height)
	              : 0;
	const int g177_kind =
	    g177 ? G177DumpKind(true, format_code, info.extent.width, info.extent.height)
	         : 0;
	const bool g177_eligible =
	    g177 && G177Eligible(g177_kind, info.samples, image.backing.samples,
	                         info.resources.levels, info.resources.layers);
	const bool companion_eligible =
	    companion && companion_kind != 0 && info.samples == 1 &&
	    image.backing.samples == 1 && info.resources.levels >= 1 &&
	    info.resources.layers >= 1;
	const int boardtex_kind =
	    boardtex ? BoardTexDumpKind(true, format_code, info.extent.width,
	                                info.extent.height)
	             : 0;
	const bool boardtex_eligible =
	    boardtex && G177Eligible(boardtex_kind, info.samples,
	                             image.backing.samples, info.resources.levels,
	                             info.resources.layers);
	const int g71_kind =
	    g71 ? G71DumpKind(true, format_code, info.extent.width, info.extent.height)
	        : 0;
	// #313: g62 geometry from the pure core -- canonical
	// legacy rows byte-identical to #312; a guarded
	// non-canonical id-match forces 64x4/2048 (kind 5);
	// an unguarded id-match is kind 0 and skips below with
	// reason=g62_idmatch_shape, never a wrong-sized copy.
	const G62DumpGeometry g62_geometry =
	    g62 ? G62Geometry(g62_legacy, g62_idmatch,
	                      info.guest_format ==
	                          Prospero::BufferFormat::k32_32UInt,
	                      format_code, info.extent.width, info.extent.height,
	                      info.data.size)
	        : G62DumpGeometry {};
	const int g62_kind = g62_geometry.kind;
	const bool g71_eligible =
	    g71 && G177Eligible(g71_kind, info.samples, image.backing.samples,
	                        info.resources.levels, info.resources.layers);
	const bool g62_eligible =
	    g62 && G177Eligible(g62_kind, info.samples, image.backing.samples,
	                        info.resources.levels, info.resources.layers);
	// #311: mip0-capped effective size for g71/g62 (see pure
	// core). backing_size is logged beside it on every
	// skip/enqueue/result line so the gate outcome is visible.
	// #313: g62 effective size is the geometry size (2048
	// canonical or forced), never stored-extent-derived.
	const bool     g71g62       = g71 || g62;
	const uint64_t backing_size = info.data.size;
	const uint64_t effective_size =
	    g71 ? G71G62EffectiveSize(g71_kind, info.extent.width,
	                              info.extent.height, backing_size)
	    : g62 ? (g62_kind == 5 ? g62_geometry.size : backing_size)
	          : backing_size;
	if (g62_idmatch && !g62_legacy && g62_kind == 0) {
		// #313: id-match found but a force-dump guard blocks
		// (format_code not 8-or-9 (#314), stored extent <64x4, or
		// data.size <2048): bounded skip naming the stored
		// row, no dump. A canonical legacy row with a wrong
		// host format keeps reason=format below.
		static PanelAuditCap g62_idmatch_audit;
		if (g62_idmatch_audit.Offer()) {
			std::printf("NHL27PANELTRACE: src=cache outfix338-skip "
			            "surface=g62 addr=0x%llx extent=%ux%u guestfmt=%u "
			            "pixfmt=%u fmtcode=%d state=%u size=%llu "
			            "samples=%u reason=g62_idmatch_shape\n",
			            static_cast<unsigned long long>(info.data.address),
			            info.extent.width, info.extent.height, guest_fmt,
			            static_cast<uint32_t>(info.pixel_format), format_code,
			            PanelTraceStateBits(image),
			            static_cast<unsigned long long>(info.data.size),
			            info.samples);
			std::fflush(stdout);
		}
		return;
	}
	if ((g71 && !g71_eligible) || (g62 && !g62_eligible)) {
		// #311: per-surface cap, as the unregistered audit above.
		static PanelAuditCap g71_format_audit;
		static PanelAuditCap g62_format_audit;
		if ((g71 ? g71_format_audit : g62_format_audit).Offer()) {
			std::printf("NHL27PANELTRACE: src=cache outfix338-skip "
			            "surface=%s addr=0x%llx extent=%ux%u guestfmt=%u "
			            "pixfmt=%u fmtcode=%d state=%u samples=%u "
			            "reason=format\n",
			            g71 ? "g71" : "g62",
			            static_cast<unsigned long long>(info.data.address),
			            info.extent.width, info.extent.height, guest_fmt,
			            static_cast<uint32_t>(info.pixel_format), format_code,
			            PanelTraceStateBits(image), info.samples);
			std::fflush(stdout);
		}
		return;
	}
	if (g177 && !g177_eligible) {
		static uint64_t g177_format_skip_lines = 0;
		if (g177_format_skip_lines < 16) {
			++g177_format_skip_lines;
			std::printf("NHL27PANELTRACE: src=cache g177dump308-skip "
				            "addr=0x%llx extent=%ux%u guestfmt=%u pixfmt=%u "
				            "fmtcode=%d state=%u samples=%u reason=format\n",
				            static_cast<unsigned long long>(info.data.address),
				            info.extent.width, info.extent.height, guest_fmt,
				            static_cast<uint32_t>(info.pixel_format), format_code,
				            PanelTraceStateBits(image), info.samples);
			std::fflush(stdout);
		}
		return;
	}
	if (boardtex && !boardtex_eligible) {
		static PanelAuditCap boardtex_format_audit;
		if (boardtex_format_audit.Offer()) {
			std::printf("NHL27PANELTRACE: src=cache outfix338-skip "
			            "surface=boardtex addr=0x%llx extent=%ux%u guestfmt=%u "
			            "pixfmt=%u fmtcode=%d state=%u samples=%u "
			            "reason=format\n",
			            static_cast<unsigned long long>(info.data.address),
			            info.extent.width, info.extent.height, guest_fmt,
			            static_cast<uint32_t>(info.pixel_format), format_code,
			            PanelTraceStateBits(image), info.samples);
			std::fflush(stdout);
		}
		return;
	}
	if (companion && !companion_eligible) {
		static uint64_t format_skip_lines = 0;
		if (format_skip_lines < 16) {
			++format_skip_lines;
			std::printf("NHL27PANELTRACE: src=cache companion305-skip "
			            "addr=0x%llx extent=%ux%u guestfmt=%u pixfmt=%u "
			            "samples=%u reason=format\n",
			            static_cast<unsigned long long>(info.data.address),
			            info.extent.width, info.extent.height,
			            static_cast<uint32_t>(info.guest_format),
			            static_cast<uint32_t>(info.pixel_format), info.samples);
			std::fflush(stdout);
		}
		return;
	}
	// #306: companion is upload-only (never GPU-modified), so
	// SafeToDownload() (gpu_modified && !buffer && !cpu_dirty)
	// blocked every companion bind in #305 (state=80). Host copy
	// is current when not cpu/buffer dirty; gpu_modified is not
	// required for a registered companion.
	// #308: g177 state bits unmeasured in #307 (census lines
	// only); relaxed gate like companion306 above, state bits
	// logged on skip/enqueue lines so the verdict sees them.
	// #310: g71/g62 state bits unmeasured in #307 (census lines
	// only); relaxed gate like companion306/g177, state bits log
	// on every skip/enqueue line so the verdict sees them.
	const bool download_safe =
	    (companion || g177 || g71 || g62 || boardtex)
	        ? PanelSurfaceDownloadSafe(image.IsCpuDirty(),
	                                   image.IsBufferModified())
	        : image.SafeToDownload();
	bool episode_forced = false;
	uint64_t hash_episode_id    = 0;
	int64_t  hash_ms_since_episode = -1;
	if ((board && dump_eligible) || companion_eligible || g177_eligible ||
	    g71_eligible || g62_eligible || boardtex_eligible) {
		// Episode trigger poll (#303), rate-limited to 100 ms: board
		// bind_tex occurrences run to six figures per session, so the
		// file is opened at most 10x/s and only on board binds. The
		// read itself is outside the mutex; token state is monotonic,
		// so a racing observation can only coalesce, never re-fire.
		bool poll = false;
		{
			std::lock_guard lock {g_panelcontent_mutex};
			poll = g_episodedump_state.PollDue(now_ms);
			if (poll) {
				g_episodedump_state.MarkPolled(now_ms);
			}
		}
		if (poll) {
			static const std::string trigger_path = [] {
				const char* env = std::getenv("KYTY_EPISODE_TRIGGER");
				return std::string(env != nullptr && env[0] != '\0'
				                       ? env
				                       : "episodedump303.trigger");
			}();
			bool     present = false;
			uint64_t token   = 0;
			if (std::FILE* f = std::fopen(trigger_path.c_str(), "rb")) {
				char   buf[128] = {};
				const size_t n  = std::fread(buf, 1, sizeof(buf) - 1, f);
				buf[n]          = '\0';
				std::fclose(f);
				present = ParseEpisodeToken(buf, token);
			}
			EpisodeDumpState::Action action;
			uint64_t                episode = 0;
			{
				std::lock_guard lock {g_panelcontent_mutex};
				action  = g_episodedump_state.Observe(now_ms, present, token);
				episode = g_episodedump_state.current_episode;
				// #308: g177 burst state observes the same poll, so
				// both surfaces accept the same episodes.
				g_g177_episode_state.Observe(now_ms, present, token);
			// #310: g71/g62 burst states observe the same poll.
			g_g71_episode_state.Observe(now_ms, present, token);
			g_g62_episode_state.Observe(now_ms, present, token);
			g_boardtex_episode_state.Observe(now_ms, present, token); // #319
			}
			if (action == EpisodeDumpState::kAccepted) {
				// #307: publish the episode window for the draw TU census.
				Common::Experiments::PanelTracePublishEpisode(episode, now_ms);
			}
			if (action != EpisodeDumpState::kNone) {
				std::printf("NHL27PANELTRACE: src=cache episodedump-trigger "
				            "tick=%llu action=%s token=%llu episode=%llu "
				            "addr=0x%llx extent=%ux%u\n",
				            static_cast<unsigned long long>(tick),
				            action == EpisodeDumpState::kAccepted    ? "accepted"
				            : action == EpisodeDumpState::kStale     ? "stale"
				            : action == EpisodeDumpState::kDebounced ? "debounced"
				                                                     : "cap",
				            static_cast<unsigned long long>(token),
				            static_cast<unsigned long long>(episode),
				            static_cast<unsigned long long>(info.data.address),
				            info.extent.width, info.extent.height);
				std::fflush(stdout);
			}
		}
		std::lock_guard lock {g_panelcontent_mutex};
		episode_forced = (companion_eligible &&
		                  g_episodedump_state.BurstDue(now_ms)) ||
		                 (g177_eligible && g_g177_episode_state.BurstDue(now_ms)) ||
		                 (g71_eligible && g_g71_episode_state.BurstDue(now_ms)) ||
		                 (g62_eligible && g_g62_episode_state.BurstDue(now_ms)) ||
		                 // #315: a g62 bind_draw serve with an episode
		                 // burst pending is forced at any offset inside
		                 // the window (draw TU issued it episode-forced;
		                 // throttle milestone/wall bypass below, hash
		                 // dedup bypass via dump_due/pool=burst).
		                 (g62_eligible && point == PanelContentBindDraw &&
		                  g_g62_episode_state.BurstPending(now_ms)) ||
		                 // #319: atlas/boardtex bind_draw serves are
		                 // episode-forced by the draw TU at burst
		                 // offsets; consume pending burst immediately
		                 // inside the window, like g62.
		                 (companion_eligible &&
		                  point == PanelContentBindDraw &&
		                  g_episodedump_state.BurstPending(now_ms)) ||
		                 (boardtex_eligible &&
		                  g_boardtex_episode_state.BurstPending(now_ms));
		const EpisodeDumpState& episode_state =
		    boardtex ? g_boardtex_episode_state
		    : g71    ? g_g71_episode_state
		    : g62    ? g_g62_episode_state
		    : g177   ? g_g177_episode_state
		             : g_episodedump_state;
		if (episode_state.episodes_accepted > 0) {
			hash_episode_id       = episode_state.current_episode;
			hash_ms_since_episode = now_ms - episode_state.last_accept_ms;
		}
	}
	if (episode_forced &&
	    (image.depth_id || effective_size == 0 ||
	     effective_size > 8u * 1024u * 1024u || !download_safe ||
	     !CanDownload(image))) {
		// #311: g71/g62 episode-gate audit caps are per-surface;
		// companion/g177 keep their shared cap.
		static PanelAuditCap g71_episode_gate_audit;
		static PanelAuditCap g62_episode_gate_audit;
		static PanelAuditCap episode_gate_audit;
		PanelAuditCap&       audit = g71  ? g71_episode_gate_audit
		                             : g62  ? g62_episode_gate_audit
		                                    : episode_gate_audit;
		if (audit.Offer()) {
			std::printf("NHL27PANELTRACE: src=cache %s-skip "
			            "addr=0x%llx extent=%ux%u guestfmt=%u fmtcode=%d "
			            "state=%u size=%llu backing=%llu download_safe=%u "
			            "reason=episode_gate\n",
			            boardtex || g71 || g62 ? "outfix338"
			            : g177 ? "g177dump308" : "companion305",
			            static_cast<unsigned long long>(info.data.address),
			            info.extent.width, info.extent.height, guest_fmt,
			            format_code, PanelTraceStateBits(image),
			            static_cast<unsigned long long>(effective_size),
			            static_cast<unsigned long long>(backing_size),
			            download_safe ? 1u : 0u);
			std::fflush(stdout);
		}
		return;
	}
	uint64_t occ = 0;
	uint64_t seq = 0;
	{
		std::lock_guard lock {g_panelcontent_mutex};
		PanelContentThrottle& throttle = boardtex  ? g_boardtex_throttle
		                                 : g71       ? g_g71_throttle
		                                 : g62       ? g_g62_throttle
		                                 : g177      ? g_g177_throttle
		                                 : companion ? g_companion_throttle
		                                             : g_panelcontent_throttle;
		const bool      offered = throttle.Offer(key, point, now_ms, occ);
		if (!offered && !episode_forced) {
			return;
		}
		// Episode binds bypass milestone/cap/wall refusal; seq still
		// advances so enqueue/result lines stay pairable.
		seq = offered ? throttle.seq : ++throttle.seq;
	}
	const auto skip  = [&](const char* reason) {
		std::printf("NHL27PANELTRACE: src=cache contenthash-skip seq=%llu tick=%llu "
		            "point=%s occ=%llu addr=0x%llx extent=%ux%u board=%u "
		            "companion=%u g177=%u g71=%u g62=%u guestfmt=%u fmtcode=%d reason=%s "
		            "state=%u metakind=%u tiled=%u size=%llu backing=%llu\n",
		            static_cast<unsigned long long>(seq),
		            static_cast<unsigned long long>(tick), PanelContentPointName(point),
		            static_cast<unsigned long long>(occ),
		            static_cast<unsigned long long>(info.data.address), info.extent.width,
		            info.extent.height, board ? 1u : 0u, companion ? 1u : 0u,
		            g177 ? 1u : 0u, g71 ? 1u : 0u, g62 ? 1u : 0u, guest_fmt,
		            format_code, reason,
		            PanelTraceStateBits(image), static_cast<uint32_t>(info.metadata.kind),
		            info.IsTiled() ? 1u : 0u,
		            static_cast<unsigned long long>(effective_size),
		            static_cast<unsigned long long>(backing_size));
		std::fflush(stdout);
	};
	if (image.depth_id) {
		skip("depth");
		return;
	}
	if (effective_size == 0 || effective_size > 8u * 1024u * 1024u) {
		skip("size");
		return;
	}
	if (!download_safe) {
		skip("not_safe");
		return;
	}
	if (!CanDownload(image)) {
		skip("cannot_download");
		return;
	}
	uint64_t dump_index   = 0;
	uint64_t dump_episode = 0;
	uint64_t dump_burst   = 0;
	uint64_t dump_token   = 0;
	bool     dump_due     = false;
	if (episode_forced) {
		std::lock_guard lock {g_panelcontent_mutex};
		// #315: g62 bind_draw consumes its pending burst
		// immediately; every other surface/point keeps the
		// offset-gated consume exactly as #314.
		if (boardtex) {
			dump_due = g_boardtex_episode_state.ConsumeBurstImmediate(
			    now_ms, dump_episode, dump_burst, dump_index, dump_token);
		} else if ((g62 || companion) && point == PanelContentBindDraw) {
			dump_due = (g62 ? g_g62_episode_state : g_episodedump_state)
			               .ConsumeBurstImmediate(now_ms, dump_episode,
			                                      dump_burst, dump_index,
			                                      dump_token);
		} else {
			dump_due = (g71  ? g_g71_episode_state
			            : g62  ? g_g62_episode_state
			            : g177 ? g_g177_episode_state
			                   : g_episodedump_state)
			               .ConsumeBurst(now_ms, dump_episode, dump_burst,
			                             dump_index, dump_token);
		}
	}
	// Guest snapshot at enqueue: the comparison baseline. For a
	// GPU-composed panel guest bytes are expected stale (no upload /
	// download in #299); equality would itself be a finding.
	// #311: g71/g62 snapshot only the effective (mip0) prefix --
	// never the 16 MiB backing. It is guest-layout bytes; the
	// host witness below is linear mip0, so equal_bytes is not
	// claimed for g71/g62 (deferred op), guest_hash still logs.
	auto       guest    = std::make_shared<std::vector<uint8_t>>(effective_size);
	const bool guest_ok = LibKernel::Memory::TryReadBacking(info.data.address, guest->data(),
	                                                        effective_size);
	auto&      download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download);
	// #311 dump-copy-only for g71/g62: no main DownloadImage of
	// the backing (BufferCopies(0, levels) footprint follows
	// mip_layout/linear_slice_stride/layers, which a mip0-sized
	// destination cannot provably contain for a 16 MiB backing;
	// see REPORT.md). The explicit linear mip0 copy below is
	// the only host download, and hash/stats run on it. Other
	// surfaces keep the main download exactly as before.
	void*    mapped = nullptr;
	uint64_t offset = 0;
	if (!g71g62) {
		auto [main_mapped, main_offset] =
		    download.Map(effective_size, std::max<uint64_t>(info.bytes_per_block, 4));
		mapped = main_mapped;
		offset = main_offset;
		if (mapped == nullptr) {
			skip("map_fail");
			return;
		}
		download.Commit();
	}
	// Hub dump decision keeps the #302 cadence control; board
	// dump_due was decided by the episode burst consume above.
	if (dump_eligible && !board && !companion && !g177 && !g71 && !g62 && !boardtex) {
		std::lock_guard lock {g_panelcontent_mutex};
		dump_due = g_paneldump_state.Offer(
		    board, now_ms,
		    Common::Experiments::PanelTraceRingDumpGeneration(), dump_index);
	}
	// #305: companion hash events that are not burst dumps record
	// the linear copy speculatively (#304 mechanism, new surface);
	// the deferred op admits or discards by content hash. Hub
	// dump_due is unaffected; board dumps retired.
	const bool hash_candidate =
	    (companion_eligible || g177_eligible || g71_eligible || g62_eligible ||
	     boardtex_eligible) &&
	    !dump_due;
	const bool dump_copy      = dump_due || hash_candidate;
	const uint64_t dump_size =
	    boardtex  ? BoardTexDumpSize(boardtex_kind, info.extent.width,
	                                 info.extent.height)
	    : companion ? CompanionDumpSize(companion_kind, info.extent.width,
	                                  info.extent.height)
	    : g177    ? G177DumpSize(g177_kind, info.extent.width, info.extent.height)
	    : g71     ? G71G62DumpSize(g71_kind, info.extent.width, info.extent.height)
	    : g62     ? g62_geometry.size
	              : static_cast<uint64_t>(info.extent.width) * info.extent.height * 4u;
	// #313: dump copy/stats geometry. For g62 this is the
	// geometry extent (64x4 canonical or forced, always
	// within the stored extent by the force guards); every
	// other surface keeps its stored extent. Stored extent
	// still logs on enqueue/skip lines above.
	const uint32_t dump_width  = g62 ? g62_geometry.width : info.extent.width;
	const uint32_t dump_height = g62 ? g62_geometry.height : info.extent.height;
	void*    dump_mapped = nullptr;
	uint64_t dump_offset = 0;
	std::string dump_dir;
	if (dump_copy) {
		auto [dmapped, doffset] = download.Map(dump_size, 4);
		dump_mapped = dmapped;
		dump_offset = doffset;
		if (dump_mapped == nullptr && g71g62) {
			// Dump-copy-only: no host bytes to hash without it.
			skip("map_fail");
			return;
		}
		if (dump_mapped == nullptr) {
			std::printf("NHL27PANELTRACE: src=cache paneldump-skip tick=%llu "
			            "board=%u index=%llu reason=map_fail\n",
			            static_cast<unsigned long long>(tick), board ? 1u : 0u,
			            static_cast<unsigned long long>(dump_index));
			std::fflush(stdout);
			dump_due = false;
		} else {
			download.Commit();
			const char* env_dir = std::getenv("KYTY_PANELDUMP_DIR");
			dump_dir = env_dir != nullptr && env_dir[0] != '\0' ? env_dir
			                                                      : "outfix338";
		}
	}
	std::printf("NHL27PANELTRACE: src=cache contenthash-enqueue seq=%llu tick=%llu "
	            "point=%s occ=%llu addr=0x%llx extent=%ux%u board=%u companion=%u "
	            "g177=%u g71=%u g62=%u guestfmt=%u fmtcode=%d episode=%llu "
	            "tiled=%u pitch=%u "
	            "size=%llu backing=%llu guest_ok=%u state=%u metakind=%u levels=%u layers=%u "
	            "idmatch=%u forced=%u\n",
	            static_cast<unsigned long long>(seq),
	            static_cast<unsigned long long>(tick), PanelContentPointName(point),
	            static_cast<unsigned long long>(occ),
	            static_cast<unsigned long long>(info.data.address), info.extent.width,
	            info.extent.height, board ? 1u : 0u, companion ? 1u : 0u,
	            g177 ? 1u : 0u, g71 ? 1u : 0u, g62 ? 1u : 0u, guest_fmt,
	            format_code, static_cast<unsigned long long>(hash_episode_id),
	            info.IsTiled() ? 1u : 0u, info.pitch,
	            static_cast<unsigned long long>(effective_size),
	            static_cast<unsigned long long>(backing_size), guest_ok ? 1u : 0u,
	            PanelTraceStateBits(image), static_cast<uint32_t>(info.metadata.kind),
	            info.resources.levels, info.resources.layers,
	            g62_idmatch ? 1u : 0u, g62_geometry.forced ? 1u : 0u);
	std::fflush(stdout);
	if (!g71g62) {
		DownloadImage(image, download, offset, effective_size, info.resources.levels);
	}
	if (dump_copy && dump_mapped != nullptr) {
		// Direct linear copy of mip0/layer0 host texels (rowLength=
		// width): the panel as sampled, no guest tiling involved.
		// #311: for g71/g62 this is the ONLY host download. Its
		// footprint is exact by construction: one BufferImageCopy,
		// bufferRowLength=width, bufferImageHeight=height,
		// subresource {eColor, mip 0, layer 0, 1 layer}, extent =
		// the shape extent (128x128 / 64x4), destination mapped
		// dump_size = width*height*8 = effective_size bytes.
		// Image::Download records the copies unchanged for mip 0
		// (its host-chain clamp only rewrites mipLevel >=
		// backing.mip_levels). No backing-size bytes are read.
		// #313: a forced id-match copies the 64x4 sub-rectangle
		// at offset 0,0 of the stored image (dump_width/height,
		// depth 1); the force guards prove 64x4 is within the
		// stored extent, so the copy never reads outside it.
		auto dump_extent   = info.extent;
		dump_extent.width  = dump_width;
		dump_extent.height = dump_height;
		if (g62_geometry.forced) {
			dump_extent.depth = 1;
		}
		const std::array dump_copies {vk::BufferImageCopy {
		    dump_offset, dump_width, dump_height,
		    {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {}, dump_extent}};
		image.Download(dump_copies, download.Handle(), dump_offset, dump_size);
	}
	// Host-read barrier, mirroring DownloadImageMemory.
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.Handle();
	barrier.offset              = offset;
	barrier.size                = effective_size;
	m_scheduler.EndRendering();
	std::array<vk::BufferMemoryBarrier, 2> barriers {barrier, barrier};
	uint32_t                               barrier_count = g71g62 ? 0 : 1;
	if (dump_copy && dump_mapped != nullptr) {
		barriers[barrier_count].offset = dump_offset;
		barriers[barrier_count].size   = dump_size;
		++barrier_count;
	}
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0,
	                                               nullptr, barrier_count, barriers.data(), 0,
	                                               nullptr);
	const uint64_t address = info.data.address;
	const uint64_t size    = effective_size;
	// #313: deferred stats/decode/PPM run on the dump
	// geometry (64x4 for a forced id-match), so the raw
	// sidecar, PPM header and region stats all describe
	// the copied bytes, never the stored extent.
	const uint32_t width   = dump_width;
	const uint32_t height  = dump_height;
	const uint32_t pitch   = info.pitch;
	const bool     tiled   = info.IsTiled();
	// Host-only completion: no guest range tracked, no guest write.
	m_scheduler.DeferHostOperation(
	    [&download, mapped, offset, size, backing_size, guest, guest_ok, seq, tick, point, occ,
	     address,
	     width, height, pitch, tiled, board, dump_due, dump_mapped, dump_offset,
	     dump_size, dump_index, dump_dir, dump_episode, dump_burst, dump_token,
	     hash_candidate, hash_episode_id, hash_ms_since_episode, companion,
	     companion_kind, g177, g177_kind, g71, g71_kind, g62, g62_kind, boardtex,
     boardtex_kind, guest_fmt,
	     format_code] {
		    // #311: g71/g62 stats/hash run on the linear mip0 dump
	    // copy (dump_size == size == effective_size there, row
	    // pitch = width, not tiled), so content_hash is over the
	    // exact linear mip0 bytes -- within-session identity is
	    // exact; it is NOT comparable to #310's guest-layout
	    // backing hash. Other surfaces hash the main download
	    // exactly as before. Invalidate before reading either.
	    const bool dump_stats = (g71 || g62) && dump_mapped != nullptr;
	    if (dump_stats) {
		    download.Invalidate(dump_offset, dump_size);
	    } else {
		    download.Invalidate(offset, size);
	    }
		    const auto* host  = static_cast<const uint8_t*>(
		        dump_stats ? dump_mapped : mapped);
		    const auto  stats =
		        dump_stats ? ComputePanelContentStats(host, size, width, height, width, false)
		                   : ComputePanelContentStats(host, size, width, height, pitch, tiled);
		    uint64_t    equal = 0;
		    PanelContentStats guest_stats;
		    if (guest_ok) {
			    guest_stats = ComputePanelContentStats(guest->data(), size, width, height,
			                                           pitch, tiled);
			    // Linear host vs guest-layout snapshot: equality is
			    // not claimed for g71/g62 (equal_bytes stays 0).
			    if (!g71 && !g62) {
				    for (uint64_t i = 0; i < size; i++) {
					    equal += host[i] == (*guest)[i] ? 1u : 0u;
				    }
			    }
		    }
		    char bands_nz[128];
		    char bands_rgb0[128];
		    char bands_hash[192];
		    int  pos_nz = 0, pos_rgb0 = 0, pos_hash = 0;
		    for (int i = 0; i < PanelContentStats::kBands; i++) {
			    pos_nz += std::snprintf(bands_nz + pos_nz, sizeof(bands_nz) - pos_nz,
			                            i == 0 ? "%u" : ",%u", stats.band_nonzero[i]);
			    pos_rgb0 += std::snprintf(bands_rgb0 + pos_rgb0,
			                              sizeof(bands_rgb0) - pos_rgb0, i == 0 ? "%u" : ",%u",
			                              stats.band_rgb_alpha0[i]);
			    pos_hash += std::snprintf(bands_hash + pos_hash,
			                              sizeof(bands_hash) - pos_hash, i == 0 ? "%llx" : ",%llx",
			                              static_cast<unsigned long long>(stats.band_hash[i]));
		    }
		    std::printf(
		        "NHL27PANELTRACE: src=cache contenthash seq=%llu tick=%llu point=%s occ=%llu "
		        "addr=0x%llx extent=%ux%u board=%u companion=%u g177=%u g71=%u g62=%u "
		        "guestfmt=%u fmtcode=%d tiled=%u "
		        "row_bands=%u hash=0x%llx "
		        "texels=%u nonzero=%u alpha_nz=%u rgb_alpha0=%u alpha_min=%u alpha_max=%u "
		        "uniform=%u first=0x%x bands_nz=%s bands_rgb0=%s bands_hash=%s "
		        "guest_ok=%u guest_hash=0x%llx guest_nonzero=%u guest_rgb_alpha0=%u "
		        "equal_bytes=%llu size=%llu backing=%llu\n",
		        static_cast<unsigned long long>(seq),
		        static_cast<unsigned long long>(tick), PanelContentPointName(point),
		        static_cast<unsigned long long>(occ),
		        static_cast<unsigned long long>(address), width, height, board ? 1u : 0u,
		        companion ? 1u : 0u, g177 ? 1u : 0u, g71 ? 1u : 0u,
		        g62 ? 1u : 0u, guest_fmt, format_code,
		        tiled ? 1u : 0u, stats.row_bands ? 1u : 0u,
		        static_cast<unsigned long long>(stats.hash), stats.texels, stats.nonzero,
		        stats.alpha_nz, stats.rgb_nz_alpha0, stats.alpha_min, stats.alpha_max,
		        stats.uniform ? 1u : 0u, stats.first_dword, bands_nz, bands_rgb0, bands_hash,
		        guest_ok ? 1u : 0u, static_cast<unsigned long long>(guest_stats.hash),
		        guest_stats.nonzero, guest_stats.rgb_nz_alpha0,
		        static_cast<unsigned long long>(equal),
		        static_cast<unsigned long long>(size),
		        static_cast<unsigned long long>(backing_size));
		    std::fflush(stdout);
			    bool        write_due     = dump_due;
		    uint64_t    write_index   = dump_index;
		    uint64_t    write_episode = dump_episode;
		    bool        is_hash_dump = false;
		    const char* pool =
		        (companion || g177 || g71 || g62 || boardtex) ? "burst" : "hub";
		    if ((companion || g177 || g71 || g62 || boardtex) &&
		        dump_mapped != nullptr && dump_due) {
		    std::lock_guard lock {g_panelcontent_mutex};
		    (boardtex ? g_boardtex_hash_state
		     : g71    ? g_g71_hash_state
		     : g62    ? g_g62_hash_state
		     : g177   ? g_g177_hash_state
		              : g_companion_hash_state)
		        .NoteSeen(stats.hash);
		    } else if (hash_candidate && dump_mapped != nullptr) {
		    uint64_t hash_index = 0;
		    HashDumpState::Action action;
		    uint64_t unseen = 0, stride_dumps = 0, episode_dumps = 0;
		    {
			    std::lock_guard lock {g_panelcontent_mutex};
			    HashDumpState& hash_state =
			        boardtex ? g_boardtex_hash_state
			        : g71    ? g_g71_hash_state
			        : g62  ? g_g62_hash_state
			        : g177 ? g_g177_hash_state
			               : g_companion_hash_state;
			    action = hash_state.OfferHash(stats.hash, hash_episode_id,
			                                  hash_ms_since_episode, hash_index);
			    unseen        = hash_state.unseen;
			    stride_dumps  = hash_state.stride_dumps;
			    episode_dumps = hash_state.episode_dumps;
		    }
		    if (action == HashDumpState::kStride ||
		        action == HashDumpState::kEpisode ||
		        action == HashDumpState::kFirst) {
			    write_due    = true;
			    is_hash_dump = true;
			    pool = action == HashDumpState::kEpisode ? "episode"
			           : action == HashDumpState::kFirst ? "first"
			                                             : "stride";
			    write_index   = hash_index;
			    write_episode = hash_episode_id;
		    } else if (action != HashDumpState::kSeen) {
			    std::printf(
			        "NHL27PANELTRACE: src=cache %s tick=%llu "
			        "action=%s content_hash=0x%llx unseen=%llu "
			        "stride_dumps=%llu episode_dumps=%llu\n",
			        boardtex || g71 || g62 ? "outfix338"
			        : g177 ? "g177dump308" : "companion305",
			        static_cast<unsigned long long>(tick),
			        action == HashDumpState::kCapRefused ? "cap_refused"
			        : action == HashDumpState::kSeenOverflow
			            ? "seen_overflow"
			            : "stride_refused",
			        static_cast<unsigned long long>(stats.hash),
			        static_cast<unsigned long long>(unseen),
			        static_cast<unsigned long long>(stride_dumps),
			        static_cast<unsigned long long>(episode_dumps));
			    std::fflush(stdout);
		    }
		    }
		    if (write_due && dump_mapped != nullptr) {
			    if (!dump_stats) {
				    download.Invalidate(dump_offset, dump_size);
			    }
			    const auto* linear = static_cast<const uint8_t*>(dump_mapped);
			    // BC3 companion: decode mip0 for stats/regions/PPM; the
			    // raw .bc3 sidecar below is the evidence either way.
			    std::vector<uint8_t> decoded;
			    const uint8_t*       texels     = linear;
			    uint64_t             texel_size = dump_size;
			    if (companion_kind == 1) {
				    decoded = DecodeBc3ToRgba(linear, dump_size, width, height);
				    if (!decoded.empty()) {
					    texels     = decoded.data();
					    texel_size = decoded.size();
				    }
			    } else if (g71_kind == 4) {
				    // RGBA16F g71: decode mip0 for stats/regions/PPM; the
				    // raw .rgba16f sidecar below is the evidence either way.
				    decoded = DecodeRgba16fToRgba(linear, dump_size, width, height);
				    if (!decoded.empty()) {
					    texels     = decoded.data();
					    texel_size = decoded.size();
				    }
			    } else if (G62DecodeRg32uiOk(g62_kind, format_code)) {
				    // RG32UI g62 (fmtcode 8): PPM is a low-byte visualisation
				    // only; the raw .rg32ui sidecar carries the exact uint32
				    // values. #314 fmtcode 9 (RGBA16UI) skips this decode:
				    // texels stays the raw 2048 bytes, sidecar .rgba16ui,
				    // no PPM below, decode offline as 4x u16/texel.
				    decoded = DecodeRg32uiToRgba(linear, dump_size, width, height);
				    if (!decoded.empty()) {
					    texels     = decoded.data();
					    texel_size = decoded.size();
				    }
			    } else if (g177_kind == 3) {
				    // BC5 g177: decode mip0 R/G for stats/regions/PPM;
				    // the raw .bc5 sidecar below is the evidence either way.
				    decoded = DecodeBc5ToRgba(linear, dump_size, width, height);
				    if (!decoded.empty()) {
					    texels     = decoded.data();
					    texel_size = decoded.size();
				    }
			    }
			    const auto  lstats = ComputePanelContentStats(texels, texel_size, width,
			                                                  height, width, false);
			    const auto  regions =
			        ComputePanelDumpRegions(texels, texel_size, width, height, width);
			    std::error_code ec;
			    std::filesystem::create_directories(dump_dir, ec);
			    const char*       surface = boardtex ? "boardtex"
			                                : g71    ? "g71"
			                                : g62  ? "g62"
			                                : g177 ? "g177"
			                                       : "companion";
			    const std::string base =
			        dump_dir + "/" +
			        (is_hash_dump ? HashDumpFileName(surface, write_index, tick, "")
			         : (companion || g177 || g71 || g62 || boardtex)
			             ? EpisodeDumpFileName(surface, write_episode, dump_burst,
			                                   tick, "")
			             : PanelDumpFileName(board, dump_index, tick, ""));
			    const std::string rgba_path =
			        base + (boardtex_kind == 6 ? "rgba"
			                : companion_kind == 1 ? "bc3"
			                : g177_kind == 3    ? "bc5"
			                : g71_kind == 4     ? "rgba16f"
			                : g62_kind == 5
			                    ? G62RawKindName(g62_kind, format_code)
			                    : "rgba");
			    const std::string ppm_path  = base + "ppm";
			    bool              rgba_ok   = false;
			    if (std::FILE* f = std::fopen(rgba_path.c_str(), "wb")) {
				    rgba_ok = std::fwrite(linear, 1, dump_size, f) == dump_size;
				    std::fclose(f);
			    }
			    bool       ppm_ok = false;
			    // #314: no PPM for a raw-only fmtcode-9 dump (ppm_ok
			    // stays 0); every other surface unchanged.
			    const auto rgb =
			        G62RawOnlyDump(g62_kind, format_code)
			            ? std::vector<uint8_t> {}
			            : PanelDumpLinearToRgb(texels, texel_size, width,
			                                   height, width);
			    if (!rgb.empty()) {
				    if (std::FILE* f = std::fopen(ppm_path.c_str(), "wb")) {
					    std::fprintf(f, "P6\n%u %u\n255\n", width, height);
					    ppm_ok = std::fwrite(rgb.data(), 1, rgb.size(), f) == rgb.size();
					    std::fclose(f);
				    }
			    }
			    std::printf(
			        "NHL27PANELTRACE: src=cache paneldump index=%llu board=%u "
			        "episode=%llu burst=%llu token=%llu tick=%llu "
			        "pool=%s companion=%u g177=%u g71=%u g62=%u guestfmt=%u fmtcode=%d "
			        "dump_kind=%s content_hash=0x%llx "
			        "occ=%llu addr=0x%llx "
			        "extent=%ux%u hash=0x%llx nonzero=%u "
			        "alpha_nz=%u rgb_alpha0=%u slot_texels=%u slot_nonzero=%u "
			        "slot_distinct=%u slot_rgb_alpha0=%u name_distinct=%u "
			        "name_nonzero=%u right_distinct=%u rgba_ok=%u ppm_ok=%u path=%s\n",
			        static_cast<unsigned long long>(write_index), board ? 1u : 0u,
			        static_cast<unsigned long long>(write_episode),
			        static_cast<unsigned long long>(dump_burst),
			        static_cast<unsigned long long>(dump_token),
			        static_cast<unsigned long long>(tick),
			        pool, companion ? 1u : 0u, g177 ? 1u : 0u, g71 ? 1u : 0u,
			        g62 ? 1u : 0u, guest_fmt,
			        format_code,
			        boardtex_kind == 6  ? "rgba"
			        : companion_kind == 1 ? "bc3"
			        : g177_kind == 3    ? "bc5"
			        : g71_kind == 4     ? "rgba16f"
			        : g62_kind == 5
			            ? G62RawKindName(g62_kind, format_code)
			            : "rgba",
			        static_cast<unsigned long long>(stats.hash),
			        static_cast<unsigned long long>(occ),
			        static_cast<unsigned long long>(address), width, height,
			        static_cast<unsigned long long>(lstats.hash), lstats.nonzero,
			        lstats.alpha_nz, lstats.rgb_nz_alpha0, regions.slot.texels,
			        regions.slot.nonzero, regions.slot.distinct,
			        regions.slot.rgb_alpha0, regions.name.distinct,
			        regions.name.nonzero, regions.right.distinct, rgba_ok ? 1u : 0u,
			        ppm_ok ? 1u : 0u, ppm_path.c_str());
			    std::fflush(stdout);
		    }
	    },
	    true);
}

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache),
      m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
	m_readback_stills(ReadbackStillsEnabled()) {
	if (m_graphics.CanReportMemoryUsage()) {
		constexpr int64_t GiB = 1024ll * 1024 * 1024;
		const auto        budget =
		    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		m_pressure_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 6 * threshold / 10, budget - GiB), GiB + GiB / 2));
		m_critical_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 2 * threshold / 10, budget - GiB / 2), 3 * GiB));
		m_trigger_gc_memory = static_cast<uint64_t>(std::max<int64_t>((budget - threshold) / 2, 0));
	}
}

TextureCache::~TextureCache() {
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return image.usage.storage ? BindingType::Storage : BindingType::Texture;
}

namespace {
inline void GenCount(std::atomic<uint64_t>& counter) noexcept {
	if (FrameBreakdown::Verbose()) counter.fetch_add(1, std::memory_order_relaxed);
}
} // namespace

void TextureCache::BumpGeneration(uint64_t begin, uint64_t end) noexcept {
	std::lock_guard lock {m_gen_log_mutex};
	const uint64_t generation = m_generation.load(std::memory_order_relaxed) + 1;
	m_gen_log[generation % GEN_LOG_SIZE] = {generation, begin, end};
	m_generation.store(generation, std::memory_order_release);
}

TextureCache::GenCheck TextureCache::CheckGenerationLog(uint64_t memo_gen, uint64_t begin, uint64_t end,
                                                        uint64_t& current) const {
	std::lock_guard lock {m_gen_log_mutex};
	current = m_generation.load(std::memory_order_relaxed);
	if (current < memo_gen || current - memo_gen > GEN_LOG_SIZE) {
		return GenCheck::Overrun;
	}
	for (uint64_t generation = memo_gen + 1; generation <= current; generation++) {
		const auto& entry = m_gen_log[generation % GEN_LOG_SIZE];
		if (entry.generation != generation) {
			return GenCheck::Overrun;
		}
		if (entry.begin < end && begin < entry.end) {
			return GenCheck::Overlap;
		}
	}
	return GenCheck::Clean;
}

// Diagnostic: KYTY_DBG_IMAGE_CHURN=1 prints image inserts and frees (first 4000);
// KYTY_DBG_IMAGE_CHURN=<seconds> starts that long after the first image (e.g. in a match).
static bool ImageChurnLogLine() {
	static const auto start = std::chrono::steady_clock::now();
	static const int64_t from = [] {
		const char* value = std::getenv("KYTY_DBG_IMAGE_CHURN");
		if (value == nullptr || value[0] < '1' || value[0] > '9') return int64_t {-1};
		const auto seconds = std::strtoll(value, nullptr, 10);
		return seconds == 1 ? int64_t {0} : static_cast<int64_t>(seconds);
	}();
	if (from < 0 || std::chrono::steady_clock::now() - start < std::chrono::seconds(from)) return false;
	static std::atomic<uint32_t> lines {0};
	return lines.fetch_add(1, std::memory_order_relaxed) < 4000;
}

ImageId TextureCache::InsertImage(const ImageInfo& info) {
	BufferCache::PerfCount(BufferCache::PerfEvent::ImageInsert);
	if (ImageChurnLogLine()) {
		std::printf("NHL27IMAGE: insert addr=0x%llx size=0x%llx fmt=%s %ux%ux%u levels=%u layers=%u "
		            "tile=%u samples=%u frame=%llu\n",
		            static_cast<unsigned long long>(info.data.address),
		            static_cast<unsigned long long>(info.data.size),
		            vk::to_string(info.pixel_format).c_str(), info.extent.width, info.extent.height,
		            info.extent.depth, info.resources.levels, info.resources.layers,
		            static_cast<uint32_t>(info.tile_mode), info.samples,
		            static_cast<unsigned long long>(BufferCache::PerfFlipCount()));
	}
	// A new image can become the answer for any T# overlapping its guest range (FindImagesInRegion /
	// ResolveOverlap candidates are exactly the registered images overlapping the T# range). Images without
	// guest data are never registered, so no T# lookup can find them.
	GenCount(FrameBreakdown::g_delta.gen_insert);
	const auto id = m_slot_images.insert(m_graphics, m_scheduler, info);
	if (!info.data.Empty()) {
		RegisterImage(id);
		BumpGeneration(info.data.address, info.data.address + info.data.size);
	}
	PanelTraceCacheEvent(PanelTraceLifecycle, "insert", m_slot_images[id], id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1001u), m_slot_images[id], id);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "samples=%u tile=%u guestfmt=%u",
	                      info.samples,
	                      static_cast<uint32_t>(info.tile_mode),
	                      static_cast<uint32_t>(info.guest_format));
	        return std::string(buf);
	    });

	return id;
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.registered || image.info.data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	ImagePageTable::PageRange pages {};
	if (!ImagePageTable::TryGetPageRange(image.info.data.address, image.info.data.size, pages)) {
		EXIT("TextureCache: image registration is outside the guest address space\n");
	}
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		m_image_page_table[page].push_back(id);
	});
	m_images_by_address[image.info.data.address].push_back(id);
	const auto filter_index = AddressFilterIndex(image.info.data.address);
	if (m_address_filter_counts[filter_index]++ == 0) {
		m_address_filter[filter_index / 64].fetch_or(uint64_t {1} << (filter_index % 64), std::memory_order_release);
	}
	m_address_filter_versions[filter_index >> 4u].fetch_add(1, std::memory_order_release);
	m_address_index_version.fetch_add(1, std::memory_order_release);
	image.registered = true;
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	image.lru_tick   = m_gc_tick;
	const auto epoch = ++m_image_set_epoch;
	ForEachPage(image.info.data.address, image.info.data.size,
	            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
	m_total_used_memory += image.AccountedSize();
}

void TextureCache::UnregisterImage(ImageId id) {
	GenCount(FrameBreakdown::g_delta.gen_unregister);
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	// The unregistered image itself is caught by the memo hit-path checks (slot id generation / registered).
	// It is also logged by range: removing a candidate can change which overlap candidate wins for another
	// T# overlapping it (FindImage picks the last matching candidate / last ResolveOverlap result).
	BumpGeneration(image.info.data.address, image.info.data.address + image.info.data.size);
	image.HeapChanged();

	UntrackImage(id);
	ImagePageTable::PageRange pages {};
	if (!ImagePageTable::TryGetPageRange(image.info.data.address, image.info.data.size, pages)) {
		EXIT("TextureCache: registered image is outside the guest address space\n");
	}
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* owners = m_image_page_table.Find(page);
		if (owners == nullptr || !owners->Erase(id)) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
	});
	{
		const auto by_address = m_images_by_address.find(image.info.data.address);
		if (by_address == m_images_by_address.end()) {
			EXIT("TextureCache: image missing from address index\n");
		}
		auto& ids = by_address->second;
		const auto found = std::find(ids.begin(), ids.end(), id);
		if (found == ids.end()) {
			EXIT("TextureCache: image missing from address index\n");
		}
		ids.erase(found);
		if (ids.empty()) m_images_by_address.erase(by_address);
		if (const auto index = AddressFilterIndex(image.info.data.address); --m_address_filter_counts[index] == 0) {
			m_address_filter[index / 64].fetch_and(~(uint64_t {1} << (index % 64)), std::memory_order_release);
		}
	}
	m_lru_cache.Free(image.lru_id);
	const auto accounted = image.AccountedSize();
	if (accounted > m_total_used_memory) {
		EXIT("TextureCache: image accounting underflow\n");
	}
	m_total_used_memory -= accounted;
	image.registered = false;
	const auto epoch = ++m_image_set_epoch;
	ForEachPage(image.info.data.address, image.info.data.size,
	            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
}

bool TextureCache::HasImagesInRegion(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	return FindImagesInRegion(address, size, false).size() != 0;
}

uint64_t TextureCache::ImageEpochInRegion(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	return ImageEpochInRegionUnlocked(address, size);
}

uint64_t TextureCache::ImageEpochInRegionUnlocked(uint64_t address, uint64_t size) const {
	ImagePageTable::PageRange pages {};
	if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
		return UINT64_MAX;
	}
	uint64_t epoch = 0;
	ForEachPage(address, size, [&](uint64_t page) {
		if (const auto* page_epoch = m_image_page_epochs.Find(page)) {
			epoch = std::max(epoch, *page_epoch);
		}
	});
	return epoch;
}

size_t TextureCache::ExactLookupSlot(const ImageInfo& info) noexcept {
	uint64_t hash = info.data.address * 0x9e3779b97f4a7c15ull;
	hash ^= (info.data.size + static_cast<uint64_t>(info.pixel_format)) * 0xc2b2ae3d27d4eb4full;
	hash ^= (static_cast<uint64_t>(info.extent.width) << 32u | info.extent.height) *
	        0x165667b19e3779f9ull;
	return static_cast<size_t>(hash >> 32u) % ExactLookupWays;
}

void TextureCache::DeleteImage(ImageId id) {
	GenCount(FrameBreakdown::g_delta.gen_delete);  // UnregisterImage below logs the range
	auto* image = m_slot_images.try_get(id);
	if (image != nullptr) {
		PanelTraceCacheEvent(PanelTraceLifecycle, "delete", *image, id, m_scheduler,
		    [&] {
		        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1002u), *image, id);
		        return hash;
		    },
		    [&] {
		        char buf[512];
		        std::snprintf(buf, sizeof(buf), "registered=%u depth_id=%u",
		                      image->registered ? 1u : 0u,
		                      image->depth_id ? 1u : 0u);
		        return std::string(buf);
		    });
	}
	if (image == nullptr || !image->registered) {
		return;
	}
	if (image->depth_id) {
		std::erase(m_slot_images[image->depth_id].stencil_ids, id);
	} else if (image->stencil_associated) {
		// Detach first: deleting each association also unlinks it from its depth owner.
		for (const auto association: std::exchange(image->stencil_ids, {})) {
			FreeImage(association);
		}
	}
	if (image->IsGpuModified()) {
		EXIT("TextureCache: deleting a GPU-modified image without resolving its contents\n");
	}
	m_download_images.erase(id);
	if (image->info.metadata.kind == ImageMetadataKind::Htile) {
		m_surface_metas.erase(image->info.metadata.range.address);
	}
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

namespace {

// KYTY_ALIAS_WRITEBACK=1 enables the aliased-image writeback/upload experiment. Off by default.
bool AliasWritebackEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_ALIAS_WRITEBACK");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

enum class AliasAction : int {
	Writeback,
	ForcedUpload,
	DepthInitFromGuest,
	WritebackSkipUnmapped
};

// Marks an overlap/alias resolution that frees images; restores the previous state on exit.
struct AliasFreeScope {
	bool& flag;
	bool  previous;
	explicit AliasFreeScope(bool& f) : flag(f), previous(f) { flag = true; }
	~AliasFreeScope() { flag = previous; }
	AliasFreeScope(const AliasFreeScope&)            = delete;
	AliasFreeScope& operator=(const AliasFreeScope&) = delete;
};

// One NHL27ALIAS line per (action, address); 5000 lines in total.
void AliasLogOnce(AliasAction action, uint64_t address, uint64_t size, const char* detail) {
	static constexpr uint32_t MaxLines = 5000;
	static std::mutex mutex;
	static std::set<std::pair<int, uint64_t>> seen;
	static uint32_t lines = 0;
	std::lock_guard lock(mutex);
	if (lines >= MaxLines || !seen.insert({static_cast<int>(action), address}).second) {
		return;
	}
	lines++;
	static const char* const names[] = {"writeback", "forced_upload", "depth_init_from_guest",
	                                    "writeback_skip_unmapped"};
	std::printf("NHL27ALIAS: %s addr=0x%llx size=0x%llx %s\n", names[static_cast<int>(action)],
	            static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
	            detail);
}

} // namespace

bool TextureCache::WriteBackAliasedImage(ImageId id) {
	// Enqueue only: the download is recorded into the current command buffer and the guest
	// write-back runs as a priority operation. Do not call Finish()/DrainPriorityOperations() here.
	// This runs from FreeImage, reached from FindImage/ResolveOverlap, which still hold image ids.
	// Finish() runs pending deferred erases, which would leave those ids stale (SlotVector
	// operator[] assert). The image memory is released by a deferred erase that runs only after
	// the GPU tick, so the queued download still completes first.
	if (!m_scheduler.Active() || CommandScheduler::InDeferredOperation()) {
		return false;
	}
	const auto& image = m_slot_images[id];
	const auto  address = image.info.data.address;
	const auto  size    = image.info.data.size;
	const auto  format  = vk::to_string(image.backing.format);
	// Refused when the guest range is not backed (TryReadBacking fails) or the image cannot download.
	// The deferred write is tolerant, so an unmap between enqueue and execution is skipped too.
	if (!DownloadImageMemory(id, true)) {
		AliasLogOnce(AliasAction::WritebackSkipUnmapped, address, size, format.c_str());
		return false;
	}
	AliasLogOnce(AliasAction::Writeback, address, size, format.c_str());
	return true;
}

void TextureCache::FreeImage(ImageId id) {
	GenCount(FrameBreakdown::g_delta.gen_free);  // DeleteImage -> UnregisterImage logs the range
	auto& image = m_slot_images[id];
	PanelTraceCacheEvent(PanelTraceLifecycle, "free", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1003u), image, id);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "alias_free=%u",
	                      m_alias_free_in_progress ? 1u : 0u);
	        return std::string(buf);
	    });
	if (ImageChurnLogLine()) {
		std::printf("NHL27IMAGE: free addr=0x%llx size=0x%llx fmt=%s %ux%u gpu_modified=%d frame=%llu\n",
		            static_cast<unsigned long long>(image.info.data.address),
		            static_cast<unsigned long long>(image.info.data.size),
		            vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
		            image.info.extent.height, image.IsGpuModified() ? 1 : 0,
		            static_cast<unsigned long long>(BufferCache::PerfFlipCount()));
	}
	if (image.IsGpuModified()) {
		// Only overlap/alias frees write back. Unmap and GC frees must not enqueue guest writes.
		if (AliasWritebackEnabled() && m_alias_free_in_progress) {
			(void)WriteBackAliasedImage(id);
		}
		if (DepthAliasLog::Enabled() &&
		    DepthAliasLog::Want(image.info.data.address, image.info.data.size) &&
		    DepthAliasLog::TakeLine()) {
			// DIAGNOSTIC (KYTY_DBG_DEPTH_ALIAS): GPU-written content dropped without a download.
			std::printf("NHL27DEPTH: free_gpu_modified_no_download addr=0x%llx size=0x%llx "
			            "fmt=%s extent=%ux%u depth=%d\n",
			            static_cast<unsigned long long>(image.info.data.address),
			            static_cast<unsigned long long>(image.info.data.size),
			            vk::to_string(image.backing.format).c_str(), image.info.extent.width,
			            image.info.extent.height, image.info.IsDepth() ? 1 : 0);
		}
		image.ClearGpuModified();
	}
	DeleteImage(id);
}

void TextureCache::TouchImage(Image& image) {
	if (image.registered && image.lru_tick != m_gc_tick) {
		image.lru_tick = m_gc_tick;
		m_lru_cache.Touch(image.lru_id, m_gc_tick);
	}
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	// Generation is intentionally NOT bumped here (KYTY_DRAWPREP_DELTA): this only changes CPU-dirty and page-watch
	// state (flags, maybe-cpu hash, watcher ranges). FindImage selects images from info/registration only
	// (SameBacking, ResolveOverlap) and never reads those; dirtiness is acted on later by RefreshImage.
	// Registration/free changes still bump via Unregister/Delete/Free.
	GenCount(FrameBreakdown::g_delta.gen_dirty_skipped);
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		image.track_addr     = image_begin;
		image.track_addr_end = image_end;
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
		return;
	}
	if (image_begin < image.track_addr) {
		TrackImageHead(id);
	}
	if (image.track_addr_end < image_end) {
		TrackImageTail(id);
	}
}

void TextureCache::TrackImageHead(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	if (image_begin == image.track_addr) {
		return;
	}
	if (!image.IsTracked() || image_begin > image.track_addr) {
		EXIT("TextureCache: invalid image head tracking range\n");
	}
	const auto size  = image.track_addr - image_begin;
	image.track_addr = image_begin;
	m_page_manager.UpdatePageWatchers<true>(image_begin, size);
}

void TextureCache::TrackImageTail(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_end = image.info.data.End();
	if (image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked() || image.track_addr_end > image_end) {
		EXIT("TextureCache: invalid image tail tracking range\n");
	}
	const auto address   = image.track_addr_end;
	const auto size      = image_end - address;
	image.track_addr_end = image_end;
	m_page_manager.UpdatePageWatchers<true>(address, size);
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.IsTracked()) {
		return;
	}
	// No generation bump: watcher-range change only (see MarkAsMaybeDirty). Unregister bumps on removal.
	GenCount(FrameBreakdown::g_delta.gen_untrack_skipped);
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	// No generation bump: watcher-range change only (see MarkAsMaybeDirty).
	GenCount(FrameBreakdown::g_delta.gen_untrack_skipped);
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	// No generation bump: watcher-range change only (see MarkAsMaybeDirty).
	GenCount(FrameBreakdown::g_delta.gen_untrack_skipped);
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

// The size class of the Be a Pro stills (P8), which the game encodes to PNG on the CPU.
constexpr uint64_t LargeLinearReadbackTexels = 100000;

uint64_t ImageTexels(const ImageInfo& info) {
	return static_cast<uint64_t>(info.extent.width) * info.extent.height * info.extent.depth *
	       info.resources.layers;
}

bool IsLargeLinear(const ImageInfo& info) {
	return !info.IsTiled() && ImageTexels(info) >= LargeLinearReadbackTexels;
}

void TextureCache::TrackImageDownload(ImageId id, Image& image, bool storage) {
	// Small tiled targets are written back too: games read GPU results such as reductions and
	// simulation state from them on the CPU (PPSA04263 keeps the origin of its ocean wave grid
	// in a 1x1 R32G32 target, and its water physics read it to sample the wave heights).
		const auto& info  = image.info;
	const bool  large = IsLargeLinear(info);
	const bool  still = large && m_readback_stills && image.IsGpuModified();
	const bool  flag  = info.IsTiled() ? m_readback_tiled_images &&
	                                        ImageTexels(info) <= SmallTiledReadbackTexels
	                                      : m_readback_linear_images;
	if (large) {
		// One line per address per flip, enrolled or not: a still takes many binds.
		static std::unordered_set<uint64_t> seen;
		const auto flip = BufferCache::PerfFlipCount();
		if (seen.size() < 200 && seen.insert((info.data.address << 20) ^ flip).second) {
			std::printf("NHL27READBACKTRACK: addr=0x%llx fmt=%s %ux%u bind=%s enrolled=%d flip=%llu "
			            "tick=%llu\n",
			            static_cast<unsigned long long>(info.data.address),
			            vk::to_string(info.pixel_format).c_str(), info.extent.width,
			            info.extent.height, storage ? "storage" : "rt", still || flag ? 1 : 0,
			            static_cast<unsigned long long>(flip),
			            static_cast<unsigned long long>(m_scheduler.CurrentTick()));
			std::fflush(stdout);
		}
	}
	if (still || flag) {
		if (!image.IsGpuModified()) {
			EXIT("TextureCache: cannot enroll a non-GPU-owned image for download\n");
		}
		m_download_images.insert(id);
		m_rb_images[(static_cast<uint64_t>(info.pixel_format) << 32) |
		            (static_cast<uint64_t>(info.extent.width) << 16) | info.extent.height]++;
		(flag ? m_rb_flag : m_rb_rule)++;
	}
	if (still) {
		image.download_still = true;
		m_still_pending.store(true, std::memory_order_relaxed);
	}
}

TextureCache::ImageIds TextureCache::FindImagesInRegion(uint64_t address, uint64_t size,
                                                        bool page_overlap) const {
	ImagePageTable::PageRange pages {};
	if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
		return {};
	}

	uint32_t query_epoch = ++m_image_query_epoch;
	if (query_epoch == 0) {
		m_slot_images.ForEach([](ImageId, const Image& image) { image.query_epoch = 0; });
		query_epoch = ++m_image_query_epoch;
	}

	ImageIds result;
	ForEachPage(address, size, [&](uint64_t page) {
		const auto* owners = m_image_page_table.Find(page);
		if (owners == nullptr) {
			return;
		}
		owners->ForEach([&](ImageId id) {
			auto* image = m_slot_images.try_get(id);
			if (image == nullptr) {
				return;
			}
			if (image->query_epoch == query_epoch) {
				return;
			}
			image->query_epoch = query_epoch;
			if (image->Overlaps(address, size, page_overlap)) {
				result.push_back(id);
			}
		});
	});
	return result;
}

ImageId TextureCache::GetNullImage(const ImageDesc& desc) {
	const auto format = desc.info.pixel_format;
	if (const auto found = m_null_images.find(format); found != m_null_images.end()) {
		return found->second;
	}
	ImageInfo info {};
	info.pixel_format    = desc.info.pixel_format;
	info.guest_format    = desc.info.guest_format;
	info.type            = Prospero::ImageType::kColor2D;
	info.extent          = {1, 1, 1};
	info.resources       = {1, 1};
	info.pitch           = 1;
	info.bytes_per_block = std::max(desc.info.bytes_per_block, 1u);
	info.samples         = 1;
	info.tile_mode       = Prospero::TileMode::kLinear;
	info.mip_layout[0]   = {0, info.bytes_per_block, 1, 1};
	const auto id        = InsertImage(info);
	m_null_images.emplace(format, id);
	return id;
}

void TextureCache::ValidateImageViewDesc(const ImageDesc& desc) const {
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::ValidateImageDesc(const ImageDesc& desc) const {
	ImageOps::Validate(desc.info);

	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::PrepareImageCopy(Image& image) {
	if (image.IsCpuDirty()) {
		image.RefreshComplete();
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	const bool source_depth      = source.info.IsDepth();
	const bool destination_depth = destination.info.IsDepth();
	if (source_depth == destination_depth) {
		return false;
	}
	auto&      depth          = source_depth ? source : destination;
	auto&      color          = source_depth ? destination : source;
	const auto transfer_bytes = DepthAspectTransferBytes(depth.backing.format);
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    color.info.bytes_per_block != sizeof(uint16_t) || transfer_bytes != sizeof(uint32_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * transfer_bytes;
	const uint64_t color_slice =
	    static_cast<uint64_t>(color.info.pitch) * color.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || color_slice > UINT64_MAX / layers);
	const auto                       depth_size = depth_slice * layers;
	const auto                       color_size = color_slice * layers;
	const std::array                 depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array color_copies {
	    vk::BufferImageCopy {0,
	                         color.info.pitch,
	                         color.info.extent.height,
	                         {vk::ImageAspectFlagBits::eColor, 0, 0, layers},
	                         {},
	                         color.info.extent}};

	auto                         depth_buffer = m_tiler.GetScratchBuffer(depth_size);
	auto                         color_buffer = m_tiler.GetScratchBuffer(color_size, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(color.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * transfer_bytes,
	    .source_slice_stride = color_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_depth) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, color_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(color_copies, color_buffer.buffer, color_buffer.offset,
		                   color_buffer.size);
	} else {
		source.Download(color_copies, color_buffer.buffer, color_buffer.offset, color_buffer.size);
		m_tiler.ConvertD16(color_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	const bool panel_copy = PanelTraceIsFamily(m_slot_images[destination_id].info) ||
	                        PanelTraceIsFamily(m_slot_images[source_id].info);
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	PrepareImageCopy(destination);
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
		}
		if (panel_copy) {
			PanelTraceCacheEvent(PanelTraceCopy, "copy_mark_only", PanelTraceIsFamily(destination.info) ? destination : source, PanelTraceIsFamily(destination.info) ? destination_id : source_id, m_scheduler,
			    [&] {
			        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1004u), PanelTraceIsFamily(destination.info) ? destination : source, PanelTraceIsFamily(destination.info) ? destination_id : source_id);
			        hash = PanelTraceHashImage(hash, source, source_id);
			        hash = PanelTraceHash(hash, 1u);
			        return hash;
			    },
			    [&] {
			        char buf[512];
			        std::snprintf(buf, sizeof(buf), "path=%s dst=0x%llx:%llu:%ux%u:%s:id%u:%u:backing0x%llx:state%u:metakind%u src=0x%llx:%llu:%ux%u:%s:id%u:%u:backing0x%llx:state%u:metakind%u",
			                      "mark_only",
			                      static_cast<unsigned long long>(destination.info.data.address),
			                      static_cast<unsigned long long>(destination.info.data.size),
			                      destination.info.extent.width,
			                      destination.info.extent.height,
			                      vk::to_string(destination.info.pixel_format).c_str(),
			                      destination_id.index,
			                      destination_id.generation,
			                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImage>(destination.backing.image))),
			                      PanelTraceStateBits(destination),
			                      static_cast<uint32_t>(destination.info.metadata.kind),
			                      static_cast<unsigned long long>(source.info.data.address),
			                      static_cast<unsigned long long>(source.info.data.size),
			                      source.info.extent.width,
			                      source.info.extent.height,
			                      vk::to_string(source.info.pixel_format).c_str(),
			                      source_id.index,
			                      source_id.generation,
			                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImage>(source.backing.image))),
			                      PanelTraceStateBits(source),
			                      static_cast<uint32_t>(source.info.metadata.kind));
			        return std::string(buf);
			    });
		}
		Out332CacheCensus(
		    Common::Experiments::kPanelOut332CacheCopyIn,
		    &source.info, &destination.info, 0, 0, 0, 3,
		    m_scheduler);
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.image_type == destination.backing.image_type ||
	     (source.backing.image_type != vk::ImageType::e1D &&
	      destination.backing.image_type != vk::ImageType::e1D)) &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)));
	const char* copy_path = direct_copy ? "direct" : "d16";
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source)) {
		copy_path = "buffer";
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
	}
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
	}
	destination.ClearBufferModified();
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheCopyIn,
	    &source.info, &destination.info, 0, 0, 0,
	    direct_copy ? 0 : (copy_path[0] == 'b' ? 2 : 1),
	    m_scheduler);
	if (panel_copy) {
		PanelTraceCacheEvent(PanelTraceCopy, "copy_image", PanelTraceIsFamily(destination.info) ? destination : source, PanelTraceIsFamily(destination.info) ? destination_id : source_id, m_scheduler,
		    [&] {
		        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1005u), PanelTraceIsFamily(destination.info) ? destination : source, PanelTraceIsFamily(destination.info) ? destination_id : source_id);
		        hash = PanelTraceHashImage(hash, source, source_id);
		        hash = PanelTraceHash(hash, direct_copy ? 2u : 3u);
		        return hash;
		    },
		    [&] {
		        char buf[512];
		        std::snprintf(buf, sizeof(buf), "path=%s dst=0x%llx:%llu:%ux%u:%s:id%u:%u:backing0x%llx:state%u:metakind%u src=0x%llx:%llu:%ux%u:%s:id%u:%u:backing0x%llx:state%u:metakind%u",
		                      copy_path,
		                      static_cast<unsigned long long>(destination.info.data.address),
		                      static_cast<unsigned long long>(destination.info.data.size),
		                      destination.info.extent.width,
		                      destination.info.extent.height,
		                      vk::to_string(destination.info.pixel_format).c_str(),
		                      destination_id.index,
		                      destination_id.generation,
		                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImage>(destination.backing.image))),
		                      PanelTraceStateBits(destination),
		                      static_cast<uint32_t>(destination.info.metadata.kind),
		                      static_cast<unsigned long long>(source.info.data.address),
		                      static_cast<unsigned long long>(source.info.data.size),
		                      source.info.extent.width,
		                      source.info.extent.height,
		                      vk::to_string(source.info.pixel_format).c_str(),
		                      source_id.index,
		                      source_id.generation,
		                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImage>(source.backing.image))),
		                      PanelTraceStateBits(source),
		                      static_cast<uint32_t>(source.info.metadata.kind));
		        return std::string(buf);
		    });
	}
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	const bool panel_copy = PanelTraceIsFamily(m_slot_images[destination_id].info) ||
	                        PanelTraceIsFamily(m_slot_images[source_id].info);
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
	}
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheCopyMip,
	    &source.info, &destination.info, mip, layer, 0, 0,
	    m_scheduler);
	if (panel_copy) {
		PanelTraceCacheEvent(PanelTraceCopy, "copy_mip", PanelTraceIsFamily(destination.info) ? destination : source, PanelTraceIsFamily(destination.info) ? destination_id : source_id, m_scheduler,
		    [&] {
		        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1006u), PanelTraceIsFamily(destination.info) ? destination : source, PanelTraceIsFamily(destination.info) ? destination_id : source_id);
		        hash = PanelTraceHashImage(hash, source, source_id);
		        hash = PanelTraceHash(hash, mip);
		        hash = PanelTraceHash(hash, layer);
		        return hash;
		    },
		    [&] {
		        char buf[512];
		        std::snprintf(buf, sizeof(buf), "mip=%u layer=%u path=%s dst=0x%llx:%llu:%ux%u:%s:id%u:%u:backing0x%llx:state%u:metakind%u src=0x%llx:%llu:%ux%u:%s:id%u:%u:backing0x%llx:state%u:metakind%u",
		                      mip,
		                      layer,
		                      "mip",
		                      static_cast<unsigned long long>(destination.info.data.address),
		                      static_cast<unsigned long long>(destination.info.data.size),
		                      destination.info.extent.width,
		                      destination.info.extent.height,
		                      vk::to_string(destination.info.pixel_format).c_str(),
		                      destination_id.index,
		                      destination_id.generation,
		                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImage>(destination.backing.image))),
		                      PanelTraceStateBits(destination),
		                      static_cast<uint32_t>(destination.info.metadata.kind),
		                      static_cast<unsigned long long>(source.info.data.address),
		                      static_cast<unsigned long long>(source.info.data.size),
		                      source.info.extent.width,
		                      source.info.extent.height,
		                      vk::to_string(source.info.pixel_format).c_str(),
		                      source_id.index,
		                      source_id.generation,
		                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImage>(source.backing.image))),
		                      PanelTraceStateBits(source),
		                      static_cast<uint32_t>(source.info.metadata.kind));
		        return std::string(buf);
		    });
	}
}

bool TextureCache::DepthOverlapNeedsRecreate(const ImageInfo& requested, BindingType binding,
                                             const Image& cached) {
	// Mirrors ResolveDepthOverlap, which leaves other tile modes to the generic overlap path.
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return false;
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	// PPSA04264
	// PPSA26785: the HTile of the depth source does not matter here, since CopyD16 reads the
	// already-resolved Vulkan depth aspect.
	const bool raw_d16_candidate = binding == BindingType::Texture && cached.info.IsDepth() &&
	                               requested.pixel_format == vk::Format::eR16Uint;
	const bool raw_d16_texture =
	    raw_d16_candidate && cached.info.guest_format == Prospero::BufferFormat::k16UNorm &&
	    requested.guest_format == Prospero::BufferFormat::k16UInt && cached.backing.samples == 1 &&
	    requested.samples == 1 && requested.data.address == cached.info.data.address &&
	    requested.data.size <= cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources == cached.info.resources && requested.type == cached.info.type &&
	    requested.pitch == cached.info.pitch && !requested.HasStencil() &&
	    !cached.info.HasStencil() && !requested.HasMetadata() &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	if (raw_d16_candidate && !raw_d16_texture) {
		static std::atomic<int> reported {0};
		if (reported.fetch_add(1, std::memory_order_relaxed) < 4) {
			std::printf("NHL26DBG: raw D16 texture rejected: guest_fmt=%u/%u backing=%d samples=%u/%u "
			            "addr=0x%llx/0x%llx size=0x%llx/0x%llx extent=%ux%ux%u/%ux%ux%u "
			            "res=%u,%u/%u,%u type=%d/%d pitch=%u/%u stencil=%d/%d meta=%d/%d\n",
			            static_cast<uint32_t>(cached.info.guest_format),
			            static_cast<uint32_t>(requested.guest_format),
			            static_cast<int>(cached.backing.format),
			            static_cast<uint32_t>(cached.backing.samples), requested.samples,
			            static_cast<unsigned long long>(cached.info.data.address),
			            static_cast<unsigned long long>(requested.data.address),
			            static_cast<unsigned long long>(cached.info.data.size),
			            static_cast<unsigned long long>(requested.data.size),
			            cached.info.extent.width, cached.info.extent.height, cached.info.extent.depth,
			            requested.extent.width, requested.extent.height, requested.extent.depth,
			            cached.info.resources.levels, cached.info.resources.layers,
			            requested.resources.levels, requested.resources.layers,
			            static_cast<int>(cached.info.type), static_cast<int>(requested.type),
			            cached.info.pitch, requested.pitch, cached.info.HasStencil(),
			            requested.HasStencil(), static_cast<int>(cached.info.metadata.kind),
			            static_cast<int>(requested.metadata.kind));
			std::fflush(stdout);
		}
	}
	bool recreate = cached.info.resources < requested.resources ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_d16_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget: {
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match);
			// The render area follows the request, so a narrower image would be drawn past its edge.
			const bool depth_grow = DepthGrowRecreate() && cached.info.extent.width < requested.extent.width;
			if (depth_grow) {
				static std::atomic<uint64_t> grows {0};
				const auto grow = grows.fetch_add(1, std::memory_order_relaxed) + 1;
				if ((grow & (grow - 1)) == 0) {
					std::printf("NHL27DEPTHGROW: addr=0x%llx req=%ux%u cached=%ux%u n=%llu\n",
						static_cast<unsigned long long>(requested.data.address),
						requested.extent.width, requested.extent.height,
						cached.info.extent.width, cached.info.extent.height,
						static_cast<unsigned long long>(grow));
					std::fflush(stdout);
				}
			}
			recreate |= depth_grow;
			break;
		}
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	return recreate;
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	// Frees here (via ResolveOverlap) are overlap frees; the flag is set by the caller.
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	// PPSA04264, PPSA04288
	// A partial view retains the entire matching array layout. HTile belongs to
	// the depth source, independently of the data slices copied into color storage.
	const bool retain_cached_layout =
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.bytes_per_block == cached.info.bytes_per_block &&
	    requested.data.address == cached.info.data.address &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 && cached.info.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 &&
	    cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() && !requested.HasMetadata() &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	if (!DepthOverlapNeedsRecreate(requested, binding, cached)) {
		return cached_id;
	}
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data       = cached.info.data;
		info.resources  = cached.info.resources;
		info.mip_layout          = cached.info.mip_layout;
		info.tiling              = cached.info.tiling;
		info.tiled_slice_stride  = cached.info.tiled_slice_stride;
		info.linear_slice_stride = cached.info.linear_slice_stride;
		info.first_tail_level    = cached.info.first_tail_level;
	}
	info.htile_initial_clear  = false;
	const auto replacement_id = InsertImage(info);
	auto&      replacement    = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
		BumpGeneration(cached.info.data.address, cached.info.data.address + cached.info.data.size);
		GenCount(FrameBreakdown::g_delta.gen_rebind);
	}
	const char* copy_path = "none";
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported && AliasWritebackEnabled() && !cached.IsGpuModified()) {
			// Experiment: the old image was never GPU-written, so its contents are not
			// authoritative. Populate the replacement from guest memory instead of copying.
			copy_path = "guest_upload";
			replacement.MarkBufferModified();
			AliasLogOnce(AliasAction::DepthInitFromGuest, cached.info.data.address,
			             cached.info.data.size, vk::to_string(requested.pixel_format).c_str());
		} else if (copy_supported) {
			copy_path = "CopyImage";
			CopyImage(replacement_id, cached_id);
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		copy_path = "ReinterpretMsDepth";
		PrepareImageCopy(replacement);
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	if (DepthAliasLog::Enabled() &&
	    DepthAliasLog::WantEither(cached.info.data.address, cached.info.data.size,
	                              requested.data.address, requested.data.size) &&
	    DepthAliasLog::TakeLine()) {
		// DIAGNOSTIC (KYTY_DBG_DEPTH_ALIAS): depth image recreated from an incompatible image.
		// "ever uploaded" is not tracked per image; buffer_modified/cpu_dirty are the closest state.
		std::printf("NHL27DEPTH: depth_recreate old addr=0x%llx size=0x%llx fmt=%s backing=%s "
		            "extent=%ux%u samples=%u gpu_modified=%d buffer_modified=%d cpu_dirty=%d "
		            "-> new fmt=%s backing=%s depth=%d copy=%s\n",
		            static_cast<unsigned long long>(cached.info.data.address),
		            static_cast<unsigned long long>(cached.info.data.size),
		            vk::to_string(cached.info.pixel_format).c_str(),
		            vk::to_string(cached.backing.format).c_str(), cached.info.extent.width,
		            cached.info.extent.height, cached.backing.samples,
		            cached.IsGpuModified() ? 1 : 0, cached.IsBufferModified() ? 1 : 0,
		            cached.IsCpuDirty() ? 1 : 0, vk::to_string(requested.pixel_format).c_str(),
		            vk::to_string(replacement.backing.format).c_str(),
		            replacement.info.IsDepth() ? 1 : 0, copy_path);
	}
	FreeImage(cached_id);
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	// KYTY_BC_ALIAS=1 (off by default): resolve block/non-block aliases by publishing and freeing
	// one image. Off, compute writes to BC images go through their storage shadows; with both,
	// NHL27's GPU-composited kit textures were freed before their shadows flushed and rendered
	// as the uncoloured template.
	static const bool enabled = [] {
		const char* setting = std::getenv("KYTY_BC_ALIAS");
		return setting != nullptr && setting[0] == '1';
	}();
	return enabled && requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() &&
	       requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block &&
	       requested.samples == 1 && cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	// ObtainBuffer preserves padding and records ownership before the GPU-only transfer.
	auto [buffer, offset] =
	    cache.m_buffer_cache.ObtainBuffer(image.info.data.address, image.info.data.size, true);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	image.MarkBufferModified();
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	// PS5 raw block images can span several packed BC mips. Transfer their complete
	// guest bytes, including tail padding, before retiring the incompatible backing.
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cache.FreeImage(cached_id);
}

} // namespace BcAlias

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool speculative) {
	auto owner = m_slot_images.try_get(cached_id);
	if (owner == nullptr || !owner->registered) {
		return {merged_id};
	}
	if (BcAlias::Matches(requested, owner->info) && !owner->IsCpuDirty()) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	// Every FreeImage below (and in ResolveDepthOverlap/ExpandImage) is an overlap free.
	AliasFreeScope alias_free_scope {m_alias_free_in_progress};
	auto&      cached       = *owner;
	const auto current_tick = m_scheduler.CurrentTick();
	const bool safe_to_delete =
	    current_tick - std::min(current_tick, cached.tick_accessed_last) > NumFramesBeforeRemoval &&
	    cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (speculative && (cached.info.IsDepth() || requested.IsDepth()) &&
		    DepthOverlapNeedsRecreate(requested, binding, cached)) {
			return {.rejected = true};
		}
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id};
		}
		// Equal pitch does not imply equal mip placement: a changed extent can move
		// a level into or out of the mip tail. These are separate guest layouts.
		if (requested.tile_mode != cached.info.tile_mode ||
		    (requested.resources == cached.info.resources &&
		     !std::equal(requested.mip_layout.begin(), requested.mip_layout.end(),
		                 cached.info.mip_layout.begin(),
		                 [](const ImageMipInfo& left, const ImageMipInfo& right) {
			                 return left.offset == right.offset && left.size == right.size &&
			                        left.pitch == right.pitch && left.height == right.height &&
			                        left.tail_x == right.tail_x && left.tail_y == right.tail_y &&
			                        left.surface_z == right.surface_z;
		                 }))) {
			if (safe_to_delete) {
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		// Volume depth is not an array-layer count. A larger depth can retain the
		// same block-slice layout while requiring a larger native image.
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.width == cached.info.extent.width &&
		      requested.extent.height == cached.info.extent.height &&
		      requested.extent.depth > cached.info.extent.depth))) {
			return {ExpandImage(requested, cached_id)};
		}
		// PPSA08394
		// A view cannot change the native image type or grow its extent.
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources &&
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format) &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		// PS5 mip tails can expose more levels without increasing the guest allocation.
		if (requested.pixel_format == cached.info.pixel_format &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent &&
		      cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			const auto result    = m_slot_images.try_get(result_id);
			return {result != nullptr && ImageViewOps::FormatsCompatible(result->info.pixel_format,
			                                                             requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	const int32_t requested_mip = requested.MipOf(cached.info);
	if (requested_mip >= 0) {
		const int32_t layer = requested.SliceOf(cached.info, requested_mip);
		return {cached_id, requested_mip, layer};
	}

	const int32_t mip = cached.info.MipOf(requested);
	if (mip >= 0) {
		const int32_t layer = cached.info.SliceOf(requested, mip);
		if (!merged_id) {
			return {ExpandImage(requested, cached_id)};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		BumpGeneration(cached.info.data.address, cached.info.data.address + cached.info.data.size);
		GenCount(FrameBreakdown::g_delta.gen_rebind);
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(mip),
		             static_cast<uint32_t>(layer));
		FreeImage(cached_id);
		return {merged_id};
	}
	if (DepthAliasLog::Enabled() &&
	    DepthAliasLog::WantEither(requested.data.address, requested.data.size,
	                              cached.info.data.address, cached.info.data.size) &&
	    DepthAliasLog::TakeLine()) {
		// DIAGNOSTIC (KYTY_DBG_DEPTH_ALIAS): partial overlap that falls through without a copy.
		std::printf("NHL27DEPTH: partial_overlap_skipped requested addr=0x%llx size=0x%llx "
		            "fmt=%s | cached addr=0x%llx size=0x%llx fmt=%s freed=%d\n",
		            static_cast<unsigned long long>(requested.data.address),
		            static_cast<unsigned long long>(requested.data.size),
		            vk::to_string(requested.pixel_format).c_str(),
		            static_cast<unsigned long long>(cached.info.data.address),
		            static_cast<unsigned long long>(cached.info.data.size),
		            vk::to_string(cached.info.pixel_format).c_str(),
		            (requested.data.address >= cached.info.data.address && safe_to_delete) ? 1 : 0);
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		FreeImage(cached_id);
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	RefreshCopySource(source_id);
	const auto expanded_id = InsertImage(info);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
		BumpGeneration(source.info.data.address, source.info.data.address + source.info.data.size);
		GenCount(FrameBreakdown::g_delta.gen_rebind);
	}
	InitializeImage(expanded_id);
	const int32_t mip = source.info.MipOf(info);
	const int32_t layer = source.info.SliceOf(info, mip);
	if (layer >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(mip),
		             static_cast<uint32_t>(layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	FreeImage(source_id);
	return expanded_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

// Forward decl (#330): definition sits with ClearImage below;
// UploadImage (above it) also logs into the witness.
static void MagentaWitnessClearLog(const char* kind, uint64_t addr,
                                   uint32_t width, uint32_t height,
                                   uint32_t guest_format, uint64_t extra);

// #338 plate force-upload + host readback witness. Env gate is
// the cache-side exact-"1" check (FrameWitnessCacheOn
// precedent): malformed KYTY_MAGENTA_PLATESUB never enables
// either lane here, matching the draw TU fail-safe.
static bool PlateSubCacheOn() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_MAGENTA_PLATESUB");
		return v != nullptr && v[0] == '1' && v[1] == '\0';
	}();
	return on;
}
static Common::Experiments::PlateForceState        g_plate_force;
static Common::Experiments::PlateHostReadbackState g_plate_readback;
static std::atomic<uint64_t> g_plate_readback_last_hash {0};
static std::atomic<bool>     g_plate_readback_has_last {false};

// Host readback of the 16 B plate block at the texture-bind
// point (FindTexture, after RefreshImage): the host image as
// the draw about to be recorded will sample it. Placed in the
// cache TU, not the renderDraw hook: renderDraw has no host
// image access (m_slot_images is cache-owned, no public
// download-by-id in the staged headers), while this point has
// image_id + desc.view_info and reuses the proven
// PanelContentHashMaybe download machinery (Download utility
// buffer, Image::Download, host barrier, DeferHostOperation).
// View format/levels/layers/type are logged; swizzle/blend/
// write-mask/depth-stencil are draw state, not accessible at
// this hook. Perturbation: Image::Download ends rendering
// (panel-hash precedent); reads bounded by
// PlateHostReadbackState (first 8 binds, then every 1024th;
// result logged first 8 + on hash change).
static void PlateHostReadbackMaybe(Image& image, ImageId id,
                                   const TextureCache::ImageDesc& desc,
                                   BufferCache& buffer_cache,
                                   CommandScheduler& scheduler) {
	namespace Exp = Common::Experiments;
	const auto& info = image.info;
	if (!PlateSubCacheOn() ||
	    static_cast<uint32_t>(info.guest_format) !=
	        Exp::kPlateSubFormat ||
	    info.extent.width != 4 || info.extent.height != 4) {
		return;
	}
	const char* refuse = nullptr;
	if (desc.view_info.base_level != 0) {
		refuse = "base_level";
	} else if (info.samples != 1 || image.backing.samples != 1) {
		refuse = "msaa";
	} else if (image.IsCpuDirty() || image.IsBufferModified()) {
		refuse = "cpu_or_buffer_dirty";
	}
	if (refuse != nullptr) {
		if (g_plate_readback.NoteSkip(false)) {
			std::printf(
			    "NHL27MAGENTA plate-readback-skip addr=0x%llx "
			    "image_id=%u:%u reason=%s base_level=%u samples=%u "
			    "refused=%llu tick=%llu\n",
			    static_cast<unsigned long long>(info.data.address),
			    id.index, id.generation, refuse,
			    desc.view_info.base_level, info.samples,
			    static_cast<unsigned long long>(
			        g_plate_readback.refused),
			    static_cast<unsigned long long>(
			        scheduler.CurrentTick()));
			std::fflush(stdout);
		}
		return;
	}
	if (!g_plate_readback.Offer()) {
		return;
	}
	const uint64_t seq    = g_plate_readback.enqueued;
	const uint64_t offers = g_plate_readback.offers;
	auto& download =
	    buffer_cache.GetUtilityBuffer(MemoryUsage::Download);
	auto [mapped, offset] = download.Map(Exp::kPlateSubBytes, 4);
	if (mapped == nullptr) {
		if (g_plate_readback.NoteSkip(true)) {
			std::printf(
			    "NHL27MAGENTA plate-readback-skip addr=0x%llx "
			    "image_id=%u:%u reason=map_fail seq=%llu "
			    "read_fail=%llu tick=%llu\n",
			    static_cast<unsigned long long>(info.data.address),
			    id.index, id.generation,
			    static_cast<unsigned long long>(seq),
			    static_cast<unsigned long long>(
			        g_plate_readback.read_fail),
			    static_cast<unsigned long long>(
			        scheduler.CurrentTick()));
			std::fflush(stdout);
		}
		return;
	}
	download.Commit();
	const vk::BufferImageCopy copy {
	    offset, 4, 4,
	    {vk::ImageAspectFlagBits::eColor, 0,
	     desc.view_info.base_layer, 1},
	    {}, {4, 4, 1}};
	image.Download(std::span<const vk::BufferImageCopy>(&copy, 1),
	               download.Handle(), offset, Exp::kPlateSubBytes);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite |
	                        vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer = download.Handle();
	barrier.offset = offset;
	barrier.size   = Exp::kPlateSubBytes;
	scheduler.EndRendering();
	scheduler.Current().Handle().pipelineBarrier(
	    vk::PipelineStageFlagBits::eAllCommands,
	    vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
	    &barrier, 0, nullptr);
	const uint64_t address     = info.data.address;
	const uint64_t tick        = scheduler.CurrentTick();
	const uint32_t view_format =
	    static_cast<uint32_t>(desc.view_info.format);
	const uint32_t base_layer  = desc.view_info.base_layer;
	const uint32_t level_count = desc.view_info.level_count;
	const uint32_t layer_count = desc.view_info.layer_count;
	const uint32_t view_type =
	    static_cast<uint32_t>(desc.view_info.type);
	if (seq <= Exp::PlateHostReadbackState::kFirstCap) {
		std::printf(
		    "NHL27MAGENTA plate-readback-enqueue seq=%llu "
		    "addr=0x%llx image_id=%u:%u tick=%llu offers=%llu\n",
		    static_cast<unsigned long long>(seq),
		    static_cast<unsigned long long>(address), id.index,
		    id.generation, static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(offers));
		std::fflush(stdout);
	}
	scheduler.DeferHostOperation(
	    [&download, mapped, offset, seq, offers, address, tick,
	     id, view_format, base_layer, level_count, layer_count,
	     view_type] {
		    namespace Exp = Common::Experiments;
		    download.Invalidate(offset, Exp::kPlateSubBytes);
		    const auto* host = static_cast<const uint8_t*>(mapped);
		    const uint64_t hash =
		        Exp::MagentaBytesHash(host, Exp::kPlateSubBytes);
		    const bool magenta = Exp::PlateSubPatternMatches(host);
		    if (!Exp::PlateHostReadbackState::ShouldLog(
		            seq, hash,
		            g_plate_readback_last_hash.load(
		                std::memory_order_relaxed),
		            g_plate_readback_has_last.load(
		                std::memory_order_relaxed))) {
			    return;
		    }
		    g_plate_readback_last_hash.store(
		        hash, std::memory_order_relaxed);
		    g_plate_readback_has_last.store(
		        true, std::memory_order_relaxed);
		    char hex[33] = {};
		    for (uint64_t i = 0; i < Exp::kPlateSubBytes; i++) {
			    std::snprintf(hex + i * 2, 3, "%02x", host[i]);
		    }
		    std::printf(
		        "NHL27MAGENTA plate-readback seq=%llu addr=0x%llx "
		        "image_id=%u:%u tick=%llu offers=%llu magenta=%u "
		        "hash=0x%016llx bytes=%s view_format=%u "
		        "base_level=0 level_count=%u base_layer=%u "
		        "layer_count=%u view_type=%u\n",
		        static_cast<unsigned long long>(seq),
		        static_cast<unsigned long long>(address), id.index,
		        id.generation, static_cast<unsigned long long>(tick),
		        static_cast<unsigned long long>(offers),
		        magenta ? 1u : 0u,
		        static_cast<unsigned long long>(hash), hex,
		        view_format, level_count, base_layer, layer_count,
		        view_type);
		    std::fflush(stdout);
	    });
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	BufferCache::PerfCount(BufferCache::PerfEvent::ImageUpload);
	MagentaWitnessClearLog(
	    "upload", image.info.data.address, image.info.extent.width,
	    image.info.extent.height,
	    static_cast<uint32_t>(image.info.guest_format), source_offset);
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheUpload, nullptr,
	    &image.info, 0, 0, 0, 0, m_scheduler);
	auto& destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	PanelTraceCacheEvent(PanelTraceUpload, "upload", image, ImageId {}, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1007u), image, ImageId {});
	        hash = PanelTraceHash(hash, static_cast<uint32_t>(binding));
	        hash = PanelTraceHash(hash, source_offset);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "binding=%u source_offset=%llu depth_id=%u",
	                      static_cast<uint32_t>(binding),
	                      static_cast<unsigned long long>(source_offset),
	                      image.depth_id ? 1u : 0u);
	        return std::string(buf);
	    });
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     info.samples != 1 || image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		if (binding == BindingType::VideoOut &&
		    info.metadata.compression != VideoOutCompression::Uncompressed) {
			EXIT("TextureCache: invalid video-out upload\n");
		}
		// #338 plate force-upload: g173 4x4 uploads carry the
		// magenta pattern regardless of guest/BufferCache bytes
		// (skip Detile; staging = repeated pattern over
		// LinearSize, staged via the Stream utility buffer --
		// Buffer::Copy host staging, PrepareIndexBuffer pattern;
		// Stream is the tiler/upload-source buffer). Works from
		// the first upload. Shape match with out-of-bounds
		// LinearSize is counted refused and falls through to the
		// normal upload (instrument fault if it dominates).
		namespace Exp = Common::Experiments;
		if (Exp::PlateForceUploadMatches(
		        PlateSubCacheOn(),
		        static_cast<uint32_t>(info.guest_format),
		        info.extent.width, info.extent.height,
		        info.LinearSize())) {
			const uint64_t size = info.LinearSize();
			std::vector<uint8_t> staging(
			    static_cast<size_t>(size));
			(void)Exp::PlateFillPattern(staging.data(), size);
			auto& stream = m_buffer_cache.GetUtilityBuffer(
			    MemoryUsage::Stream);
			const uint64_t offset =
			    stream.Copy(staging.data(), size, 16);
			destination.Upload(info.BufferCopies(offset),
			                   stream.Handle(), offset, size);
			Common::DebugCounters::Add(
			    Common::DebugCounters::Counter::TextureUploadBytes,
			    size);
			g_plate_force.NoteForced();
			const int64_t now_ms = static_cast<int64_t>(
			    std::chrono::duration_cast<
			        std::chrono::milliseconds>(
			        std::chrono::steady_clock::now()
			            .time_since_epoch())
			        .count());
			if (g_plate_force.OfferDetail()) {
				std::printf(
				    "NHL27MAGENTA plateforce-upload addr=0x%llx "
				    "size=%llu forced=%llu refused=%llu tick=%llu\n",
				    static_cast<unsigned long long>(
				        info.data.address),
				    static_cast<unsigned long long>(size),
				    static_cast<unsigned long long>(
				        g_plate_force.forced_uploads),
				    static_cast<unsigned long long>(
				        g_plate_force.refused),
				    static_cast<unsigned long long>(
				        m_scheduler.CurrentTick()));
				std::fflush(stdout);
			}
			if (g_plate_force.SummaryDue(now_ms)) {
				std::printf(
				    "NHL27MAGENTA plateforce-summary forced=%llu "
				    "refused=%llu tick=%llu\n",
				    static_cast<unsigned long long>(
				        g_plate_force.forced_uploads),
				    static_cast<unsigned long long>(
				        g_plate_force.refused),
				    static_cast<unsigned long long>(
				        m_scheduler.CurrentTick()));
				std::fflush(stdout);
			}
			return;
		}
		if (PlateSubCacheOn() &&
		    static_cast<uint32_t>(info.guest_format) ==
		        Exp::kPlateSubFormat &&
		    info.extent.width == 4 && info.extent.height == 4 &&
		    g_plate_force.NoteRefused()) {
			std::printf(
			    "NHL27MAGENTA plateforce-refused addr=0x%llx "
			    "linear_size=%llu forced=%llu refused=%llu "
			    "tick=%llu\n",
			    static_cast<unsigned long long>(
			        info.data.address),
			    static_cast<unsigned long long>(info.LinearSize()),
			    static_cast<unsigned long long>(
			        g_plate_force.forced_uploads),
			    static_cast<unsigned long long>(
			        g_plate_force.refused),
			    static_cast<unsigned long long>(
			        m_scheduler.CurrentTick()));
			std::fflush(stdout);
		}
		const auto linear = m_tiler.Detile(source.Handle(), source_offset, info);
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (info.samples != 1 || destination.backing.samples != 1 ||
	    info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.linear_slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = image.depth_id ? 1u : DepthAspectTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

void TextureCache::InitializeImage(ImageId id) {
	auto& image = m_slot_images[id];
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheInitialize,
	    nullptr, &image.info, 0, 0, 0, 0, m_scheduler);
	PanelTraceCacheEvent(PanelTraceInitialize, "initialize", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1008u), image, id);
	        hash = PanelTraceHash(hash, static_cast<uint32_t>(image.info.metadata.compression));
	        hash = PanelTraceHash(hash, image.info.samples);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "outcome=%s compression=%u samples=%u",
	                      image.info.metadata.compression != VideoOutCompression::Uncompressed ? "skip_compressed" : image.info.samples > 1 ? "skip_msaa" : (image.IsBufferModified() || image.IsCpuDirty()) ? "upload" : "no_upload",
	                      static_cast<uint32_t>(image.info.metadata.compression),
	                      image.info.samples);
	        return std::string(buf);
	    });
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (image.IsCpuDirty()) {
			image.RefreshComplete();
		}
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload) {
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainBufferForImage(image.info.data.address, image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		UploadImage(image, *source, source_offset);
		// Frame dump session record: remember every uploaded guest texture so
		// an F2 dump can include textures uploaded before the captured frame.
		if (FrameDump::Enabled()) {
			FrameDump::NoteTextureUpload(image.info);
		}
		image.ClearBufferModified();
	}
	if (image.IsCpuDirty()) {
		image.RefreshComplete();
	}
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                       uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheMaterialize,
	    nullptr, &desc.info, 0, metadata_base_layer, 0, 0,
	    m_scheduler);
	const auto range = desc.info.metadata.range;
	{
		std::scoped_lock lock {m_lock};
		auto& image         = m_slot_images[id];
		image.info.metadata = desc.info.metadata;
		// Native color metadata must not retain a reused HTile/CMask/FMask clear flag.
		m_surface_metas.erase(range.address);
		if (range.size == 0 || desc.info.resources.levels != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	// These one-mip surfaces use complete 4 KiB color metadata blocks.
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	const auto& view           = desc.view_info;
	const bool  volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto  first          = volume_texture ? 0u : metadata_base_layer;
	const auto  image_first    = volume_texture ? 0u : view.base_layer;
	const auto  count          = volume_texture ? desc.info.extent.depth : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	// Only the selected slices are inspected below. Synchronize actual dirty bytes in that
	// interval, rather than other layers or unrelated GPU-owned bytes on tracked pages.
	const auto slice_size = range.size / layers;
	const auto selected_address = range.address + slice_size * first;
	const auto selected_size = slice_size * count;
	// KYTY_PERF_NO_SYNC_READBACK: when the GPU wrote these slices with a uniform dword fill that
	// the buffer cache recorded, the clear code is known without draining the GPU queue. The
	// fill is dropped by any later write, download or invalidation of the range.
	uint32_t shadow_value = 0;
	// Asked once: the three checks below wanted it each (0.8% of the execution thread in play).
	const bool gpu_dirty = selected_size != 0 && m_buffer_cache.HasGpuDirtyBytes(selected_address, selected_size);
	const bool shadowed  = gpu_dirty && desc.type != BindingType::VideoOut && BufferCache::PerfNoSyncReadback() &&
	                      m_buffer_cache.TryGetGpuFill(selected_address, selected_size, shadow_value);
	if (shadowed) {
		BufferCache::PerfCount(BufferCache::PerfEvent::ColorClearShadowHit);
	}
	// Experiment FillPatterns: the GPU filled every selected slice with a repeating element whose
	// bytes differ, so no slice holds one repeated clear code: nothing to materialize, and no
	// readback is needed to find that out.
	if (!shadowed && selected_size != 0 && desc.type != BindingType::VideoOut &&
	    Common::Experiments::Enabled(Common::Experiments::FillPatterns) &&
	    BufferCache::PerfNoSyncReadback() &&
	    m_buffer_cache.HasGpuDirtyBytes(selected_address, selected_size) &&
	    m_buffer_cache.GpuFillCoversNonUniform(selected_address, selected_size)) {
		if (FrameBreakdown::Enabled()) {
			static std::atomic<uint64_t> hits {0};
			static std::atomic<int64_t>  last_print {0};
			const auto n = hits.fetch_add(1, std::memory_order_relaxed) + 1;
			const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
			                        std::chrono::steady_clock::now().time_since_epoch()).count();
			int64_t last = last_print.load(std::memory_order_relaxed);
			if (now - last >= 5000 && last_print.compare_exchange_strong(last, now)) {
				std::printf("NHL27PATTERN: color-clear readbacks skipped=%llu\n",
				            static_cast<unsigned long long>(n));
				std::fflush(stdout);
			}
		}
		return;
	}
	// Experiment GpuColorClear: the GPU wrote these metadata bytes. Check them on the GPU and clear
	// through conditional rendering instead of reading them back, which waits for that GPU work.
	if (!shadowed && gpu_dirty && m_graphics.conditional_rendering_enabled &&
	    Common::Experiments::Enabled(Common::Experiments::GpuColorClear) &&
	    MaterializeColorClearOnGpu(id, desc, selected_address, slice_size, count, image_first)) {
		return;
	}
	// This may submit; never hold the texture lock across the readback.
	if (!shadowed && gpu_dirty) {
		static const bool debug_cpu = std::getenv("KYTY_DBG_GPU_CLEAR") != nullptr;
		static uint32_t   cpu_logged = 0;
		if (debug_cpu && cpu_logged++ < 32) {
			std::printf("NHL27GPUCLEAR: cpu-readback address=0x%llx size=%llu cond=%d exp=%d\n",
			            static_cast<unsigned long long>(selected_address),
			            static_cast<unsigned long long>(selected_size), m_graphics.conditional_rendering_enabled ? 1 : 0,
			            Common::Experiments::Enabled(Common::Experiments::GpuColorClear) ? 1 : 0);
		}
		m_buffer_cache.ReadMemory(selected_address, selected_size, false,
		                          BufferCache::ReadCaller::ColorClear);
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = range.address + slice_size * (first + slice);
		uint8_t code = 0;
		if (shadowed) {
			// Slices are 4 KiB aligned, so the first byte is the fill's low byte.
			code = static_cast<uint8_t>(shadow_value >> (((address - selected_address) & 3u) * 8u));
		} else if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		vk::ClearValue clear {};
		if (!DecodeColorClear(desc, code, clear.color)) {
			continue;
		}
		std::vector<uint8_t> bytes(slice_size);
		if (shadowed) {
			// A repeated dword is one repeated byte only when all four of its bytes agree.
			if (shadow_value != static_cast<uint32_t>(code) * 0x01010101u) {
				continue;
			}
		} else {
			if (!LibKernel::Memory::TryReadBacking(address, bytes.data(), bytes.size())) {
				EXIT("TextureCache: failed to read color metadata slice\n");
			}
			// Eight bytes at a time: metadata slices are tens of KiB (1.5% of the execution thread
			// when compared bytewise).
			const uint64_t pattern = uint64_t {code} * 0x0101010101010101ull;
			size_t         at      = 0;
			bool           uniform = true;
			for (; uniform && at + sizeof(uint64_t) <= bytes.size(); at += sizeof(uint64_t)) {
				uint64_t word = 0;
				std::memcpy(&word, bytes.data() + at, sizeof(word));
				uniform = word == pattern;
			}
			for (; uniform && at < bytes.size(); ++at) {
				uniform = bytes[at] == code;
			}
			if (!uniform) {
				continue;
			}
		}
		{
			std::scoped_lock lock {m_lock};
			const auto& image = m_slot_images[id];
			const bool depth = image.info.IsDepth();
			if (depth) {
				const auto value = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			PanelTraceCacheEvent(PanelTraceMaterialize, "materialize_clear", image, id, m_scheduler,
			    [&] {
			        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1009u), image, id);
			        hash = PanelTraceHashDesc(hash, desc);
			        hash = PanelTraceHash(hash, code);
			        hash = PanelTraceHash(hash, slice);
			        uint32_t clear_bits = 0;
			        for (int i = 0; i < 4; i++) { std::memcpy(&clear_bits, &clear.color.float32[i], 4); hash = PanelTraceHash(hash, clear_bits); }
			        return hash;
			    },
			    [&] {
			        char buf[512];
			        std::snprintf(buf, sizeof(buf), "code=%u slice=%u metakind_desc=%u clear=%.6g,%.6g,%.6g,%.6g viewfmt=%s meta_range=0x%llx:%llu",
			                      static_cast<uint32_t>(code),
			                      slice,
			                      static_cast<uint32_t>(desc.info.metadata.kind),
			                      clear.color.float32[0],
			                      clear.color.float32[1],
			                      clear.color.float32[2],
			                      clear.color.float32[3],
			                      vk::to_string(view.format).c_str(),
			                      static_cast<unsigned long long>(range.address),
			                      static_cast<unsigned long long>(range.size));
			        return std::string(buf);
			    }, PanelTraceIsFamily(desc.info));
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
			            view.base_level, view.level_count,
			            image_first + slice, 1}, clear);
		}
		// Publish the conversion's expanded keys without treating them as guest writes
		// to overlapping image data, and without reading GPU-owned metadata back first.
		if (desc.type != BindingType::VideoOut) {
			std::fill(bytes.begin(), bytes.end(), uint8_t {0xff});
			if (shadowed) {
				// The expanded keys below replace the GPU's fill, so there is nothing to download.
				m_buffer_cache.DiscardGpuModified(address, slice_size);
			}
			BufferCache::WriteTagScope tag(BufferCache::WriteTag::TextureKeys);
			m_buffer_cache.InvalidateMemory(address, slice_size);
			LibKernel::Memory::WriteBacking(address, bytes.data(), bytes.size());
		}
	}
}

bool TextureCache::MaterializeColorClearOnGpu(ImageId id, const ImageDesc& desc, uint64_t address,
                                              uint64_t slice_size, uint32_t count, uint32_t image_first) {
	const auto& view = desc.view_info;
	// KYTY_DBG_GPU_CLEAR=1: which path the first checks take (NHL27GPUCLEAR).
	static const bool debug = std::getenv("KYTY_DBG_GPU_CLEAR") != nullptr;
	static uint32_t   logged = 0;
	const auto        note   = [&](const char* what) {
		if (debug && logged++ < 64) {
			std::printf("NHL27GPUCLEAR: %s address=0x%llx slice=%llu count=%u levels=%u volume=%d type=%d\n", what,
			            static_cast<unsigned long long>(address), static_cast<unsigned long long>(slice_size), count,
			            view.level_count, desc.info.IsVolume() ? 1 : 0, static_cast<int>(desc.type));
		}
	};
	if (count == 0 || count > 64 || view.level_count != 1 || desc.info.IsVolume() || slice_size % 4 != 0 ||
	    slice_size / 4 > UINT32_MAX) {
		note("shape");
		return false;
	}
	// The codes a uniform slice could hold that decode to a clear color for this view.
	std::array<uint8_t, 8>             codes {};
	std::array<vk::ClearColorValue, 8> colors {};
	size_t                             candidates = 0;
	for (const uint8_t code: {uint8_t {0x00}, uint8_t {0x20}, uint8_t {0x40}, uint8_t {0x80}, uint8_t {0xc0}}) {
		vk::ClearColorValue color {};
		if (DecodeColorClear(desc, code, color)) {
			codes[candidates]    = code;
			colors[candidates++] = color;
		}
	}
	if (candidates == 0) {
		note("no-candidates");
		return true; // No slice could clear: the CPU path would neither clear nor expand.
	}
	{
		std::scoped_lock lock {m_lock};
		auto&            image = m_slot_images[id];
		if (!(image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment)) {
			note("no-attachment-usage");
			return false;
		}
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const bool expand        = desc.type != BindingType::VideoOut;
	const auto [buffer, offset] = m_buffer_cache.ObtainBuffer(address, slice_size * count, expand, false);
	if (!buffer->HasDeviceAddress()) {
		note("stream-buffer");
		return false;
	}
	if (m_color_clear_check == nullptr) {
		m_color_clear_check = std::make_shared<ColorClearCheck>(m_graphics, m_scheduler);
	}
	const auto [predicates, first] = m_color_clear_check->Record(
	    command, buffer->BufferDeviceAddress() + offset, static_cast<uint32_t>(slice_size / 4), count,
	    std::span(codes.data(), candidates), expand);
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TrackImage(id);
	if (image.IsBufferModified() || image.IsCpuDirty()) {
		InitializeImage(id);
	}
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheMaterialize,
	    nullptr, &image.info, 0, image_first, 0, 1,
	    m_scheduler);
	PanelTraceCacheEvent(PanelTraceMaterialize, "materialize_gpu", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1010u), image, id);
	        hash = PanelTraceHashDesc(hash, desc);
	        hash = PanelTraceHash(hash, candidates);
	        hash = PanelTraceHash(hash, slice_size);
	        hash = PanelTraceHash(hash, count);
	        for (size_t k = 0; k < candidates; k++) hash = PanelTraceHash(hash, codes[k]);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "candidates=%llu slice_size=%llu count=%u image_first=%u metakind_desc=%u meta_addr=0x%llx",
	                      static_cast<unsigned long long>(candidates),
	                      static_cast<unsigned long long>(slice_size),
	                      count,
	                      image_first,
	                      static_cast<uint32_t>(desc.info.metadata.kind),
	                      static_cast<unsigned long long>(address));
	        return std::string(buf);
	    }, PanelTraceIsFamily(desc.info));
	const auto       native = command.Handle();
	const vk::Extent2D extent {std::max(image.info.extent.width >> view.base_level, 1u),
	                           std::max(image.info.extent.height >> view.base_level, 1u)};
	for (uint32_t slice = 0; slice < count; slice++) {
		ImageViewInfo target {};
		target.format      = view.format;
		target.type        = vk::ImageViewType::e2D;
		target.base_level  = view.base_level;
		target.base_layer  = image_first + slice;
		target.layer_count = 1;
		target.usage       = vk::ImageUsageFlagBits::eColorAttachment;
		image.Transit(vk::ImageLayout::eColorAttachmentOptimal, vk::AccessFlagBits2::eColorAttachmentWrite, {}, native);
		vk::RenderingAttachmentInfo attachment {};
		attachment.imageView   = image.FindView(target);
		attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
		attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
		attachment.storeOp     = vk::AttachmentStoreOp::eStore;
		vk::RenderingInfo rendering {};
		rendering.renderArea.extent = extent;
		rendering.layerCount           = 1;
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachments    = &attachment;
		native.beginRendering(&rendering);
		for (size_t k = 0; k < candidates; k++) {
			vk::ConditionalRenderingBeginInfoEXT condition {};
			condition.buffer = predicates;
			condition.offset = first + (static_cast<uint64_t>(slice) * 8u + k) * sizeof(uint32_t);
			native.beginConditionalRenderingEXT(&condition);
			vk::ClearAttachment clear {};
			clear.aspectMask        = vk::ImageAspectFlagBits::eColor;
			clear.colorAttachment   = 0;
			clear.clearValue.color  = colors[k];
			const vk::ClearRect rect {{{0, 0}, extent}, 0, 1};
			native.clearAttachments(1, &clear, 1, &rect);
			native.endConditionalRenderingEXT();
		}
		native.endRendering();
	}
	CommitGpuWrite(image);
	note("gpu");
	return true;
}

void TextureCache::RefreshImage(ImageId id) {
	FrameBreakdown::Timer tex_timer(FrameBreakdown::g_tex.refresh_ns, FrameBreakdown::TexOn());
	FrameBreakdown::TexAdd(FrameBreakdown::g_tex.refresh_calls);
	auto& image = m_slot_images[id];
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheRefresh, nullptr,
	    &image.info, 0, 0, 0, 0, m_scheduler);
	if (image.depth_id &&
	    (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	     m_slot_images[image.depth_id].info.samples != 1)) {
		PanelTraceCacheEvent(PanelTraceRefresh, "refresh", image, id, m_scheduler,
		    [&] {
		        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1011u), image, id);
		        hash = PanelTraceHash(hash, 1011u);
		        hash = PanelTraceHash(hash, static_cast<uint32_t>(image.info.metadata.compression));
		        return hash;
		    },
		    [&] {
		        char buf[512];
		        std::snprintf(buf, sizeof(buf), "outcome=%s cpu_definite=%u maybe=%u buffer=%u gpu=%u compression=%u",
		                      "skip_depth_stencil",
		                      image.IsDefinitelyCpuDirty() ? 1u : 0u,
		                      image.IsMaybeCpuDirty() ? 1u : 0u,
		                      image.IsBufferModified() ? 1u : 0u,
		                      image.IsGpuModified() ? 1u : 0u,
		                      static_cast<uint32_t>(image.info.metadata.compression));
		        return std::string(buf);
		    });
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		(void)image.ResolveMaybeCpuHash(image.HashGuestEdges());
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		PanelTraceCacheEvent(PanelTraceRefresh, "refresh", image, id, m_scheduler,
		    [&] {
		        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1012u), image, id);
		        hash = PanelTraceHash(hash, 1012u);
		        hash = PanelTraceHash(hash, static_cast<uint32_t>(image.info.metadata.compression));
		        return hash;
		    },
		    [&] {
		        char buf[512];
		        std::snprintf(buf, sizeof(buf), "outcome=%s cpu_definite=%u maybe=%u buffer=%u gpu=%u compression=%u",
		                      "skip_compressed",
		                      image.IsDefinitelyCpuDirty() ? 1u : 0u,
		                      image.IsMaybeCpuDirty() ? 1u : 0u,
		                      image.IsBufferModified() ? 1u : 0u,
		                      image.IsGpuModified() ? 1u : 0u,
		                      static_cast<uint32_t>(image.info.metadata.compression));
		        return std::string(buf);
		    });
		return;
	}
	if (!cpu_dirty) {
		PanelTraceCacheEvent(PanelTraceRefresh, "refresh", image, id, m_scheduler,
		    [&] {
		        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1013u), image, id);
		        hash = PanelTraceHash(hash, 1013u);
		        hash = PanelTraceHash(hash, static_cast<uint32_t>(image.info.metadata.compression));
		        return hash;
		    },
		    [&] {
		        char buf[512];
		        std::snprintf(buf, sizeof(buf), "outcome=%s cpu_definite=%u maybe=%u buffer=%u gpu=%u compression=%u",
		                      "skip_clean",
		                      image.IsDefinitelyCpuDirty() ? 1u : 0u,
		                      image.IsMaybeCpuDirty() ? 1u : 0u,
		                      image.IsBufferModified() ? 1u : 0u,
		                      image.IsGpuModified() ? 1u : 0u,
		                      static_cast<uint32_t>(image.info.metadata.compression));
		        return std::string(buf);
		    });
		return;
	}
	PanelTraceCacheEvent(PanelTraceRefresh, "refresh", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1014u), image, id);
	        hash = PanelTraceHash(hash, 1014u);
	        hash = PanelTraceHash(hash, static_cast<uint32_t>(image.info.metadata.compression));
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "outcome=%s cpu_definite=%u maybe=%u buffer=%u gpu=%u compression=%u",
	                      "upload",
	                      image.IsDefinitelyCpuDirty() ? 1u : 0u,
	                      image.IsMaybeCpuDirty() ? 1u : 0u,
	                      image.IsBufferModified() ? 1u : 0u,
	                      image.IsGpuModified() ? 1u : 0u,
	                      static_cast<uint32_t>(image.info.metadata.compression));
	        return std::string(buf);
	    });
	FrameBreakdown::TexAdd(FrameBreakdown::g_tex.uploads);
	InitializeImage(id);
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association {};
	for (const auto id: FindImagesInRegion(stencil.address, stencil.size, false)) {
		const auto owner = m_slot_images.try_get(id);
		if (owner != nullptr && owner->info.data == stencil &&
		    owner->info.extent == depth.info.extent) {
			association = id;
		}
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetDepthPitch(plane.extent.width, 1, 0) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
	}
	depth.stencil_associated = true;

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	return FindImageImpl(desc, exact_format, false);
}

ImageId TextureCache::FindImageSpeculative(ImageDesc& desc, bool exact_format) {
	return FindImageImpl(desc, exact_format, true);
}

ImageId TextureCache::FindImageImpl(ImageDesc& desc, bool exact_format, bool speculative) {
	auto& command = m_scheduler.Current();
	if (command.IsInvalid()) {
		EXIT("TextureCache: image lookup requires a valid command buffer\n");
	}
	// The image description of a remembered lookup was validated when it was remembered.
	ValidateImageViewDesc(desc);
	if (desc.info.data.Empty()) {
		ImageOps::Validate(desc.info);
		std::scoped_lock lock {m_lock};
		return GetNullImage(desc);
	}
	ValidateImageDesc(desc);
	EXIT_IF(desc.info.data.Empty());

	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId result {};
	{
		std::scoped_lock lock {m_lock};
		// Draws look up the same targets and textures over and over: remember lookups that found
		// an image with the same backing (no overlap resolution, no insertion) until the image set
		// changes.
		auto& exact = (*m_exact_lookups)[ExactLookupSlot(desc.info)];
		if (exact.valid && exact.exact_format == exact_format &&
		    desc.type != BindingType::VideoOut &&
		    std::memcmp(&exact.info, &desc.info, sizeof(ImageInfo)) == 0 &&
		    (exact.epoch == m_image_set_epoch ||
		     ImageEpochInRegionUnlocked(desc.info.data.address, desc.info.data.size) <=
		         exact.epoch)) {
			// No image of the range changed until now: the next lookup compares with now instead of
			// scanning the pages of the range again.
			exact.epoch              = m_image_set_epoch;
			auto& image              = m_slot_images[exact.id];
			image.tick_accessed_last = m_scheduler.CurrentTick();
			TouchImage(image);
			result = exact.id;
		}
	}
	if (result) {
		MaterializeColorClear(result, desc, metadata_base_layer);
		return result;
	}
	ImageOps::Validate(desc.info);
	{
		std::scoped_lock lock {m_lock};
		bool block_alias = false;

		// A color render target can alias a depth buffer's stencil plane (games write stencil via an
		// R8 color target). Stencil association records have no native image, so never hand one
		// out as a color target; a separate color image is created for that memory instead.
		const auto skip_candidate = [&](ImageId id) {
			return desc.type == BindingType::RenderTarget && m_slot_images[id].depth_id;
		};
		// Stencil descriptors name the associated plane; its depth owner supplies the native image
		// and the canonical guest tiling.
		const auto stencil_association = [&](const Image& image) {
			return (desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			       image.depth_id && image.info.data == desc.info.data &&
			       m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			       image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			       image.info.resources.levels >= desc.info.resources.levels &&
			       image.info.resources.layers >= desc.info.resources.layers &&
			       desc.info.bytes_per_block == 1 &&
			       desc.info.guest_format == Prospero::BufferFormat::k8UInt;
		};
		const bool stencil_shaped = (desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
		                            desc.info.bytes_per_block == 1 &&
		                            desc.info.guest_format == Prospero::BufferFormat::k8UInt;
		// Fast path: SameBacking requires an identical start address, so every image the region
		// scan below could select is in the address index. With exactly one match the scan
		// would pick that same image; skip walking every owner on the covered 1 MiB pages.
		// Stencil-shaped requests and block-compressed aliases at this address take the scan.
		if (const auto by_address = m_images_by_address.find(desc.info.data.address);
		    !stencil_shaped && by_address != m_images_by_address.end()) {
			uint32_t matches = 0;
			ImageId  match {};
			for (const auto id: by_address->second) {
				if (skip_candidate(id)) continue;
				const auto& image = m_slot_images[id];
				if (SameBacking(image.info, desc.info, exact_format)) {
					match = id;
					++matches;
				} else if (image.SafeToDownload() && BcAlias::Matches(desc.info, image.info)) {
					block_alias = true;
				}
			}
			if (matches == 1 && !block_alias) result = match;
		}
		FrameBreakdown::Add(result ? FrameBreakdown::g_counters.port_hint_hits
		                           : FrameBreakdown::g_counters.port_hint_misses);
		ImageIds candidates;
		if (!result) {
			block_alias = false;
			candidates  = FindImagesInRegion(desc.info.data.address, desc.info.data.size, false);
			for (const auto id: candidates) {
				if (skip_candidate(id)) continue;
				const auto& image = m_slot_images[id];
				if (stencil_association(image)) {
					result = id;
					break;
				}
				if (SameBacking(image.info, desc.info, exact_format)) {
					result = id;
				} else if (image.SafeToDownload() && BcAlias::Matches(desc.info, image.info)) {
					block_alias = true;
				}
			}
		}
		const bool same_backing = static_cast<bool>(result);

		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			for (const auto candidate: candidates) {
				if (skip_candidate(candidate)) {
					continue;
				}
				view_mip                = -1;
				view_layer              = -1;
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto  overlap =
				    ResolveOverlap(merged_info, desc.type, candidate, result, speculative);
				if (overlap.rejected) {
					return {};
				}
				if (overlap.image) {
					result     = overlap.image;
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto* owner = m_slot_images.try_get(candidate);
				if (candidate != result && owner != nullptr && owner->registered &&
				    !owner->IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner->info)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			if (exact_format && resolved.info.pixel_format != desc.info.pixel_format) {
				result = {};
			} else if (resolved.info.resources < desc.info.resources) {
				AliasFreeScope alias_free_scope {m_alias_free_in_progress};
				FreeImage(result);
				result = {};
			}
		}
		if (result && same_backing && desc.type != BindingType::VideoOut) {
			auto& exact = (*m_exact_lookups)[ExactLookupSlot(desc.info)];
			std::memcpy(&exact.info, &desc.info, sizeof(ImageInfo));
			exact.id           = result;
			exact.epoch        = m_image_set_epoch;
			exact.exact_format = exact_format;
			exact.valid        = true;
		}
		if (!result) {
			result         = InsertImage(desc.info);
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified();
			} else if (AliasWritebackEnabled()) {
				// Experiment: a fresh image must not stay uninitialized; upload guest memory.
				inserted.MarkBufferModified();
				AliasLogOnce(AliasAction::ForcedUpload, inserted.info.data.address,
				             inserted.info.data.size, vk::to_string(desc.info.pixel_format).c_str());
			} else if (desc.type == BindingType::Texture && DepthAliasLog::Enabled() &&
			           DepthAliasLog::Want(inserted.info.data.address, inserted.info.data.size) &&
			           DepthAliasLog::TakeLine()) {
				// DIAGNOSTIC (KYTY_DBG_DEPTH_ALIAS): sampled image created fresh, nothing to upload.
				std::printf("NHL27DEPTH: fresh_no_upload addr=0x%llx size=0x%llx fmt=%s extent=%ux%u "
				            "depth=%d\n",
				            static_cast<unsigned long long>(inserted.info.data.address),
				            static_cast<unsigned long long>(inserted.info.data.size),
				            vk::to_string(desc.info.pixel_format).c_str(),
				            desc.info.extent.width, desc.info.extent.height,
				            desc.info.IsDepth() ? 1 : 0);
			}
		}
		auto& image = m_slot_images[result];
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		image.tick_accessed_last = m_scheduler.CurrentTick();
		TouchImage(image);
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto& image = m_slot_images[result];
		const bool guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

ImageId TextureCache::FindImageHinted(ImageDesc& desc, bool exact_format, ImageId hint,
                                      bool& exact) {
	exact = false;
	const auto metadata_base_layer = desc.view_info.base_layer;
	const auto matches             = [&](const Image& image) {
		return image.registered && !(desc.type == BindingType::RenderTarget && image.depth_id) &&
		       SameBacking(image.info, desc.info, exact_format) &&
		       !(image.info.resources < desc.info.resources) &&
		       (!exact_format || image.info.pixel_format == desc.info.pixel_format);
	};
	if (hint && desc.type != BindingType::VideoOut && !desc.info.data.Empty() &&
	    !m_scheduler.Current().IsInvalid()) {
		bool hit = false;
		{
			std::scoped_lock lock {m_lock};
			if (auto* image = m_slot_images.try_get(hint); image != nullptr && matches(*image)) {
				image->tick_accessed_last = m_scheduler.CurrentTick();
				TouchImage(*image);
				hit = true;
			}
		}
		if (hit) {
			MaterializeColorClear(hint, desc, metadata_base_layer);
			exact = true;
			return hint;
		}
	}
	const auto base_level = desc.view_info.base_level;
	const auto id         = FindImage(desc, exact_format);
	{
		std::scoped_lock lock {m_lock};
		const auto* image = m_slot_images.try_get(id);
		exact = image != nullptr && desc.type != BindingType::VideoOut && !desc.info.data.Empty() &&
		        desc.view_info.base_level == base_level &&
		        desc.view_info.base_layer == metadata_base_layer && matches(*image);
	}
	return id;
}

void TextureCache::NoteImageUse(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	image.tick_accessed_last = m_scheduler.CurrentTick();
	TouchImage(image);
}

void TextureCache::UpdateImage(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	if (!GuestRange {address, size}.Valid()) {
		return {};
	}
	if (!AddressFilterHit(address)) {
		return {};
	}
	std::scoped_lock lock {m_lock};
	// Only images that start at `address` match. Texel buffer binds ask on every draw and nearly
	// always find none: one hash lookup instead of walking the pages of the range.
	if (!m_images_by_address.contains(address)) {
		return {};
	}
	ImageIds         matches;
	for (const auto id: FindImagesInRegion(address, size, false)) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr || owner->info.data.address != address) {
			continue;
		}
		if (ensure_valid && owner->depth_id) {
			owner = m_slot_images.try_get(owner->depth_id);
		}
		if (owner == nullptr || (ensure_valid && !owner->SafeToDownload())) {
			continue;
		}
		matches.push_back(id);
	}
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid) {
		const auto owner = m_slot_images.try_get(selected);
		if (owner != nullptr && owner->depth_id) {
			selected = owner->depth_id;
		}
	}
	return selected;
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	// #312 g62 draw-request poll, #313 id scan (see
	// experiments.h): g62 never re-enters FindTexture on its
	// own bind, so serve the draw TU's bounded witness
	// requests here, where m_lock is held and entry is proven
	// by g71/panel binds. One serve per entry, serve cap
	// 2048/session. #312's address+shape scan served 1-16
	// all found=0 while drawaudit named image_id 27:1, so
	// the scan now classifies EVERY slot image (pure
	// G62SlotCensus): id-match by slot_id equality first,
	// legacy address+shape second, found_via named, near-
	// miss census + id-row identity on the audit line
	// (cap 16 + <=2 transition lines). Then RefreshImage +
	// PanelContentHashMaybe at bind_draw reuse the g62
	// throttle/first-16/burst/mip0-copy machinery, with the
	// idmatch eligibility override inside. A still-zero g62
	// is definite: n_id=0 = 27:1 does not resolve in
	// m_slot_images at poll time; n_id=1 names the stored
	// row that differed; found=1 registered=0 = unusable
	// row; found+registered with no enqueue = the skip
	// chain inside PanelContentHashMaybe names it.
	{
		static uint64_t            g62_draw_served  = 0;
		static G62DrawpollAuditGate g62_draw_audit;
		static bool                g62_draw_serving = false;
		// Counter first (acquire), then packed id (acquire):
		// pairs with the draw TU's release publish before its
		// acq_rel request bump.
		const uint64_t g62_requests =
		    Common::Experiments::PanelTraceG62DrawRequests();
		const uint64_t g62_want_packed =
		    Common::Experiments::PanelTraceG62DrawImageId();
		if (!g62_draw_serving && PanelTraceEnabled() &&
		    Common::Experiments::PanelTraceG62DrawServeWanted(g62_requests,
		                                                      g62_draw_served)) {
			g62_draw_serving = true;
			++g62_draw_served;
			G62SlotCensus census;
			ImageId       id_found_id {};
			uint64_t      id_addr       = 0;
			uint32_t      id_width      = 0;
			uint32_t      id_height     = 0;
			uint32_t      id_guestfmt   = 0;
			uint32_t      id_pixfmt     = 0;
			int           id_fmtcode    = 0;
			uint64_t      id_size       = 0;
			uint32_t      id_state      = 0;
			bool          id_registered = false;
			bool          id_depth      = false;
			ImageId       legacy_found_id {};
			uint64_t      legacy_addr  = 0;
			uint32_t      legacy_state = 0;
			m_slot_images.ForEach([&](ImageId slot_id, const Image& slot_image) {
				const G62CensusRow row {
				    slot_id.index,
				    slot_id.generation,
				    slot_image.info.data.address,
				    slot_image.info.extent.width,
				    slot_image.info.extent.height,
				    slot_image.info.guest_format ==
				        Prospero::BufferFormat::k32_32UInt,
				    Common::Experiments::PanelTraceIsG62(
				        slot_image.info.data.address),
				    slot_image.registered && !slot_image.depth_id &&
				        !slot_image.info.data.Empty(),
				};
				const uint32_t flags = census.Offer(row, g62_want_packed);
				if ((flags & 1u) != 0) {
					id_found_id   = slot_id;
					id_addr       = slot_image.info.data.address;
					id_width      = slot_image.info.extent.width;
					id_height     = slot_image.info.extent.height;
					id_guestfmt   = static_cast<uint32_t>(
					    slot_image.info.guest_format);
					id_pixfmt = static_cast<uint32_t>(
					    slot_image.info.pixel_format);
					id_fmtcode =
					    PanelTraceFormatCode(slot_image.info.pixel_format);
					id_size       = slot_image.info.data.size;
					id_state      = PanelTraceStateBits(slot_image);
					id_registered = slot_image.registered;
					id_depth      = static_cast<bool>(slot_image.depth_id);
				}
				if ((flags & 2u) != 0) {
					legacy_found_id = slot_id;
					legacy_addr     = slot_image.info.data.address;
					legacy_state    = PanelTraceStateBits(slot_image);
				}
			});
			const bool     found = census.id_seen || census.legacy_seen;
			const ImageId  found_id =
			    census.id_seen ? id_found_id : legacy_found_id;
			const uint64_t found_addr =
			    census.id_seen ? id_addr : legacy_addr;
			const uint32_t found_state =
			    census.id_seen ? id_state : legacy_state;
			const bool found_registered =
			    census.id_seen ? census.id_usable : census.legacy_usable;
			const bool audit_regular =
			    g62_draw_audit.lines < G62DrawpollAuditGate::kCap;
			if (g62_draw_audit.Offer(found, census.n_id)) {
				std::printf(
				    "NHL27PANELTRACE: src=cache outfix338-drawpoll "
				    "served=%llu requests=%llu found=%u found_via=%s "
				    "addr=0x%llx image_id=%u:%u state=%u registered=%u "
				    "want_id=%u:%u n_slots=%llu n_id=%llu n_addr=%llu "
				    "n_shapefmt=%llu n_addrshape=%llu id_addr=0x%llx "
				    "id_extent=%ux%u id_guestfmt=%u id_pixfmt=%u "
				    "id_fmtcode=%d id_size=%llu id_state=%u "
				    "id_registered=%u id_depth=%u transition=%u\n",
				    static_cast<unsigned long long>(g62_draw_served),
				    static_cast<unsigned long long>(g62_requests),
				    found ? 1u : 0u,
				    G62FoundViaName(census.id_seen, census.legacy_seen),
				    static_cast<unsigned long long>(found_addr),
				    found_id.index, found_id.generation, found_state,
				    found_registered ? 1u : 0u,
				    Common::Experiments::PanelTraceG62DrawImageIdIndex(
				        g62_want_packed),
				    Common::Experiments::PanelTraceG62DrawImageIdGeneration(
				        g62_want_packed),
				    static_cast<unsigned long long>(census.n_slots),
				    static_cast<unsigned long long>(census.n_id),
				    static_cast<unsigned long long>(census.n_addr),
				    static_cast<unsigned long long>(census.n_shapefmt),
				    static_cast<unsigned long long>(census.n_addrshape),
				    static_cast<unsigned long long>(id_addr), id_width,
				    id_height, id_guestfmt, id_pixfmt, id_fmtcode,
				    static_cast<unsigned long long>(id_size), id_state,
				    id_registered ? 1u : 0u, id_depth ? 1u : 0u,
				    audit_regular ? 0u : 1u);
				std::fflush(stdout);
			}
			if (found && found_registered) {
				RefreshImage(found_id);
				PanelContentHashMaybe(found_id, PanelContentBindDraw);
			}
			g62_draw_serving = false;
		}
	}
	// #319 atlas/boardtex draw-request serves (same pattern as
	// g62 above): scan slot images for the exact published
	// image_id, RefreshImage, then PanelContentHashMaybe at
	// bind_draw where id-match + shape guards decide. One serve
	// per surface per entry, serve cap 2048/session each, audit
	// lines cap 16/surface so found=0 is named, never silent.
	{
		static uint64_t atlas_draw_served    = 0;
		static uint64_t boardtex_draw_served = 0;
		static uint64_t atlas_poll_lines     = 0;
		static uint64_t boardtex_poll_lines  = 0;
		static bool     outfix_serving     = false;
		if (!outfix_serving && PanelTraceEnabled()) {
			struct Serve {
				const char* surface;
				uint64_t    requests;
				uint64_t    want_packed;
				uint64_t*   served;
				uint64_t*   lines;
			};
			const Serve serves[2] = {
			    {"atlas",
			     Common::Experiments::PanelTraceAtlasDrawRequests(),
			     Common::Experiments::PanelTraceAtlasDrawImageId(),
			     &atlas_draw_served, &atlas_poll_lines},
			    {"boardtex",
			     Common::Experiments::PanelTraceBoardTexDrawRequests(),
			     Common::Experiments::PanelTraceBoardTexDrawImageId(),
			     &boardtex_draw_served, &boardtex_poll_lines},
			};
			for (const auto& serve: serves) {
				if (!Common::Experiments::PanelTraceG62DrawServeWanted(
				        serve.requests, *serve.served)) {
					continue;
				}
				outfix_serving = true;
				++*serve.served;
				ImageId  found_id {};
				uint64_t found_addr  = 0;
				uint32_t found_state = 0;
				bool     found       = false;
				bool     usable      = false;
				m_slot_images.ForEach(
				    [&](ImageId slot_id, const Image& slot_image) {
					    if (!found &&
					        Common::Experiments::
					                PanelTracePackG62DrawImageId(
					                    slot_id.index, slot_id.generation) ==
					            serve.want_packed &&
					        serve.want_packed != 0) {
						    found       = true;
						    found_id    = slot_id;
						    found_addr  = slot_image.info.data.address;
						    found_state = PanelTraceStateBits(slot_image);
						    usable      = slot_image.registered &&
						             !slot_image.depth_id &&
						             !slot_image.info.data.Empty();
					    }
				    });
				if (*serve.lines < 16) {
					++*serve.lines;
					std::printf(
					    "NHL27PANELTRACE: src=cache outfix338-drawpoll "
					    "surface=%s served=%llu requests=%llu found=%u "
					    "usable=%u addr=0x%llx image_id=%u:%u state=%u "
					    "want_id=%u:%u\n",
					    serve.surface,
					    static_cast<unsigned long long>(*serve.served),
					    static_cast<unsigned long long>(serve.requests),
					    found ? 1u : 0u, usable ? 1u : 0u,
					    static_cast<unsigned long long>(found_addr),
					    found_id.index, found_id.generation, found_state,
					    Common::Experiments::PanelTraceG62DrawImageIdIndex(
					        serve.want_packed),
					    Common::Experiments::
					        PanelTraceG62DrawImageIdGeneration(
					            serve.want_packed));
					std::fflush(stdout);
				}
				if (found && usable) {
					RefreshImage(found_id);
					PanelContentHashMaybe(found_id, PanelContentBindDraw);
				}
				outfix_serving = false;
			}
		}
	}
	auto& image = m_slot_images[id];
	TouchImage(image);
	PanelTraceCacheEvent(PanelTraceBindTex, "bind_tex", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1015u), image, id);
	        hash = PanelTraceHashDesc(hash, desc);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "bindtype=%u desc_extent=%ux%u desc_fmt=%s metakind_desc=%u viewfmt=%s base_level=%u level_count=%u base_layer=%u layer_count=%u viewtype=%u",
	                      static_cast<uint32_t>(desc.type),
	                      desc.info.extent.width,
	                      desc.info.extent.height,
	                      vk::to_string(desc.info.pixel_format).c_str(),
	                      static_cast<uint32_t>(desc.info.metadata.kind),
	                      vk::to_string(desc.view_info.format).c_str(),
	                      desc.view_info.base_level,
	                      desc.view_info.level_count,
	                      desc.view_info.base_layer,
	                      desc.view_info.layer_count,
	                      static_cast<uint32_t>(desc.view_info.type));
	        return std::string(buf);
	    }, PanelTraceIsFamily(desc.info));
	if (!image.info.data.Empty()) {
		if (!image.registered || image.depth_id || image.binding.needs_rebind) {
			EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
		}
	}
	if (desc.type == BindingType::Storage) {
		image.MarkGpuModified();
		Out332CacheCensus(
		    Common::Experiments::kPanelOut332CacheStorage,
		    nullptr, &image.info, desc.view_info.base_level,
		    desc.view_info.base_layer, 0, 0, m_scheduler);
	}
	if (!image.info.data.Empty()) {
		RefreshImage(id);
		if (image.info.HasStencil() &&
		    desc.info.data.address >= image.info.stencil.address &&
		    desc.info.data.End() <= image.info.stencil.End()) {
			for (const auto stencil_id:
			     FindImagesInRegion(image.info.stencil.address, image.info.stencil.size, false)) {
				const auto* stencil = m_slot_images.try_get(stencil_id);
				if (stencil != nullptr && stencil->depth_id == id &&
				    stencil->info.data == image.info.stencil) {
					RefreshImage(stencil_id);
					break;
				}
			}
		}
	}
	if (desc.type == BindingType::Texture) {
		// Composite-sample point: after RefreshImage, before the composite
		// draw is recorded; the download copy orders after compose, before sample.
		PanelContentHashMaybe(id, PanelContentBindTex);
		// #338 plate host readback (g173 4x4 only, bounded;
		// self-gates on KYTY_MAGENTA_PLATESUB exact "1").
		PlateHostReadbackMaybe(image, id, desc, m_buffer_cache,
		                       m_scheduler);
	} else if (desc.type == BindingType::Storage &&
	           ((image.info.guest_format == Prospero::BufferFormat::k16_16_16_16Float &&
	             image.info.extent.width == 128u && image.info.extent.height == 128u) ||
	            (image.info.guest_format == Prospero::BufferFormat::k32_32UInt &&
	             image.info.extent.width == 64u && image.info.extent.height == 4u))) {
		// #311 storage-bind point (g71/g62 shapes only; #310 g62
		// never texture-bound, g71 s2 is storage+texture). Cheap
		// pre-check above: non-shape storage binds pay only the
		// extent/format compares and never enter the probe. The
		// copy is recorded after RefreshImage and before
		// CommitGpuWrite/the writing draw is recorded, so it
		// witnesses PRE-WRITE content for that draw; first-16
		// unseen + episode burst still witness the content
		// classes, and the next bind sees the prior write.
		PanelContentHashMaybe(id, PanelContentBindStorage);
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			if (!image.info.data.Empty()) {
				CommitGpuWrite(image);
			}
			TrackImageDownload(id, image, true);
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	if (desc.type == BindingType::Storage && image.NeedsStorageShadow() &&
	    desc.view_info.level_count == 1 && vk::blockExtent(desc.view_info.format)[0] == 1 &&
	    vk::blockSize(desc.view_info.format) == image.info.bytes_per_block) {
		if (std::find(m_shadowed_images.begin(), m_shadowed_images.end(), id) ==
		    m_shadowed_images.end()) {
			m_shadowed_images.push_back(id);
			m_storage_shadows_pending.store(true, std::memory_order_release);
		}
		const auto shadow_view = image.PrepareShadowStorage(desc.view_info);
		PanelTraceCacheEvent(PanelTraceBindTex, "bind_tex_view", image, id, m_scheduler,
		    [&] {
		        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1016u), image, id);
		        hash = PanelTraceHashDesc(hash, desc);
		        hash = PanelTraceHash(hash, 1u);
		        return hash;
		    },
		    [&] {
		        char buf[512];
		        std::snprintf(buf, sizeof(buf), "view=0x%llx shadow=1 bindtype=%u desc_extent=%ux%u desc_fmt=%s metakind_desc=%u viewfmt=%s base_level=%u level_count=%u base_layer=%u layer_count=%u viewtype=%u",
		                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImageView>(shadow_view))),
		                      static_cast<uint32_t>(desc.type),
		                      desc.info.extent.width,
		                      desc.info.extent.height,
		                      vk::to_string(desc.info.pixel_format).c_str(),
		                      static_cast<uint32_t>(desc.info.metadata.kind),
		                      vk::to_string(desc.view_info.format).c_str(),
		                      desc.view_info.base_level,
		                      desc.view_info.level_count,
		                      desc.view_info.base_layer,
		                      desc.view_info.layer_count,
		                      static_cast<uint32_t>(desc.view_info.type));
		        return std::string(buf);
		    }, PanelTraceIsFamily(desc.info));
		return shadow_view;
	}
	const auto view = image.FindView(desc.view_info);
	PanelTraceCacheEvent(PanelTraceBindTex, "bind_tex_view", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1017u), image, id);
	        hash = PanelTraceHashDesc(hash, desc);
	        hash = PanelTraceHash(hash, 0u);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "view=0x%llx shadow=0 bindtype=%u desc_extent=%ux%u desc_fmt=%s metakind_desc=%u viewfmt=%s base_level=%u level_count=%u base_layer=%u layer_count=%u viewtype=%u",
	                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImageView>(view))),
	                      static_cast<uint32_t>(desc.type),
	                      desc.info.extent.width,
	                      desc.info.extent.height,
	                      vk::to_string(desc.info.pixel_format).c_str(),
	                      static_cast<uint32_t>(desc.info.metadata.kind),
	                      vk::to_string(desc.view_info.format).c_str(),
	                      desc.view_info.base_level,
	                      desc.view_info.level_count,
	                      desc.view_info.base_layer,
	                      desc.view_info.layer_count,
	                      static_cast<uint32_t>(desc.view_info.type));
	        return std::string(buf);
	    }, PanelTraceIsFamily(desc.info));
	return view;
}

void TextureCache::FlushStorageShadows() {
	// Most draws have no block-storage writes; avoid taking the cache lock for them.
	if (!m_storage_shadows_pending.load(std::memory_order_acquire)) return;
	std::scoped_lock lock {m_lock};
	for (const auto id: m_shadowed_images) {
		if (auto* image = m_slot_images.try_get(id); image != nullptr) {
			image->FlushShadowStorage();
		}
	}
	m_shadowed_images.clear();
	m_storage_shadows_pending.store(false, std::memory_order_release);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	if (desc.type != BindingType::RenderTarget) {
		EXIT("TextureCache: invalid color-target binding\n");
	}
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	PanelTraceCacheEvent(PanelTraceBindRt, "bind_rt", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1018u), image, id);
	        hash = PanelTraceHashDesc(hash, desc);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "bindtype=%u desc_extent=%ux%u desc_fmt=%s metakind_desc=%u viewfmt=%s base_level=%u level_count=%u base_layer=%u layer_count=%u viewtype=%u",
	                      static_cast<uint32_t>(desc.type),
	                      desc.info.extent.width,
	                      desc.info.extent.height,
	                      vk::to_string(desc.info.pixel_format).c_str(),
	                      static_cast<uint32_t>(desc.info.metadata.kind),
	                      vk::to_string(desc.view_info.format).c_str(),
	                      desc.view_info.base_level,
	                      desc.view_info.level_count,
	                      desc.view_info.base_layer,
	                      desc.view_info.layer_count,
	                      static_cast<uint32_t>(desc.view_info.type));
	        return std::string(buf);
	    }, PanelTraceIsFamily(desc.info));
	// Post-clear baseline point: before MarkGpuModified so SafeToDownload
	// reflects the true pre-bind state.
	PanelContentHashMaybe(id, PanelContentBindRt);
	image.MarkGpuModified();
	image.usage.render_target = true;
	RefreshImage(id);
	CommitGpuWrite(image);
	TrackImageDownload(id, image, false);
	const auto view = image.FindView(desc.view_info);
	PanelTraceCacheEvent(PanelTraceBindRt, "bind_rt_view", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1019u), image, id);
	        hash = PanelTraceHashDesc(hash, desc);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "view=0x%llx bindtype=%u desc_extent=%ux%u desc_fmt=%s metakind_desc=%u viewfmt=%s base_level=%u level_count=%u base_layer=%u layer_count=%u viewtype=%u",
	                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(static_cast<VkImageView>(view))),
	                      static_cast<uint32_t>(desc.type),
	                      desc.info.extent.width,
	                      desc.info.extent.height,
	                      vk::to_string(desc.info.pixel_format).c_str(),
	                      static_cast<uint32_t>(desc.info.metadata.kind),
	                      vk::to_string(desc.view_info.format).c_str(),
	                      desc.view_info.base_level,
	                      desc.view_info.level_count,
	                      desc.view_info.base_layer,
	                      desc.view_info.layer_count,
	                      static_cast<uint32_t>(desc.view_info.type));
	        return std::string(buf);
	    }, PanelTraceIsFamily(desc.info));
	return view;
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc, ImageId* stencil) {
	if (desc.type != BindingType::DepthTarget) {
		EXIT("TextureCache: invalid depth-target binding\n");
	}
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	image.MarkGpuModified();
	if (desc.info.HasStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                             static_cast<uint32_t>(offset / slice_size),
		                             desc.info.resources.layers};
	}
	image.info.stencil = desc.info.stencil;
	image.info.metadata = desc.info.metadata;
	if (desc.info.HasMetadata()) {
		const auto [metadata, inserted] = m_surface_metas.try_emplace(desc.info.metadata.range.address);
		if (inserted && image.info.htile_initial_clear) {
			metadata->second.clear_mask.set();
		}
		// Strict meta-clear rule: record the owner for GetMetaInfo/MetaCovered; no behaviour change.
		metadata->second.owner = id;
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	if (desc.info.HasStencil()) {
		const auto association = AssociateStencil(id, desc.info.stencil);
		RefreshImage(association);
		if (stencil != nullptr) {
			*stencil = association;
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::MarkGpuWritten(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheGpuMark, nullptr,
	    &image.info, 0, 0, 0, 0, m_scheduler);
	if (image.info.HasStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	if (image.IsCpuDirty()) {
		image.RefreshComplete();
	}
	image.MarkGpuModified();
}


// Strip overwrite witness (#330 outfix338): ClearImage /
// UploadImage into a strip guest address registered by the draw
// TU (witness on only; registry empty otherwise, hooks inert).
// Bounded by MagentaWitnessState clear cap; totals in the line.
static void MagentaWitnessClearLog(const char* kind, uint64_t addr,
                                   uint32_t width, uint32_t height,
                                   uint32_t guest_format, uint64_t extra) {
	namespace Exp = Common::Experiments;
	if (!Exp::MagentaStripKnown(addr)) {
		return;
	}
	static Exp::MagentaWitnessState wit;
	const bool upload = kind[0] == 'u';
	if (!wit.OfferClear(upload)) {
		return;
	}
	std::printf("NHL27MAGENTA witness-%s addr=0x%llx extent=%ux%u g%u "
	            "extra=0x%llx clears=%llu uploads=%llu suppressed=%llu\n",
	            kind, static_cast<unsigned long long>(addr), width, height,
	            guest_format, static_cast<unsigned long long>(extra),
	            static_cast<unsigned long long>(wit.clear_total),
	            static_cast<unsigned long long>(wit.upload_total),
	            static_cast<unsigned long long>(wit.suppressed));
	std::fflush(stdout);
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	std::scoped_lock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	for (const auto id: FindImagesInRegion(address, size, false)) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner->info.resources.levels, 0, owner->info.TransferLayers()};
		if (owner->depth_id && owner->info.data.address == address &&
		    owner->info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner->depth_id;
			candidate_subresources = owner->stencil_subresources;
			owner        = m_slot_images.try_get(candidate_id);
			if (owner == nullptr || owner->backing.image == nullptr || !owner->info.HasStencil()) {
				continue;
			}
		} else if (!owner->depth_id && owner->info.data.address == address &&
		           owner->info.data.size == size) {
			candidate = owner->info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
			                                  : vk::ImageAspectFlagBits::eColor;
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = candidate == vk::ImageAspectFlagBits::eStencil ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear, clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count,
	            subresources.base_layer, subresources.layer_count}, clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	auto& image = m_slot_images[id];
	MagentaWitnessClearLog(
	    "clear", image.info.data.address, image.info.extent.width,
	    image.info.extent.height,
	    static_cast<uint32_t>(image.info.guest_format),
	    static_cast<uint64_t>(range.baseArrayLayer) |
	        (static_cast<uint64_t>(range.layerCount) << 16u) |
	        (static_cast<uint64_t>(range.baseMipLevel) << 32u));
	Out332CacheCensus(
	    Common::Experiments::kPanelOut332CacheClear, nullptr,
	    &image.info, range.baseMipLevel, range.baseArrayLayer,
	    (clear.color.float32[0] == 0.0f &&
	     clear.color.float32[1] == 0.0f &&
	     clear.color.float32[2] == 0.0f &&
	     clear.color.float32[3] == 0.0f &&
	     clear.depthStencil.depth == 0.0f &&
	     clear.depthStencil.stencil == 0)
	        ? 0
	        : 1,
	    static_cast<uint64_t>(
	        static_cast<uint32_t>(range.aspectMask)) |
	        (static_cast<uint64_t>(range.levelCount) << 8u) |
	        (static_cast<uint64_t>(range.layerCount) << 16u),
	    m_scheduler);
	PanelTraceCacheEvent(PanelTraceClear, "clear_image", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1020u), image, id);
	        hash = PanelTraceHash(hash, static_cast<uint32_t>(format));
	        hash = PanelTraceHash(hash, static_cast<uint32_t>(range.aspectMask));
	        hash = PanelTraceHash(hash, range.baseMipLevel);
	        hash = PanelTraceHash(hash, range.levelCount);
	        hash = PanelTraceHash(hash, range.baseArrayLayer);
	        hash = PanelTraceHash(hash, range.layerCount);
	        uint32_t clear_bits = 0;
	        for (int i = 0; i < 4; i++) { std::memcpy(&clear_bits, &clear.color.float32[i], 4); hash = PanelTraceHash(hash, clear_bits); }
	        hash = PanelTraceHash(hash, clear.depthStencil.stencil);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "clearfmt=%s aspect=0x%x base_level=%u level_count=%u base_layer=%u layer_count=%u clear=%.6g,%.6g,%.6g,%.6g depth=%.6g stencil=%u",
	                      vk::to_string(format).c_str(),
	                      static_cast<uint32_t>(range.aspectMask),
	                      range.baseMipLevel,
	                      range.levelCount,
	                      range.baseArrayLayer,
	                      range.layerCount,
	                      clear.color.float32[0],
	                      clear.color.float32[1],
	                      clear.color.float32[2],
	                      clear.color.float32[3],
	                      clear.depthStencil.depth,
	                      clear.depthStencil.stencil);
	        return std::string(buf);
	    });
	// Pre-clear point: composed+sampled content, before the clear records.
	PanelContentHashMaybe(id, PanelContentPreClear);
	const auto aspects = image.info.IsDepth() ? ImageViewOps::DepthAspectMask(image.backing.format)
	                                          : vk::ImageAspectFlagBits::eColor;
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	// Transfer clears use the backing format; aliased clears must encode through their view.
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command.Handle());
		command.Handle().endRendering();
		CommitGpuWrite(image);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command.Handle());
	auto native_range = range;
	// Guest levels past the host chain alias its last (1x1) level.
	const auto host_levels    = image.backing.mip_levels;
	native_range.baseMipLevel = std::min(native_range.baseMipLevel, host_levels - 1);
	native_range.levelCount =
	    std::min(native_range.levelCount, host_levels - native_range.baseMipLevel);
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        vk::ImageLayout::eTransferDstOptimal,
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(image);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             CommandRecorder       command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid memory-invalidation range\n");
	}
	std::unique_lock lock {m_lock, std::defer_lock};
	{
		FrameBreakdown::FaultTimer lock_timer(FrameBreakdown::g_fault_cost.lock_ns);
		lock.lock();
	}
	InvalidateCpuAliases(address, size);
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.linear_slice_stride;
	const auto     transfer_bytes   = DepthAspectTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	EXIT_NOT_IMPLEMENTED(guest_slice > full_slice_size);
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled        = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (!CanDownload(image)) {
		EXIT("TextureCache: invalid image download\n");
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}
	buffer.last_write_tick = m_scheduler.CurrentTick();

	std::scoped_lock lock {m_texture_cache.m_lock};
	auto& image = m_texture_cache.m_slot_images[selected];
	// The GPU thread owns image retirement; CPU invalidation can dirty this image after lookup.
	if (!image.SafeToDownload()) {
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		// Array and volume slices are strided across the full mip chain.
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	return true;
}

bool TextureCache::DownloadImageMemory(ImageId id, bool tolerant_write) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	const auto range    = image.info.data;
	auto&      download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download);
	auto [mapped, offset] =
	    download.Map(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	if (mapped == nullptr) {
		EXIT("TextureCache: failed to map reusable download buffer\n");
	}
	download.Commit();
	if (!LibKernel::Memory::TryReadBacking(range.address, mapped, range.size)) {
		return false;
	}
	download.Flush(offset, range.size);
	PanelTraceCacheEvent(PanelTraceDownload, "download_enqueue", image, id, m_scheduler,
	    [&] {
	        uint64_t hash = PanelTraceHashImage(PanelTraceHash(0xcbf29ce484222325ull, 1021u), image, id);
	        hash = PanelTraceHash(hash, tolerant_write ? 1u : 0u);
	        return hash;
	    },
	    [&] {
	        char buf[512];
	        std::snprintf(buf, sizeof(buf), "tolerant=%u range=0x%llx:%llu",
	                      tolerant_write ? 1u : 0u,
	                      static_cast<unsigned long long>(range.address),
	                      static_cast<unsigned long long>(range.size));
	        return std::string(buf);
	    });

	DownloadImage(image, download, offset, range.size, image.info.resources.levels);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.Handle();
	barrier.offset              = offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	// Only what is still mapped by then (unmaps no longer wait for the publish).
	const auto unmap_sequence = m_scheduler.Context().UnmapSequence();
		const bool still          = image.download_still;
	const auto tick           = m_scheduler.CurrentTick();
	const auto recorded       = std::chrono::steady_clock::now();
	m_scheduler.DeferPriorityOperation([this, &download, range, mapped, offset, tolerant_write, unmap_sequence,
	                                    still, tick, recorded] {
		download.Invalidate(offset, range.size);
				uint64_t published = 0;
		uint32_t pieces = 0;
m_scheduler.Context().WriteUnlessUnmapped(
		    unmap_sequence, range.address, range.size, [&](uint64_t address, uint64_t bytes) {
			    const auto* data = static_cast<const uint8_t*>(mapped) + (address - range.address);
			published += bytes;
			pieces++;
			    if (tolerant_write) {
				    (void)LibKernel::Memory::TryWriteBacking(address, data, bytes);
			    } else {
				    LibKernel::Memory::WriteBacking(address, data, bytes);
			    }
		    });
		static std::atomic<uint32_t> lines {0};
		if (still && lines.fetch_add(1, std::memory_order_relaxed) < 200) {
			const std::chrono::duration<double, std::milli> wall =
			    std::chrono::steady_clock::now() - recorded;
			std::printf("NHL27RBPUBLISH: addr=0x%llx bytes=%llu size=%llu pieces=%u tick=%llu wall_ms=%.2f\n",
			            static_cast<unsigned long long>(range.address),
			            static_cast<unsigned long long>(published),
			            static_cast<unsigned long long>(range.size), pieces,
			            static_cast<unsigned long long>(tick), wall.count());
			std::fflush(stdout);
		}
	}, range.address, range.size);
	return true;
}


void TextureCache::ArmStillPublish(ImageId id) {
	std::scoped_lock lock {m_lock};
	// A memo hit skips FindRenderTarget, and the frame boundary may have cleared the enrolment.
	m_download_images.insert(id);
	m_still_pending.store(true, std::memory_order_relaxed);
}

bool TextureCache::PublishPendingStills() {
	std::scoped_lock lock {m_lock};
	m_still_pending.store(false, std::memory_order_relaxed);
	bool published = false;
	for (const auto id: m_download_images) {
		const auto owner = m_slot_images.try_get(id);
		if (owner != nullptr && owner->download_still && owner->registered &&
		    owner->IsGpuModified()) {
			const bool downloaded = DownloadImageMemory(id);
			m_rb_downloads++;
			if (downloaded) {
				published = true;
				m_rb_label++;
			}
		}
	}
	// The set stays: a later draw into the still needs the frame boundary's download too.
	return published;
}

void TextureCache::LogReadbackWindow() {
	static auto last = std::chrono::steady_clock::now();
	const auto  now  = std::chrono::steady_clock::now();
	if (now - last < std::chrono::seconds(5) || (m_rb_images.empty() && m_rb_downloads == 0)) {
		return;
	}
	last = now;
	std::string top;
	uint32_t    shown = 0;
	for (const auto& [key, binds]: m_rb_images) {
		if (shown++ < 8) {
			top += " " + vk::to_string(static_cast<vk::Format>(key >> 32)) + ":" +
			       std::to_string((key >> 16) & 0xffff) + "x" + std::to_string(key & 0xffff) + "=" +
			       std::to_string(binds);
		}
	}
	std::printf("NHL27RBENROL: flip=%llu rule=%u flag=%u downloads=%u label=%u drain_ms=%.1f sizes=%u%s\n",
	            static_cast<unsigned long long>(BufferCache::PerfFlipCount()), m_rb_rule, m_rb_flag,
	            m_rb_downloads, m_rb_label, static_cast<double>(m_rb_drain_ns) / 1e6,
	            static_cast<uint32_t>(m_rb_images.size()), top.c_str());
	std::fflush(stdout);
	m_rb_images.clear();
	m_rb_rule = m_rb_flag = m_rb_downloads = m_rb_label = 0;
	m_rb_drain_ns = 0;
}

void TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size) {
	// Images starting inside the written range change, and every written storage-buffer
	// bind asks: the start-address filter answers most without the lock and the page walk.
	if (!GuestRange {address, size}.Valid() || !AddressFilterHit(address)) {
		return;
	}
	std::scoped_lock lock {m_lock};
	const uint64_t end = address + size;
	for (const auto id: FindImagesInRegion(address, size, true)) {
		auto& image = m_slot_images[id];
		// A write can span images stored back to back (e.g. the planes of one buffer):
		// flag every image starting inside the range, not only the one at its start,
		// or the later images keep serving stale bytes. (shadPS4 #5599)
		if (image.info.data.address < address || image.info.data.address >= end) {
			continue;
		}
		if (image.IsGpuModified()) {
			image.ClearGpuModified();
		}
		image.MarkBufferModified();
	}
}

bool TextureCache::IsRegionGpuModified(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid()) {
		return false;
	}
	std::scoped_lock lock {m_lock};
	for (const auto id: FindImagesInRegion(address, size, false)) {
		const auto& image = m_slot_images[id];
		// PPSA17168: S_LOAD_DWORD reads shader data at an address overlapping an old
		// render target whose memory the CPU has reused. The cached image still retains
		// its earlier GPU-modified flag.
		if (!image.depth_id && image.IsGpuModified() && !image.IsDefinitelyCpuDirty()) {
			return true;
		}
	}
	return false;
}

void TextureCache::InvalidateCpuAliases(uint64_t address, uint64_t size) {
	const auto page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	for (const auto id: FindImagesInRegion(address, size, true)) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		if (owner->Overlaps(address, size)) {
			owner->MarkCpuDirty();
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner->info.data.address;
		const auto image_end   = owner->info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else {
			MarkAsMaybeDirty(id, *owner);
		}
	}
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	return found != m_surface_metas.end();
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	return found->second.clear_mask.test(slice);
}

bool TextureCache::ClearMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	found->second.clear_mask.set();
	return true;
}

bool TextureCache::GetMetaInfo(uint64_t address, uint64_t* size, uint32_t* layers, bool* owner_alive) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	const auto* owner = m_slot_images.try_get(found->second.owner);
	*owner_alive      = owner != nullptr && owner->registered;
	*size             = owner != nullptr ? owner->info.metadata.range.size : 0;
	*layers           = owner != nullptr ? owner->info.resources.layers : 0;
	return true;
}

bool TextureCache::MetaCovered(uint64_t address, uint64_t bytes) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	const auto* owner = m_slot_images.try_get(found->second.owner);
	if (owner == nullptr || !owner->registered) {
		return false;
	}
	return bytes >= owner->info.metadata.range.size / std::max<uint64_t>(owner->info.resources.layers, 1);
}

static bool MetaCoverRule() {
	static const bool cover = [] {
		const char* strict = std::getenv("KYTY_META_CLEAR_STRICT");
		const char* value  = std::getenv("KYTY_META_CLEAR_COVER");
		return (strict == nullptr || strict[0] != '0') && (value == nullptr || value[0] != '0');
	}();
	return cover;
}

bool TextureCache::ClearMetaCovered(uint64_t address, uint64_t bytes) {
	if (MetaCoverRule() && !MetaCovered(address, bytes)) {
		return false;
	}
	return ClearMeta(address);
}

void BufferCache::ClearFillMeta(uint64_t vaddr, uint64_t size) {
	(void)m_texture_cache.ClearMetaCovered(vaddr, size);
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	found->second.clear_mask.set(slice, is_clear);
	return true;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	return !FindImagesInRegion(address, size, false).empty();
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid unmap range\n");
	}
	std::scoped_lock lock {m_lock};
	for (auto metadata = m_surface_metas.begin(); metadata != m_surface_metas.end();) {
		const auto base = metadata->first;
		if (base >= address && base < address + size) {
			metadata = m_surface_metas.erase(metadata);
		} else {
			++metadata;
		}
	}
	auto images = FindImagesInRegion(address, size, false);
	for (const auto id: images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		FreeImage(id);
	}
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	const uint64_t   tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	BufferCache::PerfSetMemoryUsage(m_total_used_memory, m_trigger_gc_memory, 0);
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	const auto collect = [&](bool allow_aggressive) {
		bool           pressured  = m_total_used_memory >= m_pressure_gc_memory;
		bool           aggressive = allow_aggressive && m_total_used_memory >= m_critical_gc_memory;
		// The collector runs after every guest submission, about 16-30 times a frame: idle ages
		// are about 1 s, 10 frames and 5 frames, so images reused within a second are not freed
		// and recreated.
		const uint64_t age = std::min<uint64_t>(aggressive ? 80 : pressured ? 256 : 1024, tick);
		size_t         deletions = aggressive ? 40 : pressured ? 20 : 10;
		std::vector<ImageId> candidates;
		candidates.reserve(deletions);
		// Deleting depth recursively deletes its stencil association, so finish LRU traversal
		// first.
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) {
			candidates.push_back(id);
			return candidates.size() == deletions;
		});
		for (const auto id: candidates) {
			if (deletions == 0) {
				break;
			}
			--deletions;
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered) {
				continue;
			}
			// A skipped image is touched so it leaves the head of the LRU list: otherwise every pass
			// takes the same uncollectable candidates and never reaches the collectable ones behind
			// them, and video memory grows without bound.
			if (owner->depth_id) {
				// Freed with its depth owner.
				TouchImage(*owner);
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			if (owner->IsGpuModified()) {
				const bool safe = owner->SafeToDownload();
				// Tiled downloads are costly: only under critical pressure.
				if (safe && owner->info.IsTiled() && !aggressive) {
					TouchImage(*owner);
					continue;
				}
				if (safe && !pressured) {
					TouchImage(*owner);
					continue;
				}
				if (safe && !DownloadImageMemory(id)) {
					TouchImage(*owner);
					continue;
				}
			}
			BufferCache::PerfCount(BufferCache::PerfEvent::ImageGcFree);
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (m_total_used_memory < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (m_total_used_memory < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		}
	};
	collect(false);
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(true);
	}
}

void TextureCache::ProcessDownloadImages() {
	if (!m_readback_linear_images && !m_readback_tiled_images) {
		return;
	}
	std::scoped_lock lock {m_lock};
	for (const auto id: m_download_images) {
		const auto owner = m_slot_images.try_get(id);
		if (owner != nullptr && owner->registered && owner->IsGpuModified()) {
			(void)DownloadImageMemory(id);
			m_rb_downloads++;
		}
	}
	m_download_images.clear();
	LogReadbackWindow();
}

} // namespace Libs::Graphics
