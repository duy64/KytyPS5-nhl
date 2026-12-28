#include "graphics/host_gpu/renderer/renderDraw.h"
#include "graphics/host_gpu/renderer/bindEpoch.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/experiments.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/spscQueue.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/depthAliasLog.h"
#include "graphics/host_gpu/renderer/frameBreakdown.h"
#include "graphics/host_gpu/renderer/frameDump.h"
#include <chrono>
#include <fmt/format.h>
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/nativeIndirect.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace Libs::Graphics {

std::pair<int32_t, uint32_t> ResolveDrawOffsets(uint32_t index_offset,
	                                           const ShaderVertexInputInfo& vs_input_info) {
	auto     vertex_offset   = static_cast<int32_t>(index_offset);
	uint32_t instance_offset = 0;
	if (!vs_input_info.fetch_embedded) {
		return {vertex_offset, instance_offset};
	}

	EXIT_IF(!vs_input_info.stage);
	const auto& program   = *vs_input_info.stage.program;
	const auto& resources = *vs_input_info.stage.resources;
	if (index_offset == 0 &&
	    program.info.vertex_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.vertex_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			vertex_offset = static_cast<int32_t>(resources.user_data[index]);
		}
	}
	if (program.info.instance_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.instance_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			instance_offset = resources.user_data[index];
		}
	}

	return {vertex_offset, instance_offset};
}

static std::atomic<uint32_t> g_draw_state_log_count   = 0;
static std::atomic<uint32_t> g_draw_input_log_count   = 0;
static std::atomic<uint32_t> g_mrt_state_log_count    = 0;

static std::atomic<uint32_t> g_framebuffer_skip_log_count = 0;

static float ConvertPolygonOffsetConstantFactor(float guest_factor, const HW::PolyOffset& offset,
                                                vk::Format host_depth_format) {
	if (offset.db_is_float_fmt) {
		return guest_factor;
	}

	int host_depth_bits = 0;
	switch (host_depth_format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: host_depth_bits = 16; break;
		case vk::Format::eD24UnormS8Uint: host_depth_bits = 24; break;
		default:
			// A fixed-point guest bias cannot be represented exactly by a floating-point host
			// attachment without VK_EXT_depth_bias_control.
			return guest_factor;
	}
	return std::ldexp(guest_factor, host_depth_bits + offset.neg_num_db_bits);
}

static const char* RenderColorTypeName(const RenderColorInfo& color) {
	return color.image_id ? "RenderTexture" : "NoColorOutput";
}

static void LogFramebufferSkip(const char* draw_name, const RenderColorInfo& color,
                               const RenderDepthInfo& depth, const CommandBuffer& buffer,
                               uint32_t index_count, uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	auto log_id = g_framebuffer_skip_log_count.fetch_add(1, std::memory_order_relaxed);
	if (log_id >= 128) {
		return;
	}

	LOGF(
	    "DrawFramebufferSkip[%u]: %s color=%s color_addr=0x%010" PRIx64 " color_size=0x%016" PRIx64
	    " color_image=%s depth_format=%s depth_image=%s depth_vaddr_num=%d target_mask=0x%08" PRIx32
	    " prim=%u index_count=%u flags=0x%08" PRIx32 "\n",
	    log_id, draw_name, RenderColorTypeName(color), color.desc.info.data.address,
	    color.desc.info.data.size, color.image_id ? "yes" : "no",
	    vk::to_string(depth.desc.view_info.format).c_str(), depth.image_id ? "yes" : "no",
	    static_cast<int>(!depth.desc.info.data.Empty()) +
	        static_cast<int>(depth.desc.info.HasStencil()),
	    ctx.GetRenderTargetMask(), static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags);
}

static void LogMrtState(const char* draw_name, const CommandBuffer& buffer,
                        const ShaderPixelInputInfo& ps_input_info) {
	const auto& ctx            = buffer.GetRegisters();
	const auto& sh_regs        = ctx.GetShaderRegisters();
	const auto  rt_mask        = ctx.GetRenderTargetMask();
	const auto  cb_shader_mask = sh_regs.m_cbShaderMask;
	const auto& bc0            = ctx.GetBlendControl(0);

	auto log_id = g_mrt_state_log_count.fetch_add(1);
	if (log_id >= 32) {
		return;
	}

	LOGF("MrtState[%u]: %s rt_mask=0x%08" PRIx32 " cb_shader_mask=0x%08" PRIx32
	     " blend0=%s src=%u dst=%u alpha_src=%u alpha_dst=%u sep_alpha=%s\n",
	     log_id, draw_name, rt_mask, cb_shader_mask, bc0.enable ? "true" : "false",
	     bc0.color_srcblend, bc0.color_destblend, bc0.alpha_srcblend, bc0.alpha_destblend,
	     bc0.separate_alpha_blend ? "true" : "false");

	for (uint32_t i = 0; i < 8; i++) {
		const auto& rt  = ctx.GetRenderTarget(i);
		const auto& bc  = ctx.GetBlendControl(i);
		const auto  ctm = (rt_mask >> (i * 4u)) & 0x0fu;
		const auto  csm = (cb_shader_mask >> (i * 4u)) & 0x0fu;

		if (rt.base.addr == 0 && ps_input_info.target_output_mode[i] == 0 && ctm == 0 && csm == 0 &&
		    !bc.enable) {
			continue;
		}

		LOGF("MrtState[%u]: slot=%u addr=0x%010" PRIx64
		     " target_mask=0x%x shader_mask=0x%x out_mode=%u"
		     " fmt=0x%08" PRIx32 " nfmt=0x%08" PRIx32 " order=0x%08" PRIx32
		     " width=%u height=%u tile=%u"
		     " blend=%s src=%u dst=%u alpha_src=%u alpha_dst=%u\n",
		     log_id, i, rt.base.addr, ctm, csm, ps_input_info.target_output_mode[i],
		     static_cast<uint32_t>(rt.info.format), static_cast<uint32_t>(rt.info.channel_type),
		     static_cast<uint32_t>(rt.info.channel_order), rt.attrib2.width + 1,
		     rt.attrib2.height + 1, static_cast<uint32_t>(rt.attrib3.tile_mode),
		     bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.alpha_srcblend,
		     bc.alpha_destblend);
	}
}

static void LogDrawTargetState(const char* draw_name, const RenderColorInfo& color,
                               const RenderDepthInfo& depth, const CommandBuffer& buffer,
                               const ShaderPixelInputInfo& ps_input_info, uint32_t index_count,
                               uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!color.image_id) {
		return;
	}

	auto log_id = g_draw_state_log_count.fetch_add(1);
	if (log_id >= 192) {
		return;
	}

	const auto& cc             = ctx.GetColorControl();
	const auto& bc             = ctx.GetBlendControl(color.target_slot);
	const auto& dc             = ctx.GetDepthControl();
	const auto& vp             = ctx.GetScreenViewport();
	const auto& vp0            = vp.viewports[0];
	const auto& ps_resources   = ps_input_info.stage.program->info;
	const auto  sampled_images = std::count_if(
	    ps_resources.images.begin(), ps_resources.images.end(), [](const auto& image) {
		    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
	    });

	const auto extent = color.Extent();
	const auto sc     = calc_final_scissor(vp, ctx.GetScanModeControl(), extent, 0);

	LOGF(
	    "DrawTargetState[%u]: frame=%d %s target=%s addr=0x%010" PRIx64
	    " extent=%ux%u prim=%u index_count=%u flags=0x%08" PRIx32 " color_mask=0x%08" PRIx32
	    " cc_mode=%u cc_op=0x%02x"
	    " blend=%s src=%u dst=%u comb=%u ps_tex=%d sampled=%d storage=%d ps_kill=%s target_mode0=%u"
	    " depth_test=%s depth_write=%s depth_func=%u depth_clear=%s viewport=(%.1f,%.1f %.1fx%.1f) "
	    "scissor=(%d,%d)-(%d,%d)\n",
	    log_id, buffer.GetContext().GetGpu().GetFrameNum(), draw_name, RenderColorTypeName(color),
	    color.desc.info.data.address, extent.width, extent.height,
	    static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags, ctx.GetRenderTargetMask(),
	    cc.mode, cc.op,
	    bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.color_comb_fcn,
	    static_cast<int>(ps_resources.images.size()), static_cast<int>(sampled_images),
	    static_cast<int>(ps_resources.images.size() - sampled_images),
	    ps_input_info.ps_pixel_kill_enable ? "true" : "false", ps_input_info.target_output_mode[0],
	    dc.z_enable ? "true" : "false", dc.z_write_enable ? "true" : "false", dc.zfunc,
	    depth.depth_clear_enable ? "true" : "false", vp0.xoffset - vp0.xscale,
	    vp0.yoffset - vp0.yscale, vp0.xscale * 2.0f, vp0.yscale * 2.0f, sc.left, sc.top, sc.right,
	    sc.bottom);

	LogMrtState(draw_name, buffer, ps_input_info);
}

// KYTY_PANELTRACE draw side (panel lifecycle probe branch D + composite300 + board301,
// log-only, default on, KYTY_PANELTRACE=0 kills it): #297 proved the crest
// is drawn into the board panel with good state yet slots render blank
// (81 defective / 0 clean after #299), and #299 branch 4 acquitted the
// panel lifecycle at state level -- but panel_tex=0 on all 8546 #299 draw
// lines because this hook only logged draws INTO panel-family targets.
// The final composite that samples the board panel into the main RT
// (1708x960) was never logged, and dedup left steady-state ordering
// unproven. #300: a draw is wanted when any colour target is panel-family
// (compose, class draw, as #299) OR any bound pixel texture is
// panel-family regardless of target; a non-panel target with a panel
// texture bound logs as class composite with its own dedup budget, so
// compose churn cannot starve composite states. board_tex flags an exact
// 1024x512 R8G8B8A8 binding (the board panel). Sampler state: there is no
// sampler in TextureBinding/desc (descriptors.h: image_id, image_view,
// desc{info,view_info,type}, layout, mip_views); PreparedBindings carries
// stage-level samplers (vector<vk::Sampler>) and last_samplers (raw S#
// descriptor words), so the line logs sampler count + handles and a hash
// of the raw S# words -- stage-level, not paired to a texture slot.
// #301 (after #300 r1: composite cap hit by scene churn, board_tex
// 530/20000 pre-cap, ring windows tick-disjoint): non-panel target with
// the exact board panel bound logs as class board_composite with its own
// budget (distinct 20000/class 30000/repeat 3000); non-board panel-tex
// composite is small-quad only (index_count <= 3000) under a low cap
// (distinct 2000/class 3000/repeat 500), so >1000-vertex scene draws
// are excluded by construction; panel-target compose unchanged.
// Ordering ring: board-class compose (board target) and composite
// (board_tex bound) pushes, no dedup; dumps are generation-synchronized
// (see pure core): this TU counts board_tex composite occurrences, at
// milestones 1/64/512/4096/32768/262144 requests a dump via the shared
// experiments.h counter and dumps its ring immediately, the cache TU
// dumps after its next board push. Cap 8 dumps/TU. Predicate first: PanelTraceDrawWanted scans target and
// bound-texture extents/formats before the tick is read. Hash excludes
// tick/seq/push dwords/index_count/view handles (churn; still logged).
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

static int PanelTraceDrawFormatCode(vk::Format format) {
	switch (format) {
		case vk::Format::eR8G8B8A8Unorm: return 1;
		case vk::Format::eR8G8B8A8Srgb: return 2;
		default: return 0;
	}
}

static bool PanelTraceDrawTexFamily(const TextureBinding& binding) {
	const auto& info = binding.desc.info;
	return binding.image_id &&
	       PanelTraceFamily(PanelTraceDrawFormatCode(info.pixel_format), info.extent.width,
	                        info.extent.height);
}

// Wanted: panel-family target (compose) OR panel-family bound texture
// (composite sample), regardless of target extent -- the main RT
// 1708x960 composite is exactly the surface #299 missed.
static bool PanelTraceDrawWanted(std::span<const RenderColorInfo> colors,
                                 const PreparedBindings*         pixel) {
	for (const auto& color: colors) {
		const auto& info = color.desc.info;
		if (PanelTraceFamily(PanelTraceDrawFormatCode(info.pixel_format), info.extent.width,
		                     info.extent.height)) {
			return true;
		}
	}
	if (pixel != nullptr) {
		for (const auto& binding: pixel->images) {
			if (PanelTraceDrawTexFamily(binding)) {
				return true;
			}
		}
		for (const auto& binding: pixel->table_images) {
			if (PanelTraceDrawTexFamily(binding)) {
				return true;
			}
		}
	}
	return false;
}

// Exact board panel bound in any pixel binding (#301 qualifier scan:
// board composite is exempt from the small-quad gate, scene composite
// is not, so this runs before the texture gather).
static bool PanelTraceDrawBoardTexBound(const PreparedBindings* pixel) {
	if (pixel == nullptr) {
		return false;
	}
	const auto board = [](const TextureBinding& binding) {
		const auto& info = binding.desc.info;
		return binding.image_id &&
		       PanelTraceBoardClass(PanelTraceDrawFormatCode(info.pixel_format),
		                            info.extent.width, info.extent.height);
	};
	for (const auto& binding: pixel->images) {
		if (board(binding)) {
			return true;
		}
	}
	for (const auto& binding: pixel->table_images) {
		if (board(binding)) {
			return true;
		}
	}
	return false;
}

static void LogPanelTraceDraw(const CommandBuffer& buffer, uint32_t index_count,
                              uint32_t instance_count, const PreparedBindings* pixel,
                              std::span<const RenderColorInfo> colors, uint64_t tick,
                              uint64_t ps_hash) {
	if (!PanelTraceDrawWanted(colors, pixel) ||
	    !Common::Experiments::Enabled(Common::Experiments::PanelTraceProbe)) {
		return;
	}
	// Small-quad qualifier (#301), before the texture gather: a draw with
	// no panel-family target and no exact board panel bound can only log
	// as scene composite, which requires index_count <= 3000. Scene draws
	// (>1000 vertices, 18712/20000 of #300's composite lines) leave here.
	if (!PanelTraceSmallQuad(index_count)) {
		bool rt_panel_any = false;
		for (const auto& color: colors) {
			const auto& info = color.desc.info;
			rt_panel_any = rt_panel_any ||
			               PanelTraceFamily(PanelTraceDrawFormatCode(info.pixel_format),
			                                info.extent.width, info.extent.height);
		}
		if (!rt_panel_any && !PanelTraceDrawBoardTexBound(pixel)) {
			return;
		}
	}
	const auto& ctx = buffer.GetRegisters();
	const auto& svp = ctx.GetScreenViewport();
	const auto& vp  = svp.viewports[0];

	// Relevant bound textures, gathered once per draw: Bc3 (crest family)
	// and panel-family (sample-of-panel). Hash covers every relevant
	// binding incl view base_level/base_layer; the printed list caps at
	// 6 entries with a tex_more count.
	struct TexEntry {
		uint64_t addr;
		uint32_t width;
		uint32_t height;
		uint32_t guest_fmt;
		uint32_t levels;
		int64_t  slot;
		int64_t  table;
		uint64_t view;
		uint32_t id_index;
		uint32_t id_generation;
		bool     panel;
		bool     board;
		bool     companion;
		bool     g177;
		bool     g71;
		bool     g62;
		bool     atlas;
		bool     boardtex;
		uint32_t base_level;
		uint32_t level_count;
		uint32_t base_layer;
		uint32_t layer_count;
		uint32_t view_fmt;
		uint32_t desc_type;
		uint32_t layout;
		uint32_t pix_fmt;
	};
	std::array<TexEntry, 24> tex_entries {};
	size_t                   tex_count  = 0;
	size_t                   tex_more   = 0;
	uint64_t                 tex_hash   = 0xcbf29ce484222325ull;
	bool                     crest_flag = false;
	bool                     panel_tex  = false;
	bool                     board_tex  = false;
	uint64_t                 board_tex_addr = 0;
	if (pixel != nullptr) {
		const auto consider = [&](const TextureBinding& binding, int64_t slot, int64_t table) {
			const auto& info    = binding.desc.info;
			const int   fmt     = PanelTraceDrawFormatCode(info.pixel_format);
			const bool  bc3     = info.guest_format == Prospero::BufferFormat::kBc3UNorm ||
			                  info.guest_format == Prospero::BufferFormat::kBc3Srgb;
			const bool  panel   = PanelTraceFamily(fmt, info.extent.width, info.extent.height);
			const bool  board   = PanelTraceBoardClass(fmt, info.extent.width,
			                                            info.extent.height);
			// #305 companion candidate: guest BC3 exactly 1024x1024
			// (sampled board_composite companion; registration below
			// additionally requires board co-binding).
			const bool  companion = bc3 && info.extent.width == 1024u &&
			                        info.extent.height == 1024u;
			// #308 g177 candidate: guest BC5 (fmt 177) exactly
			// 1024x1024 at slot 0 (census board_composite s0);
			// registration below additionally requires board
			// co-binding, a non-panel RT and the census pshash.
			const bool  g177 = Common::Experiments::PanelTraceG177Candidate(
			    static_cast<uint32_t>(info.guest_format), info.extent.width,
			    info.extent.height, slot);
			// #310 g71/g62 candidates: guest fmt 71 128x128 slots 2+9,
			// guest fmt 62 64x4 slot 1 (census board_composite);
			// registration below additionally requires board
			// co-binding, a non-panel RT and the census pshash.
			const bool  g71 = Common::Experiments::PanelTraceG71Candidate(
			    static_cast<uint32_t>(info.guest_format), info.extent.width,
			    info.extent.height, slot);
			const bool  g62 = Common::Experiments::PanelTraceG62Candidate(
			    static_cast<uint32_t>(info.guest_format), info.extent.width,
			    info.extent.height, slot);
			// #319 atlas/boardtex candidates: s5 g174 1024x1024,
			// s6 g56 1024x512 (census board_composite, #318 decode).
			const bool  atlas = Common::Experiments::PanelTraceAtlasCandidate(
			    static_cast<uint32_t>(info.guest_format), info.extent.width,
			    info.extent.height, slot);
			const bool  boardtex =
			    Common::Experiments::PanelTraceBoardTexCandidate(
			        static_cast<uint32_t>(info.guest_format), info.extent.width,
			        info.extent.height, slot);
			if (!bc3 && !panel && !g177 && !g71 && !g62) {
				return;
			}
			if (bc3 && info.extent.width == 512u && info.extent.height == 512u &&
			    info.resources.levels == 1u) {
				crest_flag = true;
			}
			panel_tex = panel_tex || panel;
			if (board && !board_tex) {
				board_tex_addr = info.data.address;
			}
			board_tex = board_tex || board;
			const auto& view_info = binding.desc.view_info;
			tex_hash  = PanelTraceHash(tex_hash, info.data.address);
			tex_hash  = PanelTraceHash(tex_hash, info.data.size);
			tex_hash  = PanelTraceHash(tex_hash, info.extent.width);
			tex_hash  = PanelTraceHash(tex_hash, info.extent.height);
			tex_hash  = PanelTraceHash(tex_hash, static_cast<uint32_t>(info.guest_format));
			tex_hash  = PanelTraceHash(tex_hash, static_cast<uint32_t>(info.pixel_format));
			tex_hash  = PanelTraceHash(tex_hash, info.resources.levels);
			tex_hash  = PanelTraceHash(tex_hash, static_cast<uint64_t>(slot + 2));
			tex_hash  = PanelTraceHash(tex_hash, static_cast<uint64_t>(table + 2));
			tex_hash  = PanelTraceHash(tex_hash, binding.image_id.index);
			tex_hash  = PanelTraceHash(tex_hash, binding.image_id.generation);
			tex_hash  = PanelTraceHash(tex_hash, panel ? 1u : 0u);
			tex_hash  = PanelTraceHash(tex_hash, board ? 1u : 0u);
			tex_hash  = PanelTraceHash(tex_hash, g177 ? 1u : 0u);
			tex_hash  = PanelTraceHash(tex_hash, g71 ? 1u : 0u);
			tex_hash  = PanelTraceHash(tex_hash, g62 ? 1u : 0u);
			tex_hash  = PanelTraceHash(tex_hash, atlas ? 1u : 0u);
			tex_hash  = PanelTraceHash(tex_hash, boardtex ? 1u : 0u);
			tex_hash  = PanelTraceHash(tex_hash, view_info.base_level);
			tex_hash  = PanelTraceHash(tex_hash, view_info.level_count);
			tex_hash  = PanelTraceHash(tex_hash, view_info.base_layer);
			tex_hash  = PanelTraceHash(tex_hash, view_info.layer_count);
			tex_hash  = PanelTraceHash(tex_hash, static_cast<uint32_t>(view_info.format));
			tex_hash  = PanelTraceHash(tex_hash, static_cast<uint32_t>(binding.desc.type));
			tex_hash  = PanelTraceHash(tex_hash, static_cast<uint32_t>(binding.layout));
			if (tex_count < tex_entries.size()) {
				tex_entries[tex_count++] = {
				    info.data.address,
				    info.extent.width,
				    info.extent.height,
				    static_cast<uint32_t>(info.guest_format),
				    info.resources.levels,
				    slot,
				    table,
				    static_cast<uint64_t>(
				        reinterpret_cast<uintptr_t>(static_cast<VkImageView>(binding.image_view))),
				    binding.image_id.index,
				    binding.image_id.generation,
				    panel,
				    board,
				    companion,
				    g177,
				    g71,
				    g62,
				    atlas,
				    boardtex,
				    view_info.base_level,
				    view_info.level_count,
				    view_info.base_layer,
				    view_info.layer_count,
				    static_cast<uint32_t>(view_info.format),
				    static_cast<uint32_t>(binding.desc.type),
				    static_cast<uint32_t>(binding.layout),
				    static_cast<uint32_t>(info.pixel_format),
				};
			} else {
				++tex_more;
			}
		};
		for (size_t i = 0; i < pixel->images.size(); i++) {
			if (pixel->images[i].image_id) {
				consider(pixel->images[i], static_cast<int64_t>(i), -1);
			}
		}
		for (size_t k = 0; k < pixel->table_images.size(); k++) {
			if (pixel->table_images[k].image_id) {
				consider(pixel->table_images[k], -1,
				         k < pixel->table_roots.size()
				             ? static_cast<int64_t>(pixel->table_roots[k])
				             : -1);
			}
		}
	}

	// Stage-level sampler state (no per-binding sampler exists): count +
	// handles + hash of the raw S# descriptor words in last_samplers.
	uint64_t sampler_hash     = 0xcbf29ce484222325ull;
	uint64_t sampler_raw_hash = 0xcbf29ce484222325ull;
	size_t   sampler_count    = 0;
	if (pixel != nullptr) {
		sampler_count = pixel->samplers.size();
		for (const auto sampler: pixel->samplers) {
			sampler_hash = PanelTraceHash(
			    sampler_hash,
			    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(static_cast<VkSampler>(sampler))));
		}
		sampler_raw_hash = PanelTraceHash(sampler_raw_hash, pixel->last_samplers.size());
		for (const auto& value: pixel->last_samplers) {
			sampler_raw_hash = PanelTraceHash(sampler_raw_hash, value.dword_count);
			for (uint32_t d = 0; d < value.dword_count; d++) {
				sampler_raw_hash = PanelTraceHash(sampler_raw_hash, value.dwords[d]);
			}
		}
	}

	static std::mutex      mutex;
	static PanelTraceDedup dedup;
	static PanelTraceRing  ring;
	static uint64_t        board_composite_occ = 0;
	static uint64_t        ring_last_gen       = 0;
	std::lock_guard        lock {mutex};

	// Ordering ring (#300/#301), pushed before any dedup decision, once
	// per draw: composite (board panel sampled) before compose (board
	// panel written) when a draw does both -- sampling reads the pre-draw
	// content. aux = crest flag in bit 32 | low 32 bits of pshash. Dumps
	// are generation-synchronized (#301): board-composite milestones
	// below request a dump and print this ring immediately; the cache TU
	// prints its ring after its next board push. Header carries gen +
	// trigger tick + this ring's last tick.
	const auto ring_dump = [&](uint64_t generation, uint64_t trigger_tick) {
		const uint64_t count = ring.SnapshotCount();
		std::printf("NHL27PANELTRACE: src=draw ring-dump dump=%llu gen=%llu "
		            "trigger_tick=%llu last_tick=%llu pushes=%llu count=%llu\n",
		            static_cast<unsigned long long>(ring.dumps),
		            static_cast<unsigned long long>(generation),
		            static_cast<unsigned long long>(trigger_tick),
		            static_cast<unsigned long long>(ring.last_tick),
		            static_cast<unsigned long long>(ring.pushes),
		            static_cast<unsigned long long>(count));
		for (uint64_t i = 0; i < count; i++) {
			const auto& entry = ring.At(i);
			std::printf("NHL27PANELTRACE: src=draw ring dump=%llu i=%llu tick=%llu kind=%s "
			            "addr=0x%llx aux=0x%llx\n",
			            static_cast<unsigned long long>(ring.dumps),
			            static_cast<unsigned long long>(i),
			            static_cast<unsigned long long>(entry.tick),
			            PanelTraceRingKindName(entry.kind),
			            static_cast<unsigned long long>(entry.addr),
			            static_cast<unsigned long long>(entry.aux));
		}
		std::fflush(stdout);
	};
	const uint64_t ring_aux = (crest_flag ? (uint64_t {1} << 32u) : 0) |
	                          static_cast<uint32_t>(ps_hash);
	if (board_tex) {
		ring.Push(tick, PanelTraceRingComposite, board_tex_addr, ring_aux);
	}
	bool has_nonpanel_rt = false;
	for (const auto& color: colors) {
		const auto& rt_info = color.desc.info;
		if (!PanelTraceFamily(PanelTraceDrawFormatCode(rt_info.pixel_format),
		                      rt_info.extent.width, rt_info.extent.height)) {
			has_nonpanel_rt = true;
		}
		if (PanelTraceBoardClass(PanelTraceDrawFormatCode(rt_info.pixel_format),
		                         rt_info.extent.width, rt_info.extent.height)) {
			ring.Push(tick, PanelTraceRingCompose, rt_info.data.address, ring_aux);
			break;
		}
	}
	// #305: register the companion co-bound with the board panel in
	// a board-composite draw (board bound + non-panel target), so
	// the cache TU can dump it at bind_tex. Last-address cache
	// keeps the common case to one compare; register/refused lines
	// are bounded by the registry cap + address changes.
	if (board_tex && has_nonpanel_rt) {
		static uint64_t last_companion_addr = 0;
		for (size_t i = 0; i < tex_count; i++) {
			const auto& entry = tex_entries[i];
			if (!entry.companion || entry.board ||
			    entry.addr == last_companion_addr) {
				continue;
			}
			bool is_new     = false;
			const bool registered =
			    Common::Experiments::PanelTraceRegisterCompanion(entry.addr, is_new);
			// #308 gate hardening: cache refused addresses too, so a
			// full registry logs once per address change, never per
			// board_composite draw (millions of occurrences).
			last_companion_addr = entry.addr;
			static uint64_t companion_register_lines = 0;
			if ((is_new || !registered) && companion_register_lines < 16) {
				++companion_register_lines;
				std::printf("NHL27PANELTRACE: src=draw companion305-register "
				            "tick=%llu addr=0x%llx extent=%ux%u guestfmt=%u "
				            "registered=%llu refused=%llu action=%s\n",
				            static_cast<unsigned long long>(tick),
				            static_cast<unsigned long long>(entry.addr), entry.width,
				            entry.height, entry.guest_fmt,
				            static_cast<unsigned long long>(
				                Common::Experiments::PanelTraceCompanionCount()),
				            static_cast<unsigned long long>(
				                Common::Experiments::g_panel_companion_refused.load(
				                    std::memory_order_relaxed)),
				            registered ? "registered" : "cap_refused");
				std::fflush(stdout);
			}
		}
	}
	// #308: register the g177 (BC5 1024x1024, slot 0) co-bound with
	// the board panel on the census board_composite pshash, so the
	// cache TU can dump/hash it at bind_tex. Same last-address cache
	// and bounded lines as the companion registration above.
	if (Common::Experiments::PanelTraceG177RegisterWanted(board_tex,
	                                                      has_nonpanel_rt,
	                                                      ps_hash)) {
		static uint64_t last_g177_addr = 0;
		for (size_t i = 0; i < tex_count; i++) {
			const auto& entry = tex_entries[i];
			if (!entry.g177 || entry.board || entry.addr == last_g177_addr) {
				continue;
			}
			bool       is_new     = false;
			const bool registered =
			    Common::Experiments::PanelTraceRegisterG177(entry.addr, is_new);
			last_g177_addr = entry.addr;
			static uint64_t g177_register_lines = 0;
			if ((is_new || !registered) && g177_register_lines < 16) {
				++g177_register_lines;
				std::printf("NHL27PANELTRACE: src=draw g177dump308-register "
				            "tick=%llu addr=0x%llx extent=%ux%u guestfmt=%u "
				            "pixfmt=%u slot=%lld pshash=0x%016llx "
				            "registered=%llu refused=%llu action=%s\n",
				            static_cast<unsigned long long>(tick),
				            static_cast<unsigned long long>(entry.addr), entry.width,
				            entry.height, entry.guest_fmt, entry.pix_fmt,
				            static_cast<long long>(entry.slot),
				            static_cast<unsigned long long>(ps_hash),
				            static_cast<unsigned long long>(
				                Common::Experiments::PanelTraceG177Count()),
				            static_cast<unsigned long long>(
				                Common::Experiments::g_panel_g177_refused.load(
				                    std::memory_order_relaxed)),
				            registered ? "registered" : "cap_refused");
				std::fflush(stdout);
			}
		}
	}
	// #310: register g71 (128x128 fmt71, slots 2+9) and g62 (64x4
	// fmt62, slot 1) co-bound with the board panel on the census
	// board_composite pshash, so the cache TU can dump/hash them at
	// bind_tex. g71 has TWO addresses in the same draw, so its
	// last-address cache holds both (a single-entry cache would
	// re-register on every board_composite draw); bounded lines.
	if (Common::Experiments::PanelTraceG71G62RegisterWanted(board_tex,
	                                                        has_nonpanel_rt,
	                                                        ps_hash)) {
		static uint64_t last_g71_addrs[2] = {0, 0};
		static uint64_t last_g62_addr     = 0;
		static uint64_t g71g62_register_lines = 0;
		for (size_t i = 0; i < tex_count; i++) {
			const auto& entry = tex_entries[i];
			if (entry.board || (!entry.g71 && !entry.g62)) {
				continue;
			}
			if (entry.g71 && (entry.addr == last_g71_addrs[0] ||
			                  entry.addr == last_g71_addrs[1])) {
				continue;
			}
			if (entry.g62 && entry.addr == last_g62_addr) {
				continue;
			}
			bool       is_new     = false;
			const bool registered = entry.g71
			    ? Common::Experiments::PanelTraceRegisterG71(entry.addr, is_new)
			    : Common::Experiments::PanelTraceRegisterG62(entry.addr, is_new);
			if (entry.g71) {
				last_g71_addrs[1] = last_g71_addrs[0];
				last_g71_addrs[0] = entry.addr;
			} else {
				last_g62_addr = entry.addr;
			}
			if ((is_new || !registered) && g71g62_register_lines < 16) {
				++g71g62_register_lines;
				std::printf("NHL27PANELTRACE: src=draw outfix348-register "
				            "tick=%llu surface=%s addr=0x%llx extent=%ux%u "
				            "guestfmt=%u pixfmt=%u slot=%lld pshash=0x%016llx "
				            "registered=%llu refused=%llu action=%s\n",
				            static_cast<unsigned long long>(tick),
				            entry.g71 ? "g71" : "g62",
				            static_cast<unsigned long long>(entry.addr), entry.width,
				            entry.height, entry.guest_fmt, entry.pix_fmt,
				            static_cast<long long>(entry.slot),
				            static_cast<unsigned long long>(ps_hash),
				            static_cast<unsigned long long>(
				                entry.g71 ? Common::Experiments::PanelTraceG71Count()
				                          : Common::Experiments::PanelTraceG62Count()),
				            static_cast<unsigned long long>(
				                entry.g71
				                    ? Common::Experiments::g_panel_g71_registry.Refused()
				                    : Common::Experiments::g_panel_g62_registry.Refused()),
				            registered ? "registered" : "cap_refused");
				std::fflush(stdout);
			}
		}
	}
	// Synchronized dump trigger (#301): count board_tex composite
	// occurrences (board panel bound, sampled into a non-panel target,
	// once per draw); at a milestone, request the shared generation and
	// dump this ring immediately -- the triggering composite (and any
	// same-draw compose) is already pushed, so the window ends at this
	// board episode. The cache TU dumps the same generation after its
	// next board push.
	if (board_tex && has_nonpanel_rt) {
		++board_composite_occ;
		// #312: g62 never re-enters FindTexture (#311 zero cache
		// lines), so request a cache-side witness of the
		// registered g62 image at a bounded cadence on
		// board_composite occurrences that carry a g62 entry
		// (milestones, then every 4096th; serve cap cache-side).
		// The drawaudit line (cap 16) names the binding identity
		// the cache scan must match: addr + image_id + desc_type.
		// #313: publish the entry's image_id (release) before
		// the request bump (acq_rel), at request-due only and
		// outside the drawaudit cap, so the cache scan can
		// match by slot_id even when the stored row differs
		// from this descriptor (#312 found=0 branch 3).
		// #315: episode-forced requests bypass the milestone:
		// while a published board episode is unsettled, the
		// next board_composite draws carrying a g62 entry offer
		// to the pure force state (offsets 0/600/1800 ms, cap
		// 3/episode, 24/session) and request immediately. A
		// milestone request inside an episode does not spend a
		// forced slot (cache burst cap still bounds dumps).
		// Settled episodes skip the clock and the entry scan.
		static Common::Experiments::PanelTraceG62EpisodeForceState
		    g62_episode_force;
		const bool     g62_milestone_due =
		    Common::Experiments::PanelTraceG62DrawRequestDue(board_composite_occ);
		uint64_t       g62_published_episode = 0;
		int64_t        g62_episode_accept_ms = -1;
		Common::Experiments::PanelTraceEpisodeSnapshot(g62_published_episode,
		                                               g62_episode_accept_ms);
		if (g62_milestone_due ||
		    !g62_episode_force.SettledFor(g62_published_episode)) {
			for (size_t i = 0; i < tex_count; i++) {
				const auto& entry = tex_entries[i];
				if (!entry.g62 || entry.board) {
					continue;
				}
				bool g62_episode_force_due = false;
				if (!g62_milestone_due) {
					const int64_t g62_now_ms =
					    std::chrono::duration_cast<std::chrono::milliseconds>(
					        std::chrono::steady_clock::now().time_since_epoch())
					        .count();
					g62_episode_force_due = g62_episode_force.Offer(
					    g62_published_episode,
					    g62_now_ms - g62_episode_accept_ms);
				}
				if (!g62_milestone_due && !g62_episode_force_due) {
					break;
				}
				Common::Experiments::PanelTracePublishG62DrawImageId(
				    entry.id_index, entry.id_generation);
				const uint64_t requests =
				    Common::Experiments::PanelTraceRequestG62Draw();
				static uint64_t g62_drawaudit_lines = 0;
				// #315: every episode-forced request logs (bound
				// 24 by the force cap), outside the milestone
				// audit cap, so a zero-dump verdict can name
				// request-issued vs never-requested.
				if (g62_episode_force_due || g62_drawaudit_lines < 16) {
					if (!g62_episode_force_due) {
						++g62_drawaudit_lines;
					}
					std::printf("NHL27PANELTRACE: src=draw outfix348-drawaudit "
					            "tick=%llu occ=%llu requests=%llu addr=0x%llx "
					            "extent=%ux%u guestfmt=%u pixfmt=%u slot=%lld "
					            "image_id=%u:%u desc_type=%u view_fmt=%u "
					            "layout=%u pshash=0x%016llx episode_force=%u "
					            "episode=%llu forced=%llu\n",
					            static_cast<unsigned long long>(tick),
					            static_cast<unsigned long long>(board_composite_occ),
					            static_cast<unsigned long long>(requests),
					            static_cast<unsigned long long>(entry.addr),
					            entry.width, entry.height, entry.guest_fmt,
					            entry.pix_fmt, static_cast<long long>(entry.slot),
					            entry.id_index, entry.id_generation, entry.desc_type,
					            entry.view_fmt, entry.layout,
					            static_cast<unsigned long long>(ps_hash),
					            g62_episode_force_due ? 1u : 0u,
					            static_cast<unsigned long long>(
					                g62_episode_force_due ? g62_published_episode
					                                      : 0),
					            static_cast<unsigned long long>(
					                g62_episode_force_due ? g62_episode_force.forced
					                                      : 0));
					std::fflush(stdout);
				}
				break;
			}
		}
		// #319: episode-forced + milestone content requests for
		// s5 atlas / s6 board_tex, same mechanism as g62 above
		// (force offsets 0/600/1800 ms, cap 3/episode,
		// 24/session per surface; milestone cadence for
		// out-of-episode baseline specimens). Publish image_id
		// (release) before the request bump (acq_rel). Forced
		// requests always log (bound 24/surface); milestone
		// audit lines cap 16/surface.
		if (Common::Experiments::PanelTraceOutFix332RegisterWanted(
		        board_tex, has_nonpanel_rt, ps_hash)) {
			static Common::Experiments::PanelTraceG62EpisodeForceState
			    atlas_episode_force;
			static Common::Experiments::PanelTraceG62EpisodeForceState
			    boardtex_episode_force;
			static uint64_t atlas_drawaudit_lines    = 0;
			static uint64_t boardtex_drawaudit_lines = 0;
			const bool      atlas_milestone_due =
			    Common::Experiments::PanelTraceG62DrawRequestDue(
			        board_composite_occ);
			uint64_t published_episode = 0;
			int64_t  episode_accept_ms = -1;
			Common::Experiments::PanelTraceEpisodeSnapshot(
			    published_episode, episode_accept_ms);
			if (atlas_milestone_due ||
			    !atlas_episode_force.SettledFor(published_episode) ||
			    !boardtex_episode_force.SettledFor(published_episode)) {
				for (size_t i = 0; i < tex_count; i++) {
					const auto& entry = tex_entries[i];
					if (!entry.atlas && !entry.boardtex) {
						continue;
					}
					auto& force = entry.atlas ? atlas_episode_force
					                          : boardtex_episode_force;
					bool force_due = false;
					if (!atlas_milestone_due) {
						const int64_t now_ms =
						    std::chrono::duration_cast<
						        std::chrono::milliseconds>(
						        std::chrono::steady_clock::now()
						            .time_since_epoch())
						        .count();
						force_due = force.Offer(
						    published_episode,
						    now_ms - episode_accept_ms);
					}
					if (!atlas_milestone_due && !force_due) {
						continue;
					}
					uint64_t requests = 0;
					if (entry.atlas) {
						Common::Experiments::
						    PanelTracePublishAtlasDrawImageId(
						        entry.id_index, entry.id_generation);
						requests = Common::Experiments::
						    PanelTraceRequestAtlasDraw();
					} else {
						Common::Experiments::
						    PanelTracePublishBoardTexDrawImageId(
						        entry.id_index, entry.id_generation);
						requests = Common::Experiments::
						    PanelTraceRequestBoardTexDraw();
					}
					uint64_t& audit_lines = entry.atlas
					    ? atlas_drawaudit_lines
					    : boardtex_drawaudit_lines;
					if (force_due || audit_lines < 16) {
						if (!force_due) {
							++audit_lines;
						}
						std::printf(
						    "NHL27PANELTRACE: src=draw outfix348-drawaudit "
						    "tick=%llu occ=%llu requests=%llu surface=%s "
						    "addr=0x%llx extent=%ux%u guestfmt=%u "
						    "pixfmt=%u slot=%lld image_id=%u:%u "
						    "pshash=0x%016llx episode_force=%u "
						    "episode=%llu forced=%llu\n",
						    static_cast<unsigned long long>(tick),
						    static_cast<unsigned long long>(
						        board_composite_occ),
						    static_cast<unsigned long long>(requests),
						    entry.atlas ? "atlas" : "boardtex",
						    static_cast<unsigned long long>(entry.addr),
						    entry.width, entry.height, entry.guest_fmt,
						    entry.pix_fmt,
						    static_cast<long long>(entry.slot),
						    entry.id_index, entry.id_generation,
						    static_cast<unsigned long long>(ps_hash),
						    force_due ? 1u : 0u,
						    static_cast<unsigned long long>(
						        force_due ? published_episode : 0),
						    static_cast<unsigned long long>(
						        force_due ? force.forced : 0));
						std::fflush(stdout);
					}
				}
			}
		}
		if (PanelTraceBoardCompositeMilestone(board_composite_occ)) {
			const uint64_t generation =
			    Common::Experiments::PanelTraceRequestRingDump(tick);
			const bool due =
			    PanelTraceRingSyncDue(generation, ring_last_gen, ring.dumps);
			ring_last_gen = generation;
			if (due && ring.NoteDump()) {
				ring_dump(generation, tick);
			}
		}
	}

	for (size_t rt_index = 0; rt_index < colors.size(); rt_index++) {
		const auto& color   = colors[rt_index];
		const auto& rt_info = color.desc.info;
		const bool  rt_panel = PanelTraceFamily(PanelTraceDrawFormatCode(rt_info.pixel_format),
		                                        rt_info.extent.width, rt_info.extent.height);
		// Per-target class (#301): panel target = compose (draw,
		// unchanged); non-panel target with the exact board panel bound =
		// board_composite (own budget); non-panel target with a non-board
		// panel texture bound = composite, small quads only. Anything
		// else in a wanted draw (extra MRT slots, scene draws) is not
		// this probe's surface.
		const int cls = PanelTraceDrawClass(rt_panel, board_tex, panel_tex, index_count);
		if (cls < 0) {
			continue;
		}
		const auto& blend = ctx.GetBlendControl(color.target_slot);
		uint64_t    hash  = 0xcbf29ce484222325ull;
		hash = PanelTraceHash(hash, static_cast<uint64_t>(cls));
		hash = PanelTraceHash(hash, rt_info.data.address);
		hash = PanelTraceHash(hash, rt_info.data.size);
		hash = PanelTraceHash(hash, rt_info.extent.width);
		hash = PanelTraceHash(hash, rt_info.extent.height);
		hash = PanelTraceHash(hash, static_cast<uint32_t>(rt_info.pixel_format));
		hash = PanelTraceHash(hash, color.target_slot);
		hash = PanelTraceHash(hash, color.guest_mip_level);
		hash = PanelTraceHash(hash, color.guest_array_layer);
		hash = PanelTraceHash(hash, color.desc.view_info.base_level);
		hash = PanelTraceHash(hash, color.desc.view_info.base_layer);
		hash = PanelTraceHash(hash, color.image_id.index);
		hash = PanelTraceHash(hash, color.image_id.generation);
		hash = PanelTraceHash(hash, colors.size());
		hash = PanelTraceHash(hash, tex_hash);
		hash = PanelTraceHash(hash, tex_count + tex_more);
		hash = PanelTraceHash(hash, crest_flag ? 1u : 0u);
		hash = PanelTraceHash(hash, panel_tex ? 1u : 0u);
		hash = PanelTraceHash(hash, board_tex ? 1u : 0u);
		hash = PanelTraceHash(hash, ps_hash);
		hash = PanelTraceHash(hash, sampler_count);
		hash = PanelTraceHash(hash, sampler_hash);
		hash = PanelTraceHash(hash, sampler_raw_hash);
		hash = PanelTraceHash(hash, blend.enable ? 1u : 0u);
		hash = PanelTraceHash(hash, blend.color_srcblend);
		hash = PanelTraceHash(hash, blend.color_comb_fcn);
		hash = PanelTraceHash(hash, blend.color_destblend);
		hash = PanelTraceHash(hash, blend.alpha_srcblend);
		hash = PanelTraceHash(hash, blend.alpha_comb_fcn);
		hash = PanelTraceHash(hash, blend.alpha_destblend);
		hash = PanelTraceHash(hash, blend.separate_alpha_blend ? 1u : 0u);
		uint32_t vp_bits = 0;
		std::memcpy(&vp_bits, &vp.xscale, sizeof(vp_bits));
		hash = PanelTraceHash(hash, vp_bits);
		std::memcpy(&vp_bits, &vp.xoffset, sizeof(vp_bits));
		hash = PanelTraceHash(hash, vp_bits);
		std::memcpy(&vp_bits, &vp.yscale, sizeof(vp_bits));
		hash = PanelTraceHash(hash, vp_bits);
		std::memcpy(&vp_bits, &vp.yoffset, sizeof(vp_bits));
		hash = PanelTraceHash(hash, vp_bits);
		hash = PanelTraceHash(hash, static_cast<uint32_t>(svp.screen_scissor_left));
		hash = PanelTraceHash(hash, static_cast<uint32_t>(svp.screen_scissor_top));
		hash = PanelTraceHash(hash, static_cast<uint32_t>(svp.screen_scissor_right));
		hash = PanelTraceHash(hash, static_cast<uint32_t>(svp.screen_scissor_bottom));
		hash = PanelTraceHash(hash, instance_count);
		hash = PanelTraceHash(hash, static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType()));
		hash = PanelTraceHash(hash, pixel != nullptr && pixel->push_dwords_valid ? 1u : 0u);

		uint64_t        occ      = 0;
		const auto      decision = dedup.Offer(cls, hash, occ);
		if (decision == PanelTraceDedup::Decision::CapReached) {
			std::printf("NHL27PANELTRACE: src=draw cap-reached class=%s cap=%llu "
			            "suppressed=%llu\n",
			            PanelTraceClassName(cls),
			            static_cast<unsigned long long>(PanelTraceCapsForClass(cls).class_cap),
			            static_cast<unsigned long long>(dedup.suppressed));
			std::fflush(stdout);
			continue;
		}
		if (decision == PanelTraceDedup::Decision::Suppress) {
			continue;
		}
		if (dedup.seq == 1 || dedup.seq % 10000 == 0) {
			std::printf("NHL27PANELTRACE: src=draw verify-live seq=%llu classcap=%llu "
			            "distinctcap=%llu repeatbudget=%llu ring=%llu composite=1 contenthash=1 "
		            "board301=1 paneldump302=1 episodedump303=1 hashdump304=1 "
		            "companion305=1 companion306=1 composite307=1 g177dump308=1 g177first309=1 "
		            "outfix348=1 "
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
		char   tex_list[2048] = {};
		size_t tex_off        = 0;
		const size_t shown    = tex_count < 6 ? tex_count : 6;
		for (size_t i = 0; i < shown; i++) {
			const auto& entry   = tex_entries[i];
			const int   written = std::snprintf(
			    tex_list + tex_off, sizeof(tex_list) - tex_off,
			    "%s%llx:%ux%u:g%u:L%u:s%lld:t%lld:id%u:%u:v%llx:bl%u,lc%u,ba%u,la%u:"
			    "vf%u:dt%u:lay%u%s%s",
			    i == 0 ? "" : ",", static_cast<unsigned long long>(entry.addr), entry.width,
			    entry.height, entry.guest_fmt, entry.levels,
			    static_cast<long long>(entry.slot), static_cast<long long>(entry.table),
			    entry.id_index, entry.id_generation,
			    static_cast<unsigned long long>(entry.view), entry.base_level,
			    entry.level_count, entry.base_layer, entry.layer_count, entry.view_fmt,
			    entry.desc_type, entry.layout, entry.panel ? ":panel" : "",
			    entry.board ? ":board" : "");
			if (written < 0 || static_cast<size_t>(written) >= sizeof(tex_list) - tex_off) {
				tex_off = sizeof(tex_list) - 1;
				break;
			}
			tex_off += static_cast<size_t>(written);
		}
		char   sampler_list[256] = {};
		size_t sampler_off       = 0;
		if (pixel != nullptr) {
			const size_t sampler_shown = sampler_count < 8 ? sampler_count : 8;
			for (size_t i = 0; i < sampler_shown; i++) {
				const int written = std::snprintf(
				    sampler_list + sampler_off, sizeof(sampler_list) - sampler_off, "%s%llx",
				    i == 0 ? "" : ",",
				    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(
				        static_cast<VkSampler>(pixel->samplers[i]))));
				if (written < 0 ||
				    static_cast<size_t>(written) >= sizeof(sampler_list) - sampler_off) {
					sampler_off = sizeof(sampler_list) - 1;
					break;
				}
				sampler_off += static_cast<size_t>(written);
			}
		}
		const uint32_t push0 = pixel != nullptr ? pixel->push_dwords[0] : 0u;
		const uint32_t push1 = pixel != nullptr ? pixel->push_dwords[1] : 0u;
		const uint32_t push2 = pixel != nullptr ? pixel->push_dwords[2] : 0u;
		const uint32_t push3 = pixel != nullptr ? pixel->push_dwords[3] : 0u;
		const uint32_t push4 = pixel != nullptr ? pixel->push_dwords[4] : 0u;
		const uint32_t push5 = pixel != nullptr ? pixel->push_dwords[5] : 0u;
		const uint32_t push6 = pixel != nullptr ? pixel->push_dwords[6] : 0u;
		const uint32_t push7 = pixel != nullptr ? pixel->push_dwords[7] : 0u;
		std::printf(
		    "NHL27PANELTRACE: src=draw seq=%llu tick=%llu event=%s class=%s reason=%s "
		    "occ=%llu suppressed=%llu rt=0x%llx size=%llu rtextent=%ux%u rtfmt=%s rtslot=%u "
		    "rtindex=%llu rtcount=%llu rtmip=%u rtlayer=%u rtview=%u,%u image_id=%u:%u "
		    "crest=%u panel_tex=%u board_tex=%u tex_count=%llu tex_more=%llu tex=[%s] "
		    "pshash=0x%016llx samplers=%llu:[%s] sampler_raw=0x%016llx "
		    "blend=%u,%u,%u,%u,%u,%u,%u,%u vp=%.1f,%.1f,%.1f,%.1f scissor=%d,%d,%d,%d "
		    "draw=%u,%u,%u push=%u:%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x state=0x%016llx\n",
		    static_cast<unsigned long long>(dedup.seq), static_cast<unsigned long long>(tick),
		    cls == PanelTraceBoardComposite
	        ? "board_composite"
	        : (cls == PanelTraceComposite ? "composite" : "draw"),
	    PanelTraceClassName(cls),
		    decision == PanelTraceDedup::Decision::First ? "first" : "repeat",
		    static_cast<unsigned long long>(occ),
		    static_cast<unsigned long long>(dedup.suppressed),
		    static_cast<unsigned long long>(rt_info.data.address),
		    static_cast<unsigned long long>(rt_info.data.size), rt_info.extent.width,
		    rt_info.extent.height, vk::to_string(rt_info.pixel_format).c_str(), color.target_slot,
		    static_cast<unsigned long long>(rt_index),
		    static_cast<unsigned long long>(colors.size()), color.guest_mip_level,
		    color.guest_array_layer, color.desc.view_info.base_level,
		    color.desc.view_info.base_layer, color.image_id.index, color.image_id.generation,
		    crest_flag ? 1u : 0u, panel_tex ? 1u : 0u, board_tex ? 1u : 0u,
		    static_cast<unsigned long long>(tex_count + tex_more),
		    static_cast<unsigned long long>(tex_more + (tex_count - shown)), tex_list,
		    static_cast<unsigned long long>(ps_hash),
		    static_cast<unsigned long long>(sampler_count), sampler_list,
		    static_cast<unsigned long long>(sampler_raw_hash), blend.enable ? 1u : 0u,
		    blend.color_srcblend, blend.color_comb_fcn, blend.color_destblend,
		    blend.alpha_srcblend, blend.alpha_comb_fcn, blend.alpha_destblend,
		    blend.separate_alpha_blend ? 1u : 0u, vp.xscale, vp.xoffset, vp.yscale, vp.yoffset,
		    svp.screen_scissor_left, svp.screen_scissor_top, svp.screen_scissor_right,
		    svp.screen_scissor_bottom, index_count, instance_count,
		    static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType()),
		    pixel != nullptr && pixel->push_dwords_valid ? 1u : 0u, push0, push1, push2, push3,
		    push4, push5, push6, push7, static_cast<unsigned long long>(hash));
		std::fflush(stdout);
	}
}

// Composite census (#307): #306 branch 6(e) -- companion is a halftone
// dot-grid (no leaders rows), panel acquitted #304, names still render.
// Two blind spots hid the surface that builds the final board image:
// LogPanelTraceDraw's gather drops every binding that is not BC3 or
// panel-family, and its wanted predicate never fires for a crest draw
// (BC3 512x512) into the final RT. This census logs, deduped and
// capped, (a) draws into a learned board_composite RT extent during a
// published episode window (experiments.h, accept..accept+10000 ms)
// that are small quads or bind a BC3/panel texture -- scene draws into
// the same RT are counted, not lined; and (b) always, crest-texture
// draws into a non-panel RT (small quads only outside windows).
// Gather is ALL pixel textures. RT extents are learned from
// board_tex + non-panel-RT draws (learn-then-census, same draw).
// Caps: 1000 lines/episode, 3000/session, crest tier 512, one cap-hit
// line each; volume sim on real #306 numbers worst case 3516 lines,
// under the 5000/6-min gate (stage-composite307 REPORT). Own mutex and
// census_seq: the dedup mutex is function-local to LogPanelTraceDraw,
// and census must run on draws that function never sees. Log-only;
// PanelTraceProbe gates it, KYTY_PANELTRACE=0 kills it.
struct CompositeCensusState {
	static constexpr uint64_t kPerEpisodeCap = 1000;
	static constexpr uint64_t kSessionCap    = 3000;
	static constexpr uint64_t kCrestCap      = 512;
	static constexpr size_t   kRtExtentCap   = 8;

	enum class OfferResult : int { Suppress, Emit, CapEpisode, CapSession, CapCrest };

	uint64_t rt_extents[kRtExtentCap] {};
	size_t   rt_count = 0;
	std::unordered_map<uint64_t, uint64_t> seen; // key -> occurrences
	uint64_t census_seq       = 0;
	uint64_t lines            = 0;
	uint64_t crest_lines      = 0;
	uint64_t ep_lines         = 0;
	uint64_t current_episode  = 0;
	uint64_t suppressed       = 0;
	uint64_t scene_counted    = 0;
	bool     session_cap_logged = false;
	bool     crest_cap_logged   = false;
	uint64_t ep_cap_logged_for  = 0;

	void LearnRtExtent(uint32_t width, uint32_t height) {
		const uint64_t key = (uint64_t {width} << 32u) | height;
		for (size_t i = 0; i < rt_count; i++) {
			if (rt_extents[i] == key) {
				return;
			}
		}
		if (rt_count < kRtExtentCap) {
			rt_extents[rt_count++] = key;
		}
	}
	[[nodiscard]] bool RtKnown(uint32_t width, uint32_t height) const {
		const uint64_t key = (uint64_t {width} << 32u) | height;
		for (size_t i = 0; i < rt_count; i++) {
			if (rt_extents[i] == key) {
				return true;
			}
		}
		return false;
	}
	OfferResult Offer(uint64_t key, bool crest_tier, uint64_t episode, uint64_t& occ_out) {
		occ_out = 0;
		const auto it = seen.find(key);
		if (it != seen.end()) {
			occ_out = ++it->second;
			++suppressed;
			return OfferResult::Suppress;
		}
		if (crest_tier) {
			if (crest_lines >= kCrestCap) {
				++suppressed;
				if (!crest_cap_logged) {
					crest_cap_logged = true;
					return OfferResult::CapCrest;
				}
				return OfferResult::Suppress;
			}
		} else {
			if (episode != current_episode) {
				current_episode = episode;
				ep_lines        = 0;
			}
			if (ep_lines >= kPerEpisodeCap) {
				++suppressed;
				if (ep_cap_logged_for != episode) {
					ep_cap_logged_for = episode;
					return OfferResult::CapEpisode;
				}
				return OfferResult::Suppress;
			}
			if (lines >= kSessionCap) {
				++suppressed;
				if (!session_cap_logged) {
					session_cap_logged = true;
					return OfferResult::CapSession;
				}
				return OfferResult::Suppress;
			}
		}
		seen.emplace(key, 1);
		occ_out = 1;
		if (crest_tier) {
			++crest_lines;
		} else {
			++lines;
			++ep_lines;
		}
		++census_seq;
		return OfferResult::Emit;
	}
};

static void LogCompositeCensus(uint32_t index_count, uint32_t instance_count,
                               const PreparedBindings* pixel,
                               std::span<const RenderColorInfo> colors, uint64_t tick,
                               uint64_t ps_hash) {
	if (!Common::Experiments::Enabled(Common::Experiments::PanelTraceProbe)) {
		return;
	}
	const int64_t now_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count();
	uint64_t   episode   = 0;
	const bool in_window = Common::Experiments::PanelTraceEpisodeWindow(now_ms, episode);
	const bool small_quad = PanelTraceSmallQuad(index_count);
	if (!in_window && !small_quad) {
		return; // crest-tier scan gate outside windows
	}
	// Pre-scan bound textures (flags only, no storage): decides whether
	// the full gather can produce a line at all.
	bool crest_flag = false;
	bool panel_tex  = false;
	bool board_tex  = false;
	bool ui_tex     = false; // BC3 or panel-family bound
	if (pixel != nullptr) {
		const auto scan = [&](const TextureBinding& binding) {
			const auto& info  = binding.desc.info;
			const int   fmt   = PanelTraceDrawFormatCode(info.pixel_format);
			const bool  bc3   = info.guest_format == Prospero::BufferFormat::kBc3UNorm ||
			                  info.guest_format == Prospero::BufferFormat::kBc3Srgb;
			const bool  panel = PanelTraceFamily(fmt, info.extent.width, info.extent.height);
			if (bc3 && info.extent.width == 512u && info.extent.height == 512u &&
			    info.resources.levels == 1u) {
				crest_flag = true;
			}
			panel_tex = panel_tex || panel;
			board_tex = board_tex ||
			            PanelTraceBoardClass(fmt, info.extent.width, info.extent.height);
			ui_tex = ui_tex || bc3 || panel;
		};
		for (const auto& binding: pixel->images) {
			if (binding.image_id) {
				scan(binding);
			}
		}
		for (const auto& binding: pixel->table_images) {
			if (binding.image_id) {
				scan(binding);
			}
		}
	}
	bool has_nonpanel_rt = false;
	for (const auto& color: colors) {
		const auto& rt_info = color.desc.info;
		if (!PanelTraceFamily(PanelTraceDrawFormatCode(rt_info.pixel_format),
		                      rt_info.extent.width, rt_info.extent.height)) {
			has_nonpanel_rt = true;
		}
	}
	const bool crest_possible = crest_flag && has_nonpanel_rt;
	if (!crest_possible && !(in_window && (small_quad || ui_tex))) {
		// Scene draw in a window: counted under the lock below only if
		// it targets a learned RT. Outside a window, a board_composite
		// draw still proceeds so its RT extents are learned long before
		// any episode (board sample draws are 12-192 indices, inside
		// the small-quad gate above); it lines nothing there.
		if (!in_window && !(board_tex && has_nonpanel_rt)) {
			return;
		}
	}
	// Gather ALL pixel textures (the widening vs LogPanelTraceDraw).
	struct CensusTex {
		uint64_t addr;
		uint32_t width;
		uint32_t height;
		uint32_t guest_fmt;
		int64_t  slot;
		int64_t  table;
	};
	std::array<CensusTex, 32> tex_entries {};
	size_t                    tex_count = 0;
	size_t                    tex_more  = 0;
	if (pixel != nullptr && (crest_possible || (small_quad || ui_tex))) {
		const auto consider = [&](const TextureBinding& binding, int64_t slot, int64_t table) {
			const auto& info = binding.desc.info;
			if (tex_count < tex_entries.size()) {
				tex_entries[tex_count++] = {info.data.address, info.extent.width,
				                            info.extent.height,
				                            static_cast<uint32_t>(info.guest_format), slot,
				                            table};
			} else {
				++tex_more;
			}
		};
		for (size_t i = 0; i < pixel->images.size(); i++) {
			if (pixel->images[i].image_id) {
				consider(pixel->images[i], static_cast<int64_t>(i), -1);
			}
		}
		for (size_t k = 0; k < pixel->table_images.size(); k++) {
			if (pixel->table_images[k].image_id) {
				consider(pixel->table_images[k], -1,
				         k < pixel->table_roots.size()
				             ? static_cast<int64_t>(pixel->table_roots[k])
				             : -1);
			}
		}
	}

	static std::mutex           census_mutex;
	static CompositeCensusState census;
	std::lock_guard             lock {census_mutex};
	// Learn-then-census: a board_composite draw teaches its RT extents
	// before its own census evaluation.
	if (board_tex && has_nonpanel_rt) {
		for (const auto& color: colors) {
			const auto& rt_info = color.desc.info;
			if (!PanelTraceFamily(PanelTraceDrawFormatCode(rt_info.pixel_format),
			                      rt_info.extent.width, rt_info.extent.height)) {
				census.LearnRtExtent(rt_info.extent.width, rt_info.extent.height);
			}
		}
	}
	for (const auto& color: colors) {
		const auto& rt_info  = color.desc.info;
		const bool  rt_panel = PanelTraceFamily(
            PanelTraceDrawFormatCode(rt_info.pixel_format), rt_info.extent.width,
            rt_info.extent.height);
		const bool crest_tier = crest_flag && !rt_panel;
		if (!crest_tier) {
			if (!in_window || !census.RtKnown(rt_info.extent.width, rt_info.extent.height)) {
				continue;
			}
			if (!small_quad && !ui_tex) {
				++census.scene_counted; // scene churn: counted, not lined
				continue;
			}
		}
		uint64_t key = PanelTraceHash(0xcbf29ce484222325ull, ps_hash);
		key          = PanelTraceHash(key, crest_tier ? 1u : 0u);
		key          = PanelTraceHash(key, rt_info.extent.width);
		key          = PanelTraceHash(key, rt_info.extent.height);
		for (size_t i = 0; i < tex_count; i++) {
			key = PanelTraceHash(key, tex_entries[i].addr);
			key = PanelTraceHash(key, tex_entries[i].width);
			key = PanelTraceHash(key, tex_entries[i].height);
		}
		key = PanelTraceHash(key, tex_count + tex_more);
		uint64_t    occ    = 0;
		const auto  result = census.Offer(key, crest_tier, episode, occ);
		if (result == CompositeCensusState::OfferResult::Suppress) {
			continue;
		}
		if (result != CompositeCensusState::OfferResult::Emit) {
			std::printf("NHL27PANELTRACE: src=draw event=composite307_cap tier=%s "
			            "episode=%llu tick=%llu lines=%llu crest_lines=%llu "
			            "ep_lines=%llu scene_counted=%llu suppressed=%llu\n",
			            result == CompositeCensusState::OfferResult::CapCrest
			                ? "crest"
			                : (result == CompositeCensusState::OfferResult::CapEpisode
			                       ? "episode"
			                       : "session"),
			            static_cast<unsigned long long>(episode),
			            static_cast<unsigned long long>(tick),
			            static_cast<unsigned long long>(census.lines),
			            static_cast<unsigned long long>(census.crest_lines),
			            static_cast<unsigned long long>(census.ep_lines),
			            static_cast<unsigned long long>(census.scene_counted),
			            static_cast<unsigned long long>(census.suppressed));
			std::fflush(stdout);
			continue;
		}
		char   tex_list[2048] = {};
		size_t tex_off        = 0;
		const size_t shown    = tex_count < 12 ? tex_count : 12;
		for (size_t i = 0; i < shown; i++) {
			const auto& entry   = tex_entries[i];
			const int   written = std::snprintf(
			    tex_list + tex_off, sizeof(tex_list) - tex_off,
			    "%s%llx:%ux%u:g%u:s%lld:t%lld", i == 0 ? "" : ",",
			    static_cast<unsigned long long>(entry.addr), entry.width, entry.height,
			    entry.guest_fmt, static_cast<long long>(entry.slot),
			    static_cast<long long>(entry.table));
			if (written < 0 || static_cast<size_t>(written) >= sizeof(tex_list) - tex_off) {
				tex_off = sizeof(tex_list) - 1;
				break;
			}
			tex_off += static_cast<size_t>(written);
		}
		std::printf(
		    "NHL27PANELTRACE: src=draw event=composite307_census census_seq=%llu "
		    "episode=%llu tier=%s tick=%llu pshash=0x%016llx rt=0x%llx rtextent=%ux%u "
		    "rtfmt=%s rtslot=%u draw=%u,%u crest=%u panel_tex=%u board_tex=%u "
		    "tex_count=%llu tex_more=%llu tex=[%s] occ=%llu suppressed=%llu "
		    "scene_counted=%llu\n",
		    static_cast<unsigned long long>(census.census_seq),
		    static_cast<unsigned long long>(episode), crest_tier ? "crest" : "window",
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(ps_hash),
		    static_cast<unsigned long long>(rt_info.data.address), rt_info.extent.width,
		    rt_info.extent.height, vk::to_string(rt_info.pixel_format).c_str(),
		    color.target_slot, index_count, instance_count, crest_flag ? 1u : 0u,
		    panel_tex ? 1u : 0u, board_tex ? 1u : 0u,
		    static_cast<unsigned long long>(tex_count + tex_more),
		    static_cast<unsigned long long>(tex_more + (tex_count - shown)), tex_list,
		    static_cast<unsigned long long>(occ),
		    static_cast<unsigned long long>(census.suppressed),
		    static_cast<unsigned long long>(census.scene_counted));
		std::fflush(stdout);
	}
}

static void LogDrawInputState(const CommandBuffer& buffer, const RenderColorInfo& color,
                              const ShaderVertexInputInfo& vs_input_info,
                              uint32_t index_type_and_size, uint32_t index_count,
                              const void* index_addr) {
	auto log_id = g_draw_input_log_count.fetch_add(1);
	if (log_id >= 64) {
		return;
	}

	LOGF("DrawInputState[%u]: frame=%d target=%s addr=0x%010" PRIx64
	     " index_type=%u index_count=%u index_addr=0x%016" PRIx64
	     " vs_resources=%d vs_buffers=%d\n",
	     log_id, buffer.GetContext().GetGpu().GetFrameNum(), RenderColorTypeName(color),
	     color.desc.info.data.address, index_type_and_size, index_count,
	     reinterpret_cast<uint64_t>(index_addr), vs_input_info.resources_num,
	     vs_input_info.buffers_num);

	for (int bi = 0; bi < vs_input_info.buffers_num; bi++) {
		const auto& b = vs_input_info.buffers[bi];
		LOGF("DrawInputState[%u]: vb[%d] addr=0x%010" PRIx64
		     " stride=%u records=%u fetch_index=%u\n",
		     log_id, bi, b.addr, b.stride, b.num_records, b.fetch_index);

		const auto* bytes = reinterpret_cast<const uint8_t*>(b.addr);
		if (bytes != nullptr && b.stride != 0) {
			const uint32_t records = std::min<uint32_t>(b.num_records, 4u);
			for (uint32_t rec = 0; rec < records; rec++) {
				const auto* rec_bytes = bytes + static_cast<uint64_t>(rec) * b.stride;
				const auto  dword_num = std::min<uint32_t>(b.stride / 4u, 12u);
				uint32_t    raw[12]   = {};
				float       flt[12]   = {};
				for (uint32_t i = 0; i < dword_num; i++) {
					std::memcpy(&raw[i], rec_bytes + i * 4u, sizeof(raw[i]));
					std::memcpy(&flt[i], rec_bytes + i * 4u, sizeof(flt[i]));
				}
				LOGF("DrawInputState[%u]: vb[%d].rec[%u] stride=%u dwords=%u raw=%08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " f=(%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f)\n",
				     log_id, bi, rec, b.stride, dword_num, raw[0], raw[1], raw[2], raw[3], raw[4],
				     raw[5], raw[6], raw[7], raw[8], flt[0], flt[1], flt[2], flt[3], flt[4], flt[5],
				     flt[6], flt[7], flt[8]);

				for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
					const auto& r  = vs_input_info.resources[ai];
					const auto& rd = vs_input_info.resources_dst[ai];
					if (rd.buffer_index != bi) {
						continue;
					}
					const auto offset = static_cast<uint32_t>(r.Base48() - b.addr);
					if (offset + 4u <= b.stride &&
					    r.Format() == Prospero::BufferFormat::k8_8_8_8UNorm) {
						uint32_t packed = 0;
						std::memcpy(&packed, rec_bytes + offset, sizeof(packed));
						const auto r8 = (packed >> 0u) & 0xffu;
						const auto g8 = (packed >> 8u) & 0xffu;
						const auto b8 = (packed >> 16u) & 0xffu;
						const auto a8 = (packed >> 24u) & 0xffu;
						LOGF("DrawInputState[%u]: vb[%d].rec[%u].attr[%d] dst=v%d fmt=56 "
						     "rgba8=%02" PRIx32 "%02" PRIx32 "%02" PRIx32 "%02" PRIx32
						     " rgba=(%.3f,%.3f,%.3f,%.3f)\n",
						     log_id, bi, rec, ai, rd.register_start, r8, g8, b8, a8,
						     static_cast<double>(r8) / 255.0, static_cast<double>(g8) / 255.0,
						     static_cast<double>(b8) / 255.0, static_cast<double>(a8) / 255.0);
					}
				}
			}
		}

		for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
			const auto& r  = vs_input_info.resources[ai];
			const auto& rd = vs_input_info.resources_dst[ai];
			if (rd.buffer_index != bi) {
				continue;
			}
			LOGF("DrawInputState[%u]: attr[%d] offset=%u dst=v%d regs=%d fetch_index=%u "
			     "sharp=%08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 "\n",
			     log_id, ai, static_cast<uint32_t>(r.Base48() - b.addr), rd.register_start,
			     rd.registers_num, rd.fetch_index, r.fields[0], r.fields[1], r.fields[2], r.fields[3]);
		}
	}
}

static void UpdateGraphicsDynamicState(const CommandBuffer& buffer, DynamicState& dynamic_state,
                                       const ShaderVertexInputInfo& vs_input_info,
                                       const RenderDepthInfo& depth, const RenderState& rendering) {
	KYTY_PROFILER_FUNCTION();
	FrameBreakdown::VAdd(FrameBreakdown::g_pl.dyn_calls);

	const auto& ctx = buffer.GetRegisters();
	const auto&        vp  = ctx.GetScreenViewport();
	const vk::Extent2D framebuffer_extent {rendering.width, rendering.height};
	const auto& outputs = vs_input_info.stage.program->info.outputs;
	const bool  indexed_viewports =
	    std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
		    return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
	    });
	constexpr uint32_t viewport_slots = std::size(HW::ScreenViewport {}.viewports);
	std::array<vk::Viewport, viewport_slots> viewports {};
	std::array<vk::Rect2D, viewport_slots>   scissors {};
	const uint32_t viewport_count = indexed_viewports ? viewport_slots : 1;
	for (uint32_t i = 0; i < viewport_count; i++) {
		const auto& guest    = vp.viewports[i];
		auto&       viewport = viewports[i];
		if (ctx.GetClipControl().clip_disable) {
			const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
			viewport.width  = static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u));
			viewport.height = static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u));
		} else {
			viewport.x      = guest.xoffset - guest.xscale;
			viewport.y      = guest.yoffset - guest.yscale;
			viewport.width  = guest.xscale * 2.0f;
			viewport.height = guest.yscale * 2.0f;
		}
		viewport.minDepth =
		    guest.zoffset - (ctx.GetClipControl().dx_clip_space ? 0.0f : guest.zscale);
		viewport.maxDepth = guest.zscale + guest.zoffset;

		const auto final_scissor =
		    calc_final_scissor(vp, ctx.GetScanModeControl(), framebuffer_extent, i);
		auto& scissor  = scissors[i];
		scissor.offset = {final_scissor.left, final_scissor.top};
		scissor.extent = {static_cast<uint32_t>(final_scissor.right - final_scissor.left),
		                  static_cast<uint32_t>(final_scissor.bottom - final_scissor.top)};
		if (viewport.width == 0.0f) {
			// Keep empty slots at their guest index; Vulkan requires a positive viewport width.
			viewport.width = 1.0f;
			scissor.extent = {0, 0};
		}
	}
	dynamic_state.SetViewports(std::span {viewports}.first(viewport_count));
	dynamic_state.SetScissors(std::span {scissors}.first(viewport_count));

	float line_width = ctx.GetLineWidth();
	if (line_width != 1.0f) {
		static bool logged = false;
		if (!logged) {
			LOGF("Render: temporary: clamping Vulkan line width %f to 1.0 because wideLines is "
			     "not enabled\n",
			     line_width);
			logged = true;
		}
		line_width = 1.0f;
	}
	dynamic_state.SetLineWidth(line_width);
	const auto&      blend = ctx.GetBlendColor();
	const std::array blend_constants {blend.red, blend.green, blend.blue, blend.alpha};
	dynamic_state.SetBlendConstants(blend_constants);
	dynamic_state.SetDepthTestEnabled(depth.depth_test_enable);
	dynamic_state.SetDepthWriteEnabled(depth.depth_write_enable);
	dynamic_state.SetDepthCompareOp(depth.depth_compare_op);
#if !defined(__APPLE__)
	dynamic_state.SetDepthBoundsTestEnabled(depth.depth_bounds_test_enable);
	if (depth.depth_bounds_test_enable) {
		dynamic_state.SetDepthBounds(ctx.GetDepthBoundsMin(), ctx.GetDepthBoundsMax());
	}
#endif

	const auto& mode              = ctx.GetModeControl();
	const auto& poly_offset       = ctx.GetPolyOffset();
	const bool  use_front         = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  use_back          = mode.poly_offset_back_enable && !mode.cull_back;
	const bool  depth_bias_enable = use_front || use_back;
	dynamic_state.SetDepthBiasEnabled(depth_bias_enable);
	if (depth_bias_enable) {
		// Vulkan has one bias for both faces. Prefer a visible front face when both are enabled.
		const float guest_constant_factor =
		    use_front ? poly_offset.front_offset : poly_offset.back_offset;
		const float constant_factor = ConvertPolygonOffsetConstantFactor(
		    guest_constant_factor, poly_offset, depth.desc.view_info.format);
		const float slope_factor =
		    (use_front ? poly_offset.front_scale : poly_offset.back_scale) / 16.0f;
		dynamic_state.SetDepthBias(constant_factor, poly_offset.clamp, slope_factor);
	}

	dynamic_state.SetStencilTestEnabled(depth.stencil_test_enable);
	if (depth.stencil_test_enable) {
		const auto& front = depth.stencil_front;
		const auto& back  = depth.stencil_back;
		dynamic_state.SetStencilOps({front.failOp, front.passOp, front.depthFailOp, front.compareOp},
		                            {back.failOp, back.passOp, back.depthFailOp, back.compareOp});
		dynamic_state.SetStencilCompareMasks(front.compareMask, back.compareMask);
		dynamic_state.SetStencilWriteMasks(front.writeMask, back.writeMask);
		dynamic_state.SetStencilReferences(front.reference, back.reference);
	}

#if defined(__APPLE__)
	// MoltenVK has no VK_EXT_color_write_enable; the pipeline is created without the
	// eColorWriteEnableEXT dynamic state and relies on the static colorWriteMask instead.
#else
	vk::Bool32 enable[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	for (uint32_t slot = 0; slot < rendering.num_color_attachments; slot++) {
		enable[slot] = rendering.color_attachments[slot].image_view != nullptr;
	}
	dynamic_state.SetColorWriteEnables(std::span {enable}.first(rendering.num_color_attachments));
#endif
}

static bool DrawHasValidVertexShader(const HW::Shader& sh_ctx) {

	const auto& vs = sh_ctx.GetVs();
	return vs.es_regs.data_addr != 0;
}

static bool PixelShaderHasDepthOrCoverageSideEffects(const HW::ShaderRegisters& sh_regs) {
	const auto& db = sh_regs.db_shader_control;
	return db.shader_kill_enable || db.shader_z_export_enable || db.shader_mask_export_enable ||
	       db.shader_dual_export_enable || db.shader_execute_on_noop || sh_regs.AlphaToMask();
}

// RenderExecutor::AcquireDrawRenderState() restores each member: keep it in sync.
struct DrawRenderState {
	RenderDepthInfo       depth_info;
	RenderColorInfo       color_info[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	uint32_t              color_count                              = 0;
	bool                  ps_active                                = true;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo  ps_input_info;
	PipelineCache::GraphicsPrograms programs;
	// The targets of the draw: color_info and depth_info, or those of the render target memo
	// when the draw reuses the targets of the draw before.
	RenderColorInfo* colors = color_info;
	RenderDepthInfo* depth  = &depth_info;
};
static_assert(std::is_trivially_destructible_v<DrawRenderState>);

struct RenderExecutor::DrawRenderStorage {
	DrawRenderState state {};
	// Only tessellation draws write the input infos of the second and third vertex stages.
	bool tessellation_stages_written = false;
};

template <typename T>
static void ValueInitialize(T& object) {
	::new (static_cast<void*>(std::addressof(object))) T {};
}

// A draw state is 36 KB, 30 KB of it the input infos of the three vertex stages, and
// value-initializing one on the stack took ~0.6 us per draw. Reuse one state and restore its
// value-initialized contents, skipping the tessellation stages when no draw wrote them.
// A resolution ahead of execution (see ResolveDrawAhead): the draw state with its shader
// programs, the storage their stages point to, and whether the execution thread still uses it.
struct RenderExecutor::ResolvedDraw {
	DrawRenderStorage storage;
	ProgramResolution programs;
	std::atomic_bool  busy {false};
};

// More resolutions than operations can wait between the resolve and execution threads, so the
// resolve thread only ever waits for room in that queue.
struct RenderExecutor::ResolvedDrawRing {
	static constexpr size_t Size = 320;

	std::array<ResolvedDraw, Size> draws;
	size_t                         next = 0;
};

void RenderExecutor::ReleaseResolvedDraw(ResolvedDraw* resolved) noexcept {
	resolved->busy.store(false, std::memory_order_release);
}

// The render targets the last draw acquired. Nearly every draw renders to the targets of the
// draw before it, with the same target registers, and acquiring them again repeats the same
// lookups (image discovery, color metadata, attachment views, HTile state) with the same results.
// A draw reuses them while nothing those lookups depend on can have changed:
//  - only draws executed since the targets were acquired: any other operation and any
//    submission invalidate them, so no guest-visible effect let the guest write in between;
//  - the target registers and the slice offset are the same;
//  - no image was registered or unregistered, and each target image (and stencil association)
//    still has the tracking, dirty and ownership state the acquisition left it in;
//  - no work wrote cached buffers since, and no page of the color/HTile metadata became CPU
//    dirty. The guest writes metadata through the GPU; a CPU write between two draws would need
//    the GPU to wait for it (WAIT_REG_MEM), and the first operation after a wait invalidates the
//    targets too.
// Draws with depth or stencil clears are not reused. Image layout transitions, attachment
// layouts and binding state are still set by every draw.
struct RenderExecutor::RenderTargetMemo {
	struct MetadataEpoch {
		GuestRange range;
		uint64_t   epoch = 0;
	};

	// Registers ResolveRenderColorTarget() and ResolveRenderDepthTarget() read.
	uint64_t                                                   context_id   = 0;
	uint32_t                                                   mrt_mask     = 0;
	uint32_t                                                   slice_offset = 0;
	uint32_t                                                   target_mask  = 0;
	std::array<HW::RenderTarget, RENDER_COLOR_ATTACHMENTS_MAX> targets {};
	HW::DepthRenderTarget                                      depth {};
	HW::RenderControl                                          render_control {};
	std::array<float, 3>                                       depth_values {};
	uint8_t                                                    stencil_clear = 0;
	bool                                                       depth_wanted  = false;

	// A draw captured its registers and is acquiring its targets.
	bool pending = false;
	// The outputs below are the targets of the last draw.
	bool                                                           valid                = false;
	uint64_t                                                       tick                 = 0;
	uint64_t                                                       image_set_epoch      = 0;
	uint64_t                                                       gpu_write_generation = 0;
	std::array<MetadataEpoch, RENDER_COLOR_ATTACHMENTS_MAX + 1>    metadata {};
	uint32_t                                                       metadata_count = 0;
	std::array<ImageLookupState, RENDER_COLOR_ATTACHMENTS_MAX + 2> images {};
	uint32_t                                                       image_count = 0;
	std::array<RenderColorInfo, RENDER_COLOR_ATTACHMENTS_MAX>      colors {};
	uint32_t                                                       color_count = 0;
	RenderDepthInfo                                                depth_info;
	std::array<vk::ImageView, RENDER_COLOR_ATTACHMENTS_MAX>        color_views {};
	vk::ImageView                                                  depth_view = nullptr;
};

template <typename T>
static bool SameBytes(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <typename T>
static void CopyBytes(T& destination, const T& source) {
	static_assert(std::is_trivially_copyable_v<T>);
	std::memcpy(&destination, &source, sizeof(T));
}

void RenderExecutor::InvalidateRenderTargetMemo() noexcept {
	m_draw_window++;
	if (m_render_target_memo != nullptr) {
		m_render_target_memo->valid   = false;
		m_render_target_memo->pending = false;
	}
	m_render_targets_reused = false;
}

void RenderExecutor::CaptureRenderTargetKey(const HW::Context& hw, uint32_t mrt_mask,
                                            uint32_t slice_offset) {
	if (m_render_target_memo == nullptr) {
		m_render_target_memo = {new RenderTargetMemo {},
		                        [](RenderTargetMemo* memo) { delete memo; }};
	}
	auto& memo   = *m_render_target_memo;
	memo.valid   = false;
	memo.pending = !graphics_debug_dump_enabled();
	if (!memo.pending) {
		return;
	}
	memo.context_id   = m_context_id;
	memo.mrt_mask     = mrt_mask;
	memo.slice_offset = slice_offset;
	memo.target_mask  = hw.GetRenderTargetMask();
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if ((mrt_mask & (1u << slot)) != 0) {
			CopyBytes(memo.targets[slot], hw.GetRenderTarget(slot));
		}
	}
	CopyBytes(memo.depth, hw.GetDepthRenderTarget());
	CopyBytes(memo.render_control, hw.GetRenderControl());
	memo.depth_wanted  = DepthStencilTargetWanted(hw);
	memo.depth_values  = {hw.GetDepthClearValue(), hw.GetDepthBoundsMin(), hw.GetDepthBoundsMax()};
	memo.stencil_clear = hw.GetStencilClearValue();
}

bool RenderExecutor::RenderTargetMemoCurrent() {
	const auto& memo  = *m_render_target_memo;
	auto&       cache = m_context.GetTextureCache();
	if (memo.tick != m_context.GetCommandScheduler().CurrentTick() ||
	    memo.image_set_epoch != cache.ImageSetEpoch() ||
	    memo.gpu_write_generation != m_context.GetBufferCache().GpuWriteGeneration()) {
		return false;
	}
	for (uint32_t i = 0; i < memo.image_count; i++) {
		const auto& state = memo.images[i];
		const auto* image = cache.m_slot_images.try_get(state.id);
		if (image == nullptr || !image->registered || image->binding.needs_rebind ||
		    ImageLookupState::Of(state.id, *image) != state) {
			return false;
		}
	}
	auto& buffers = m_context.GetBufferCache();
	for (uint32_t i = 0; i < memo.metadata_count; i++) {
		const auto& metadata = memo.metadata[i];
		if (buffers.CpuDirtyEpoch(metadata.range.address, metadata.range.size) != metadata.epoch) {
			return false;
		}
	}
	return true;
}

bool RenderExecutor::TryReuseRenderTargets(const HW::Context& hw, uint32_t mrt_mask,
                                           uint32_t slice_offset, DrawRenderState& state) {
	if (m_render_target_memo == nullptr || !m_render_target_memo->valid) {
		return false;
	}
	auto& memo = *m_render_target_memo;
	if (memo.mrt_mask != mrt_mask || memo.slice_offset != slice_offset) {
		return false;
	}
	// Operations with the same context snapshot have the same registers.
	if (m_context_id == 0 || memo.context_id != m_context_id) {
		// The depth bounds only set dynamic state: draws that differ in them (a deferred light
		// each) reuse the targets and take the bounds below.
		// Neither do the depth and stencil test controls, as long as the draw still wants a
		// depth/stencil target: they are refreshed below (layouts follow per draw).
		const float depth_clear = hw.GetDepthClearValue();
		if (memo.target_mask != hw.GetRenderTargetMask() ||
		    !SameBytes(memo.depth, hw.GetDepthRenderTarget()) ||
		    !SameBytes(memo.render_control, hw.GetRenderControl()) ||
		    memo.depth_wanted != DepthStencilTargetWanted(hw) ||
		    !SameBytes(memo.depth_values[0], depth_clear) ||
		    memo.stencil_clear != hw.GetStencilClearValue()) {
			return false;
		}
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			if ((mrt_mask & (1u << slot)) != 0 &&
			    !SameBytes(memo.targets[slot], hw.GetRenderTarget(slot))) {
				return false;
			}
		}
		memo.context_id = m_context_id;
	}
	if (!RenderTargetMemoCurrent()) {
		return false;
	}
	// The draw uses the memo's targets in place: only a draw that acquires its targets itself
	// stores new ones.
	if (memo.depth_info.image_id) {
		ApplyDepthStencilTestState(hw, memo.depth_info);
	}
	state.color_count = memo.color_count;
	state.colors      = memo.colors.data();
	state.depth       = &memo.depth_info;
	for (uint32_t i = 0; i < memo.color_count; i++) {
		BindRenderTarget(memo.colors[i].image_id);
	}
	if (memo.depth_info.image_id) {
		BindRenderTarget(memo.depth_info.image_id);
	}
	return true;
}

void RenderExecutor::StoreRenderTargetMemo(const RenderColorInfo* colors, uint32_t color_count,
                                           const RenderDepthInfo& depth, const vk::ImageView* views,
                                           vk::ImageView depth_view, ImageId stencil) {
	auto& memo   = *m_render_target_memo;
	memo.pending = false;
	// Clears consume their state; the next draw acquires its targets itself.
	if (depth.depth_clear_enable || depth.load_clear_aspects || depth.stencil_clear_enable) {
		return;
	}
	auto& cache             = m_context.GetTextureCache();
	auto& buffers           = m_context.GetBufferCache();
	memo.metadata_count     = 0;
	memo.image_count        = 0;
	const auto add_metadata = [&](const ImageInfo& info) {
		if (info.metadata.kind == ImageMetadataKind::None || info.metadata.range.Empty()) {
			return true;
		}
		const auto range                     = info.metadata.range;
		memo.metadata[memo.metadata_count++] = {range,
		                                        buffers.CpuDirtyEpoch(range.address, range.size)};
		return true;
	};
	const auto add_image = [&](ImageId id) {
		memo.images[memo.image_count++] = ImageLookupState::Of(id, cache.m_slot_images[id]);
	};
	for (uint32_t i = 0; i < color_count; i++) {
		if (!add_metadata(colors[i].desc.info)) {
			return;
		}
		add_image(colors[i].image_id);
		memo.colors[i]      = colors[i];
		memo.color_views[i] = views[i];
	}
	if (depth.image_id) {
		if (!add_metadata(depth.desc.info)) {
			return;
		}
		add_image(depth.image_id);
		if (stencil) {
			add_image(stencil);
		}
	}
	memo.color_count          = color_count;
	memo.depth_info           = depth;
	memo.depth_view           = depth_view;
	memo.tick                 = m_context.GetCommandScheduler().CurrentTick();
	memo.image_set_epoch      = cache.ImageSetEpoch();
	memo.gpu_write_generation = buffers.GpuWriteGeneration();
	memo.valid                = true;
}

// A vertex input info is 9.6 KB, nearly all of it three arrays of RES_MAX entries that its
// writers fill from the front and its readers read only up to resources_num and buffers_num:
// restore the entries its last use filled and the members after the arrays (value-initializing
// all of it for every draw resolution wrote 1.5 GB/s; resolve thread -9% busy in play).
static void ResetVertexInputInfo(ShaderVertexInputInfo& info) {
	static_assert(std::is_trivially_copyable_v<ShaderVertexInputInfo>);
	static const ShaderVertexInputInfo defaults {};
	const auto resources = static_cast<size_t>(std::clamp(info.resources_num, 0, ShaderVertexInputInfo::RES_MAX));
	const auto buffers   = static_cast<size_t>(std::clamp(info.buffers_num, 0, ShaderVertexInputInfo::RES_MAX));
	std::copy_n(defaults.resources, resources, info.resources);
	std::copy_n(defaults.resources_dst, resources, info.resources_dst);
	std::copy_n(defaults.buffers, buffers, info.buffers);
	info.native_draw = defaults.native_draw;
	constexpr auto tail = offsetof(ShaderVertexInputInfo, stage);
	static_assert(tail >= offsetof(ShaderVertexInputInfo, buffers) + sizeof(ShaderVertexInputInfo::buffers));
	std::memcpy(reinterpret_cast<uint8_t*>(&info) + tail, reinterpret_cast<const uint8_t*>(&defaults) + tail,
	            sizeof(ShaderVertexInputInfo) - tail);
}

static void ResetDrawRenderState(DrawRenderState& state, bool tessellation_stages) {
	ValueInitialize(state.depth_info);
	// Only the first color_count targets are read, and resolving a target resets it first; the
	// first one is also logged for draws without targets.
	ValueInitialize(state.color_info[0]);
	state.color_count = 0;
	state.ps_active   = true;
	ResetVertexInputInfo(state.vertex_info[0]);
	if (tessellation_stages) {
		ResetVertexInputInfo(state.vertex_info[1]);
		ResetVertexInputInfo(state.vertex_info[2]);
	}
	ValueInitialize(state.ps_input_info);
	ValueInitialize(state.programs);
	state.colors = state.color_info;
	state.depth  = &state.depth_info;
}

DrawRenderState& RenderExecutor::AcquireDrawRenderState(bool tessellation, bool& shaders_resolved) {
	// The operations before this draw executed: the resolution holds when the guest memory it
	// read still has the same bytes.
	auto* resolved = std::exchange(m_resolved_draw, nullptr);
	if (resolved == nullptr || tessellation) {
		GuestReadLog::NoteNoResolution();
	}
	shaders_resolved =
	    resolved != nullptr && !tessellation && resolved->programs.reads.StillValid();
	// KYTY_DBG_CP_READS=1: how many draws use the resolve thread's read-ahead (NHL27AHEAD, 2 s).
	if (Libs::Graphics::CpReadDebugEnabled()) {
		static uint64_t counts[3] {};
		static auto     last = std::chrono::steady_clock::now();
		counts[resolved == nullptr ? 0 : shaders_resolved ? 1 : 2]++;
		if ((counts[0] + counts[1] + counts[2]) % 1024 == 0 && std::chrono::steady_clock::now() - last > std::chrono::seconds(2)) {
			last = std::chrono::steady_clock::now();
			std::printf("NHL27AHEAD: draws resolved ahead=%llu stale=%llu not resolved=%llu\n",
			            static_cast<unsigned long long>(counts[1]), static_cast<unsigned long long>(counts[2]),
			            static_cast<unsigned long long>(counts[0]));
			std::fflush(stdout);
			counts[0] = counts[1] = counts[2] = 0;
		}
	}
	if (shaders_resolved) {
		return resolved->storage.state;
	}
	if (m_draw_state == nullptr) {
		m_draw_state = {new DrawRenderStorage {},
		                [](DrawRenderStorage* storage) { delete storage; }};
	} else {
		ResetDrawRenderState(m_draw_state->state, m_draw_state->tessellation_stages_written);
	}
	m_draw_state->tessellation_stages_written = tessellation;
	return m_draw_state->state;
}

struct DrawCallInfo {
	CommandBufferDebugOp debug_op       = CommandBufferDebugOp::DrawIndex;
	uint32_t             index_count    = 0;
	uint32_t             instance_count = 0;
	uint32_t             first_instance = 0;
	const NativeIndirectDraw* native_source = nullptr;

	[[nodiscard]] bool IsIndexed() const { return debug_op == CommandBufferDebugOp::DrawIndex; }
	[[nodiscard]] const char* Name() const { return IsIndexed() ? "DrawIndex" : "DrawIndexAuto"; }
};

// Debug: KYTY_DBG_LOG_SMALL_TEX=1 logs, once per unique (vs, ps) pair:
//  NHL27TEX1x1:  the PS binds at least one <=1x1 image (any render target size)
//  NHL27TEXFS:   no 1x1 image, rt0 >= 1920 wide, 3/4 vertices or 3/6 indices (max 300)
//  NHL27TEXENV:  rt0 square with side 32..1024 (environment/cube capture candidates, max 300)
static void DbgLogSmallTextureDraw(const PreparedBindings* ps, const DrawRenderState& state,
                                   const DrawCallInfo& draw, uint64_t vs_hash, uint64_t ps_hash) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DBG_LOG_SMALL_TEX");
		return value != nullptr && *value != '\0' && *value != '0';
	}();
	if (!enabled || ps == nullptr) {
		return;
	}

	static std::mutex                              mutex;
	static std::set<std::pair<uint64_t, uint64_t>> seen_tex;
	static std::set<std::pair<uint64_t, uint64_t>> seen_fs;
	static std::set<std::pair<uint64_t, uint64_t>> seen_env;
	static uint32_t                                fs_logged  = 0;
	static uint32_t                                env_logged = 0;

	bool has_small = false;
	for (const auto& image: ps->images) {
		if (image.desc.info.extent.width <= 1 && image.desc.info.extent.height <= 1) {
			has_small = true;
			break;
		}
	}

	const bool     rt0_valid = state.color_count != 0;
	const auto&    rt0_info  = state.colors[0];
	const auto     rt0       = rt0_info.Extent();
	const uint32_t rt0_w     = rt0_valid ? rt0.width : 0;
	const uint32_t rt0_h     = rt0_valid ? rt0.height : 0;
	const bool     indexed   = draw.IsIndexed();
	const bool     fs_count  = indexed ? (draw.index_count == 3 || draw.index_count == 6)
	                                   : (draw.index_count == 3 || draw.index_count == 4);
	const bool     fs_like   = rt0_valid && rt0_w >= 1920 && fs_count;
	const bool     env_like  = rt0_valid && rt0_w == rt0_h && rt0_w >= 32 && rt0_w <= 1024;

	const auto key = std::make_pair(vs_hash, ps_hash);
	std::lock_guard lock(mutex);

	const char* tag = nullptr;
	if (has_small) {
		if (!seen_tex.insert(key).second) {
			return;
		}
		tag = "NHL27TEX1x1";
	} else if (fs_like && fs_logged < 300) {
		if (!seen_fs.insert(key).second) {
			return;
		}
		++fs_logged;
		tag = "NHL27TEXFS";
	}

	std::string images;
	for (uint32_t i = 0; i < ps->images.size(); i++) {
		const auto& image = ps->images[i];
		const auto& info  = image.desc.info;
		const bool  is_tiny = info.extent.width <= 1 && info.extent.height <= 1;
		char        buf[192];
		std::snprintf(buf, sizeof(buf), "%s%u:%ux%ux%u fmt=%u addr=0x%llx%s", i == 0 ? "" : ", ",
		              i, info.extent.width, info.extent.height, info.extent.depth,
		              static_cast<unsigned>(info.guest_format),
		              static_cast<unsigned long long>(info.data.address), is_tiny ? " SMALL" : "");
		images += buf;
	}

	if (tag == nullptr) {
		// Environment-capture candidate: only when no 1x1 image matched above.
		if (!env_like || env_logged >= 300 || !seen_env.insert(key).second) {
			return;
		}
		++env_logged;
		tag = "NHL27TEXENV";
	}

	const char* rt0_type = "none";
	switch (rt0_info.desc.info.type) {
		case Prospero::ImageType::kColor2D: rt0_type = "2D"; break;
		case Prospero::ImageType::kColor2DArray: rt0_type = "2DArray"; break;
		case Prospero::ImageType::kCube: rt0_type = "Cube"; break;
		default: rt0_type = "other"; break;
	}
	std::printf("%s: vs=0x%016llx ps=0x%016llx verts=%u inst=%u rt0=%ux%u fmt=%u "
	            "rt0_type=%s rt0_layer=%u rt0_mip=%u rt0_layers=%u images=[%s]\n",
	            tag, static_cast<unsigned long long>(vs_hash),
	            static_cast<unsigned long long>(ps_hash), draw.index_count, draw.instance_count,
	            rt0_w, rt0_h, static_cast<unsigned>(rt0_info.desc.info.guest_format), rt0_type,
	            rt0_info.guest_array_layer, rt0_info.guest_mip_level,
	            rt0_info.desc.info.resources.layers, images.c_str());
	std::fflush(stdout);
}

// DIAGNOSTIC (KYTY_DBG_DEPTH_ALIAS_ADDR): sampled/storage bindings of a draw that overlap the
// address filter. Only called while the filter is set.
static void LogDepthAliasBinds(uint64_t seq, std::span<PreparedBindings* const> stages) {
	for (const auto* stage: stages) {
		for (const auto& binding: stage->images) {
			const auto& info = binding.desc.info;
			if (!DepthAliasLog::Want(info.data.address, info.data.size) ||
			    !DepthAliasLog::TakeLine()) {
				continue;
			}
			std::printf("NHL27DEPTH: bind #%llu draw addr=0x%llx size=0x%llx fmt=%s extent=%ux%u "
			            "usage=%s\n",
			            static_cast<unsigned long long>(seq),
			            static_cast<unsigned long long>(info.data.address),
			            static_cast<unsigned long long>(info.data.size),
			            vk::to_string(info.pixel_format).c_str(), info.extent.width,
			            info.extent.height,
			            binding.desc.type == TextureCache::BindingType::Texture ? "sampled"
			                                                                    : "storage");
		}
	}
}

RenderState RenderExecutor::AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
                                                 uint32_t color_count, RenderDepthInfo& depth,
                                                 vk::ImageAspectFlags& feedback_aspects,
                                                 std::span<PreparedBindings* const> stages) {
	EXIT_IF(colors == nullptr || color_count > RENDER_COLOR_ATTACHMENTS_MAX);
	feedback_aspects = {};
	auto&       cache = m_context.GetTextureCache();
	// The targets of the draw before, when this draw reused them and they are still current (the
	// texture bindings of this draw may have rediscovered them).
	const RenderTargetMemo* memo = nullptr;
	if (m_render_targets_reused && m_render_target_memo->valid &&
	    m_render_target_memo->color_count == color_count &&
	    m_render_target_memo->depth_info.image_id == depth.image_id && RenderTargetMemoCurrent()) {
		memo = m_render_target_memo.get();
		for (uint32_t i = 0; i < color_count && memo != nullptr; i++) {
			if (memo->colors[i].image_id != colors[i].image_id) {
				memo = nullptr;
			}
		}
	}
	if (m_render_targets_reused && memo == nullptr) {
		// The draw acquires the memo's targets in place (see TryReuseRenderTargets()) and may
		// update them: the memo no longer describes the draw before.
		m_render_target_memo->valid = false;
	}
	const bool store =
	    memo == nullptr && m_render_target_memo != nullptr && m_render_target_memo->pending;
	std::array<vk::ImageView, RENDER_COLOR_ATTACHMENTS_MAX> color_views {};
	vk::ImageView                                           depth_view = nullptr;
	ImageId                                                 stencil_id {};
	RenderState state {};
	state.width                 = std::numeric_limits<uint32_t>::max();
	state.height                = std::numeric_limits<uint32_t>::max();
	state.num_layers            = std::numeric_limits<uint32_t>::max();
	state.num_color_attachments = 0;
	// DIAGNOSTIC (KYTY_DBG_DEPTH_ALIAS): one sequence number per draw, shared by its depth,
	// colour and bind lines. Without the address filter only depth-target draws take one.
	const uint64_t dbg_seq = DepthAliasLog::Enabled() && (depth.image_id || DepthAliasLog::Filtered())
	                             ? DepthAliasLog::NextSeq()
	                             : 0;
	if (DepthAliasLog::Enabled() && DepthAliasLog::Filtered()) {
		LogDepthAliasBinds(dbg_seq, stages);
	}
	for (uint32_t i = 0; i < color_count; i++) {
		auto& target = colors[i];
		if (DepthAliasLog::Enabled() && DepthAliasLog::Filtered() &&
		    DepthAliasLog::Want(target.desc.info.data.address, target.desc.info.data.size) &&
		    DepthAliasLog::TakeLine()) {
			// DIAGNOSTIC (KYTY_DBG_DEPTH_ALIAS_ADDR): colour render target overlapping the window.
			const auto ext = target.Extent();
			std::printf("NHL27DEPTH: color_draw #%llu rt%u addr=0x%llx size=0x%llx fmt=%s "
			            "extent=%ux%u mip=%u layer=%u\n",
			            static_cast<unsigned long long>(dbg_seq), target.target_slot,
			            static_cast<unsigned long long>(target.desc.info.data.address),
			            static_cast<unsigned long long>(target.desc.info.data.size),
			            vk::to_string(target.desc.info.pixel_format).c_str(), ext.width, ext.height,
			            target.guest_mip_level, target.guest_array_layer);
		}
		EXIT_IF(!target.image_id);
		const auto owner = cache.m_slot_images.try_get(target.image_id);
		if (owner == nullptr || (!owner->registered && !owner->info.data.Empty()) ||
		    owner->binding.needs_rebind) {
			EXIT("color target changed after render-state discovery\n");
		}
		const auto image_view = memo != nullptr
		                            ? memo->color_views[i]
		                            : cache.FindRenderTarget(target.image_id, target.desc);
		color_views[i]        = image_view;
		auto&      image      = cache.GetImage(target.image_id);
		if (image.download_still) {
			cache.ArmStillPublish(target.image_id);
		}
		EXIT_IF(image.backing.samples != target.desc.info.samples || image_view == nullptr);
		const auto& view   = target.desc.view_info;
		const auto  layout = image.binding.is_bound ? vk::ImageLayout::eGeneral
		                                            : vk::ImageLayout::eColorAttachmentOptimal;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access =
		    vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
		image.Transit(layout, image.binding.attachment_access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Handle());
		const auto extent       = target.Extent();
		state.width             = std::min(state.width, extent.width);
		state.height            = std::min(state.height, extent.height);
		state.num_layers        = std::min(state.num_layers, view.layer_count);
		state.num_color_attachments = std::max(state.num_color_attachments, target.target_slot + 1);
		auto& attachment            = state.color_attachments[target.target_slot];
		attachment.image_view   = image_view;
		attachment.image_layout = layout;
	}
	if (depth.image_id) {
		static const bool log_shadow = std::getenv("KYTY_DBG_LOG_SHADOW") != nullptr;
		if (log_shadow && color_count == 0) {
			// DIAGNOSTIC: depth-only (shadow-map style) passes, logged once per unique state.
			static std::mutex                           mtx;
			static std::vector<std::array<uint64_t, 4>> seen;
			const auto& dex = depth.desc.info.extent;
			const auto& dcx = buffer.GetRegisters().GetDepthControl();
			const std::array<uint64_t, 4> key {
			    depth.desc.info.data.address,
			    (static_cast<uint64_t>(dex.width) << 32) | dex.height,
			    (static_cast<uint64_t>(depth.depth_clear_enable) << 8) |
			        (static_cast<uint64_t>(dcx.zfunc) << 1) |
			        (static_cast<uint64_t>(dcx.z_write_enable) << 12) |
			        (static_cast<uint64_t>(std::bit_cast<uint32_t>(depth.depth_clear_value)) << 32),
			    static_cast<uint64_t>(depth.desc.view_info.format)};
			std::lock_guard<std::mutex> lock(mtx);
			if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
				seen.push_back(key);
				printf("NHL27SHADOW: depth-only pass addr=0x%llx %ux%u fmt=%s clear=%d clearval=%g "
				       "zfunc=%u zwrite=%d ztest=%d\n",
				       static_cast<unsigned long long>(depth.desc.info.data.address), dex.width,
				       dex.height, vk::to_string(depth.desc.view_info.format).c_str(),
				       depth.depth_clear_enable ? 1 : 0, depth.depth_clear_value, dcx.zfunc,
				       dcx.z_write_enable ? 1 : 0, dcx.z_enable ? 1 : 0);
			}
		}
		const auto owner = cache.m_slot_images.try_get(depth.image_id);
		if (owner == nullptr || !owner->registered || owner->binding.needs_rebind) {
			EXIT("depth target changed after render-state discovery\n");
		}
		// A reused acquisition had no depth clear and no HTile clear to consume.
		const auto image_view =
		    memo != nullptr ? memo->depth_view
		                    : cache.FindDepthTarget(depth.image_id, depth.desc, &stencil_id);
		depth_view = image_view;
		if (memo == nullptr) {
			const auto& metadata = depth.desc.info.metadata;
			if (metadata.kind == ImageMetadataKind::Htile && depth.depth_clear_enable &&
			    !cache.ClearMeta(metadata.range.address)) {
				EXIT("failed to acquire HTile metadata for a depth clear\n");
			}
			const bool meta_clear =
			    metadata.kind == ImageMetadataKind::Htile &&
			    cache.IsMetaCleared(metadata.range.address, depth.desc.view_info.base_layer);
			depth.load_clear_aspects = {};
			if (depth.depth_clear_enable || meta_clear)
				depth.load_clear_aspects |= vk::ImageAspectFlagBits::eDepth;
			// Apply pending clears to compressed stencil as well as depth.
			if (depth.stencil_clear_enable || (meta_clear && metadata.stencil_compressed))
				depth.load_clear_aspects |= vk::ImageAspectFlagBits::eStencil;
			if (meta_clear &&
			    !cache.TouchMeta(metadata.range.address, depth.desc.view_info.base_layer, false)) {
				EXIT("failed to consume HTile clear state\n");
			}
		}
		auto& image = cache.GetImage(depth.image_id);
		EXIT_IF(image_view == nullptr || image.backing.samples != depth.desc.info.samples);
		const auto draw_writes = depth.AttachmentWriteAspects();
		vk::ImageAspectFlags sampled_aspects;
		for (const auto* stage: stages) {
			for (const auto& binding: stage->images) {
				if (binding.image_id != depth.image_id ||
				    binding.desc.type != TextureCache::BindingType::Texture) continue;
				const auto native =
				    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
				EXIT_IF(native == image.views.end());
				sampled_aspects |= native->info.aspect;
				feedback_aspects |= DepthFeedbackAspects(draw_writes, depth.desc.view_info,
				                                         native->info);
			}
		}
		if (feedback_aspects && !m_context.GetGraphics().attachment_feedback_loop_enabled) {
			// Without VK_EXT_attachment_feedback_loop_dynamic_state (the RX 9070 XT driver lacks it)
			// the draw samples the depth it writes in the GENERAL layout below: formally a race, in
			// practice the previous contents. Some NHL 27 scenes do this; do not terminate.
			static std::atomic_flag reported = ATOMIC_FLAG_INIT;
			if (!reported.test_and_set(std::memory_order_relaxed)) {
				std::printf("NHL27DEPTHFEEDBACK: a draw samples the depth attachment it writes; the "
				            "host lacks attachment feedback loops, using the general layout\n");
				std::fflush(stdout);
			}
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("depth attachment feedback loop is not supported by the host\n");
			}
		}
		auto layout = depth_attachment_layout(depth);
		if (sampled_aspects & ~DepthReadableAspects(layout)) {
			layout = m_context.GetGraphics().attachment_feedback_loop_enabled
			             ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
			             : vk::ImageLayout::eGeneral;
		}
		// The attachment store writes even when guest depth/stencil tests do not.
		const auto access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
		                    vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access = access;
		const auto& view                = depth.desc.view_info;
		image.Transit(layout, access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Handle());
		state.width               = std::min(state.width, depth.desc.info.extent.width);
		state.height              = std::min(state.height, depth.desc.info.extent.height);
		state.num_layers          = std::min(state.num_layers, view.layer_count);
		const auto aspects        = ImageViewOps::DepthAspectMask(depth.desc.view_info.format);
		auto&      attachment     = state.depth_stencil_attachment;
		attachment.image_view     = image_view;
		attachment.image_layout   = layout;
		attachment.clear_value[0] = std::bit_cast<uint32_t>(depth.depth_clear_value);
		attachment.clear_value[1] = depth.stencil_clear_value;
		attachment.has_depth      = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.depth_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.has_stencil    = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eStencil);
		attachment.stencil_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eStencil);
	}
	if (color_count == 0 && !depth.image_id) {
		const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
		state.width        = limits.maxFramebufferWidth;
		state.height       = limits.maxFramebufferHeight;
	}
	if (state.num_layers == std::numeric_limits<uint32_t>::max()) {
		state.num_layers = 1;
	}
	EXIT_IF(state.width == 0 || state.height == 0 || state.num_layers == 0 ||
	        state.width == std::numeric_limits<uint32_t>::max() ||
	        state.height == std::numeric_limits<uint32_t>::max());
	if (store) {
		StoreRenderTargetMemo(colors, color_count, depth, color_views.data(), depth_view,
		                      stencil_id);
	}
	return state;
}

static uint32_t DrawColorOutputMask(const HW::Context& ctx) {
	const auto& sh_regs     = ctx.GetShaderRegisters();
	const auto  write_mask  = ctx.GetRenderTargetMask() & sh_regs.m_cbShaderMask;
	uint32_t    output_mask = ctx.HasObjectPrimitiveIdOutput() ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh_regs.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh_regs.target_output_mode[index] != 0 &&
		    render_target_mask_slot(write_mask, slot) != 0) {
			output_mask |= 1u << slot;
		}
	}
	return output_mask;
}

enum class CbColorMode : uint8_t {
	Disable            = 0,
	Normal             = 1,
	EliminateFastClear = 2,
	Resolve            = 3,
	FmaskDecompress    = 5,
	DccDecompress      = 6,
};

bool RenderExecutor::ConsumeMetadataColorOperation(CommandBuffer& buffer,
                                                   uint32_t render_target_slice_offset) {
	const auto& ctx  = buffer.GetRegisters();
	const auto  mode = ctx.GetColorControl().mode;
	// KYTY_FCE_MATERIALIZE=1, off by default: NHL 27 test Oct 22 (together with KYTY_NAN_CLAMP)
	// gave pitch-black ice.
	static const bool materialize_fce = [] {
		const char* value = std::getenv("KYTY_FCE_MATERIALIZE");
		return value != nullptr && value[0] == '1';
	}();
	if (materialize_fce && mode == static_cast<uint8_t>(CbColorMode::EliminateFastClear)) {
		// FCE can precede sampling the target with no ordinary draw to it in between. Resolve the
		// target so its pending clear is written into the expanded image first (upstream 31b7be9f).
		RenderColorInfo target {};
		ResolveRenderColorTarget(buffer, target, render_target_slice_offset, 0, true);
		static std::atomic<uint32_t> fce_count {0};
		if (fce_count.fetch_add(1, std::memory_order_relaxed) == 0) {
			Log::WriteToConsoleAndLog("NHL27FCE: first eliminate-fast-clear draw materialized\n");
		}
		return true;
	}
	// These special modes run color-buffer metadata or decompression operations. The shader is a
	// vehicle for that operation, and its exported color must not be applied as a normal draw.
	// Kyty stores expanded Vulkan images rather than compressed guest surfaces, so no equivalent
	// hardware pass is emitted. Tracked DCC clear state is materialized on attachment bind;
	// future CMask/FMask support can consume its state through the same TextureCache path.
	return mode == static_cast<uint8_t>(CbColorMode::EliminateFastClear) ||
	       mode == static_cast<uint8_t>(CbColorMode::FmaskDecompress) ||
	       mode == static_cast<uint8_t>(CbColorMode::DccDecompress);
}

// vertex_offset is the first vertex of non-indexed draws.
struct DrawEmitInfo {
	uint32_t first_vertex  = 0;
	NativeIndirectDraw* indirect_stage = nullptr;
	int32_t          vertex_offset  = 0;
	uint32_t         first_instance = 0;
	DrawIndirectArgs indirect;

};

struct DrawIndexBufferSource {
	uint64_t      address   = 0;
	const void*   host_data = nullptr;
	uint64_t      size      = 0;
	vk::IndexType type      = vk::IndexType::eUint16;
	uint32_t      guest_element_size = 0;
};

struct PreparedIndexBuffer {
	vk::Buffer     buffer = nullptr;
	vk::DeviceSize offset = 0;
	vk::IndexType  type   = vk::IndexType::eUint16;
};

static uint64_t VertexBufferDescriptorSize(int binding, const ShaderVertexInputInfo& info) {
	const auto& buffer = info.buffers[binding];
	if (buffer.stride != 0 || buffer.num_records == 0) {
		return static_cast<uint64_t>(buffer.stride) * buffer.num_records;
	}

	uint64_t size = 0;
	for (int i = 0; i < info.resources_num; i++) {
		if (info.resources_dst[i].buffer_index != binding) {
			continue;
		}
		const auto& resource = info.resources[i];
		// RDNA2 OOB_SELECT=2 only checks NumRecords != 0. A constant attribute still
		// fetches its entire format; NumRecords is not a byte count in this mode.
		const uint64_t extent = resource.OutOfBounds() == 2
		                            ? resource.Base48() - buffer.addr +
		                                  ShaderRecompiler::Format::GetFormatInfo(resource.Format()).byte_size
		                            : buffer.num_records;
		size = std::max(size, extent);
	}
	return size;
}

// Trivial: draws fill only the entries they use (no 3.5 KiB of zeroing per draw).
struct VertexBufferRange {
	uint64_t base_address;
	uint64_t requested_end;
	uint64_t acquired_end;
	Buffer*  buffer;
	uint64_t buffer_offset;

	[[nodiscard]] uint64_t RequestedSize() const { return requested_end - base_address; }
};

struct PreparedVertexBuffers {
	static constexpr uint32_t MaxBuffers = ShaderVertexInputInfo::RES_MAX;

	// Entries [0, count) are set.
	std::array<vk::Buffer, MaxBuffers>     buffers;
	std::array<vk::DeviceSize, MaxBuffers> offsets;
	std::array<vk::DeviceSize, MaxBuffers> sizes;
	uint32_t                               count = 0;
};

static PreparedVertexBuffers AcquireVertexBuffers(CommandBuffer&               buffer,
                                                  const ShaderVertexInputInfo& vs_input_info) {
	EXIT_IF(vs_input_info.buffers_num < 0 ||
	        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX);

	// Collect the non-empty guest vertex ranges.
	std::array<uint64_t, ShaderVertexInputInfo::RES_MAX>          sizes;
	std::array<VertexBufferRange, ShaderVertexInputInfo::RES_MAX> ranges;
	uint32_t                                                      range_count = 0;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = VertexBufferDescriptorSize(i, vs_input_info);
		sizes[i]           = size;
		if (size == 0) {
			continue;
		}
		if (vertex.addr == 0 || size > UINT64_MAX - vertex.addr) {
			EXIT("invalid vertex buffer range: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
			     vertex.addr, size);
		}
		ranges[range_count++] = {vertex.addr, vertex.addr + size, 0, nullptr, 0};
	}

	std::sort(ranges.begin(), ranges.begin() + range_count,
	          [](const VertexBufferRange& left, const VertexBufferRange& right) {
		          return left.base_address < right.base_address;
	          });

	// Merge overlapping or touching ranges before acquiring host buffers.
	std::array<VertexBufferRange, ShaderVertexInputInfo::RES_MAX> merged_ranges;
	uint32_t                                                      merged_count = 0;
	for (uint32_t i = 0; i < range_count; i++) {
		const auto& range = ranges[i];
		if (merged_count != 0 &&
		    merged_ranges[merged_count - 1].requested_end >= range.base_address) {
			merged_ranges[merged_count - 1].requested_end =
			    std::max(merged_ranges[merged_count - 1].requested_end, range.requested_end);
			continue;
		}
		merged_ranges[merged_count++] = {range.base_address, range.requested_end, 0, nullptr, 0};
	}

	auto& cache = buffer.GetContext().GetBufferCache();
	for (uint32_t i = 0; i < merged_count; i++) {
		auto& range = merged_ranges[i];
		// PPSA20298
		const auto size =
		    Libs::LibKernel::Memory::ClampRangeSize(range.base_address, range.RequestedSize());
		range.acquired_end = range.base_address + size;
		std::tie(range.buffer, range.buffer_offset) =
		    cache.ObtainBuffer(range.base_address, size, false);
	}

	// Rebuild slot bindings, offsetting non-empty slots into their acquired merged range.
	PreparedVertexBuffers prepared;
	prepared.count         = static_cast<uint32_t>(vs_input_info.buffers_num);
	vk::Buffer null_buffer = nullptr;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = sizes[i];
		if (size == 0) {
			if (null_buffer == nullptr) {
				null_buffer = cache.GetBuffer(NULL_BUFFER_ID).Handle();
			}
			prepared.buffers[i] = null_buffer;
			prepared.offsets[i] = 0;
			prepared.sizes[i]   = 0;
			continue;
		}

		const auto range = std::find_if(merged_ranges.begin(), merged_ranges.begin() + merged_count,
		                                [&](const VertexBufferRange& value) {
			                                return vertex.addr >= value.base_address &&
			                                       vertex.addr < value.acquired_end;
		                                });
		if (range == merged_ranges.begin() + merged_count) {
			EXIT("vertex buffer address is outside the acquired range: addr=0x%016" PRIx64 "\n",
			     vertex.addr);
		}

		prepared.buffers[i] = range->buffer->Handle();
		prepared.offsets[i] = range->buffer_offset + vertex.addr - range->base_address;
		prepared.sizes[i]   = std::min(size, range->acquired_end - vertex.addr);
	}

	return prepared;
}

static void SetDrawDebugPhase(CommandBuffer& buffer, uint64_t submit_id, const DrawCallInfo& draw,
                              uint32_t phase) {
	buffer.SetDebugInfo(static_cast<uint32_t>(draw.debug_op), submit_id, phase, draw.index_count, 0,
	                    draw.instance_count, draw.first_instance);
}

static bool GetDrawTopology(const HW::UserConfig& ucfg, vk::PrimitiveTopology& topology) {

	topology = vk::PrimitiveTopology::ePointList;

	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kNone: return false;
		case Prospero::PrimitiveType::kPointList:
			topology = vk::PrimitiveTopology::ePointList;
			break;
		case Prospero::PrimitiveType::kLineList: topology = vk::PrimitiveTopology::eLineList; break;
		case Prospero::PrimitiveType::kLineStrip:
			topology = vk::PrimitiveTopology::eLineStrip;
			break;
		case Prospero::PrimitiveType::kTriList:
			topology = vk::PrimitiveTopology::eTriangleList;
			break;
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kPolygon:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		case Prospero::PrimitiveType::kTriStrip:
			topology = vk::PrimitiveTopology::eTriangleStrip;
			break;
		case Prospero::PrimitiveType::kPatch:
			if (!Config::TessellationEnabled()) return false;
			[[fallthrough]];
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy:
			topology = vk::PrimitiveTopology::ePatchList;
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		default: {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("Skipping draw with unknown primitive type: %u\n",
				            static_cast<uint32_t>(ucfg.GetPrimType()));
			}
			return false;
		}
	}

	return true;
}

static bool ResolvePrimitiveRestart(const CommandBuffer& buffer,
                                    const DrawIndexBufferSource& source) {
	const auto control = buffer.GetUserConfig().GetPrimitiveResetControl();
	EXIT_NOT_IMPLEMENTED((control & ~0x3u) != 0);
	if ((control & 0x1u) == 0) {
		return false;
	}
	switch (buffer.GetUserConfig().GetPrimType()) {
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip: break;
		default: return false;
	}

	const auto element_size = source.guest_element_size;
	const auto index_mask   = UINT32_MAX >> ((4 - element_size) * 8);
	const auto reset_index  = buffer.GetRegisters().GetPrimitiveResetIndex();
	if ((control & 0x2u) != 0 && (reset_index & ~index_mask) != 0) {
		return false;
	}
	const auto restart_index = reset_index & index_mask;
	if (restart_index == index_mask) {
		// Use native restart; the 8-bit path widens its marker to 0xffff.
		return true;
	}

	// A game can set a custom reset value without using it in the index buffer.
	// Keep restart off in that case; fail if we actually find the value.
	// Scan before preparing draw resources: readback can restart the command buffer.
	EXIT_NOT_IMPLEMENTED(source.address == 0);
	const auto* indices = reinterpret_cast<const uint8_t*>(source.address);
	for (uint64_t offset = 0; offset < source.size; offset += element_size) {
		uint32_t index = 0;
		std::memcpy(&index, indices + offset, element_size);
		EXIT_NOT_IMPLEMENTED(index == restart_index);
	}
	return false;
}

static void RefreshShaderPrograms(PipelineCache& pipeline_cache, const HW::Context& ctx,
                                  const HW::Shader& sh_ctx, const HW::UserConfig& user_config,
                                  uint32_t color_output_mask, DrawRenderState& state,
	                                  ProgramResolution* ahead, const NativeDrawShaderInfo& native_draw = {}) {
	const auto& vertex_shader_info = sh_ctx.GetVs();
	const auto& pixel_shader_info  = sh_ctx.GetPs();
	const auto& shader_regs        = ctx.GetShaderRegisters();

	state.programs      = {};
	state.ps_input_info = {};
	std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
	    target_export_mapping {};
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		const auto& rt = ctx.GetRenderTarget(slot);
		if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
			target_export_mapping[slot] =
			    TextureGetRenderTargetFormat(rt.info.format, rt.info.channel_type,
			                                 rt.info.channel_order)
			        .export_mapping;
		}
	}
	state.programs = pipeline_cache.GetGraphicsPrograms(
	    vertex_shader_info, pixel_shader_info, shader_regs, ctx, user_config, target_export_mapping,
	    state.ps_active, state.vertex_info, state.ps_input_info, native_draw, ahead);
}

static void RefreshShaders(CommandBuffer& buffer, const DrawCallInfo& draw,
                           uint32_t color_output_mask, DrawRenderState& state) {
	auto& pipeline_cache = buffer.GetContext().GetPipelineCache();
	buffer.GetContext().GetImageHeap().BeginDraw();

	if (draw.IsIndexed()) {
		LogDrawPhase(draw.Name(), "GetGraphicsPrograms");
	}
	NativeDrawShaderInfo native_draw;
	if (draw.native_source != nullptr) {
		native_draw.indexed = draw.native_source->indexed;
		for (uint32_t field = 0; field < 3; ++field) {
			const auto location = draw.native_source->shader_regs[field];
			if (location != Pm4::SH_NOP) native_draw.registers[field] =
			    8u + location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		}
	}
	RefreshShaderPrograms(buffer.GetContext().GetPipelineCache(), buffer.GetRegisters(),
	                      buffer.GetShaders(), buffer.GetUserConfig(), color_output_mask, state,
	                      nullptr, native_draw);
}

static bool PixelShaderActive(const HW::Context& ctx, const HW::Shader& shaders,
                              uint32_t color_output_mask) {
	return shaders.GetPs().ps_regs.data_addr != 0 &&
	       (color_output_mask != 0 ||
	        PixelShaderHasDepthOrCoverageSideEffects(ctx.GetShaderRegisters()));
}

RenderExecutor::ResolvedDraw* RenderExecutor::ResolveDrawAhead(const HW::Context&    context,
                                                               const HW::UserConfig& user_config,
                                                               const HW::Shader&     shaders,
                                                               uint32_t              ring_index) {
	if (user_config.GetPrimType() == Prospero::PrimitiveType::kPatch) {
		return nullptr;
	}
	// As for dispatches: shaders the guest has not registered yet are looked up in order.
	const auto& vs = shaders.GetVs();
	if (!ShaderMapContains({vs.es_regs.data_addr, vs.gs_regs.data_addr, vs.ls_regs.data_addr,
	                        vs.hs_regs.data_addr, shaders.GetPs().ps_regs.data_addr})) {
		return nullptr;
	}
	auto& ring_storage = ring_index == 0 ? m_resolved_ring : m_resolved_ring_second;
	if (ring_storage == nullptr) {
		ring_storage = {new ResolvedDrawRing {}, [](ResolvedDrawRing* ring) { delete ring; }};
	}
	auto& ring = *ring_storage;
	auto& draw = ring.draws[ring.next];
	// The execution thread releases resolutions in order.
	for (Common::SpinWait wait; draw.busy.load(std::memory_order_acquire);) {
		if (!wait.Spin()) {
			std::this_thread::yield();
		}
	}
	// Experiment DrawResolver: each of the two rings holds half as many resolutions, as many in
	// total as one ring without it (the resolutions are large, and more of them did not stay in
	// cache).
	const size_t size = Common::Experiments::Enabled(Common::Experiments::DrawResolver)
	                        ? ResolvedDrawRing::Size / 2
	                        : ResolvedDrawRing::Size;
	ring.next = (ring.next + 1) % size;
	auto& state = draw.storage.state;
	ResetDrawRenderState(state, false);
	draw.programs.Reset();
	const auto color_output_mask = DrawColorOutputMask(context);
	state.ps_active              = PixelShaderActive(context, shaders, color_output_mask);
	RefreshShaderPrograms(m_context.GetPipelineCache(), context, shaders, user_config,
	                      color_output_mask, state, &draw.programs);
	GuestReadLog::NoteResolved(draw.programs.reads);
	if (draw.programs.reads.Failed()) {
		return nullptr;
	}
	// Published to the execution thread with the operation that carries it.
	draw.busy.store(true, std::memory_order_relaxed);
	return &draw;
}

bool RenderExecutor::PrepareDrawRenderState(CommandBuffer& buffer, bool shaders_resolved,
                                            const DrawCallInfo& draw,
                                            uint32_t            render_target_slice_offset,
                                            DrawRenderState&    state) {
	const auto color_output_mask = DrawColorOutputMask(buffer.GetRegisters());
	FrameBreakdown::DrawPrepBegin();
	if (!shaders_resolved) {
		state.ps_active =
		    PixelShaderActive(buffer.GetRegisters(), buffer.GetShaders(), color_output_mask);
		RefreshShaders(buffer, draw, color_output_mask, state);
	}
	if (!state.programs.vertex[0]) return false;
	uint32_t mrt_mask = 0;
	if (state.ps_active) {
		for (const auto& output: state.ps_input_info.stage.program->info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				mrt_mask |= 1u << output.location;
			}
		}
	}
	mrt_mask &= color_output_mask;
	m_render_targets_reused =
	    TryReuseRenderTargets(buffer.GetRegisters(), mrt_mask, render_target_slice_offset, state);
	if (!m_render_targets_reused) {
		state.colors = state.color_info;
		state.depth  = &state.depth_info;
		CaptureRenderTargetKey(buffer.GetRegisters(), mrt_mask, render_target_slice_offset);
		if (draw.IsIndexed()) {
			LogDrawPhase(draw.Name(), "ResolveRenderColorTarget");
		}
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			if ((mrt_mask & (1u << slot)) != 0) {
				ResolveRenderColorTarget(buffer, state.color_info[state.color_count],
				                         render_target_slice_offset, slot);
				if (state.color_info[state.color_count].image_id) {
					state.color_count++;
				}
			}
		}
		if (draw.IsIndexed()) {
			LogDrawPhase(draw.Name(), "ResolveRenderDepthTarget");
		}
		ResolveRenderDepthTarget(buffer, state.depth_info);
	}
	// TODO(PPSA09243): Vulkan passes take one sample count. Where PS5 attachments mix counts,
	// keep those matching the raster count instead of resolving multisampled shadows.
	const auto colors       = std::span {state.color_info, state.color_count};
	const auto pass_samples = state.depth_info.image_id ? state.depth_info.desc.info.samples
	                                                    : state.color_info[0].desc.info.samples;
	if (std::ranges::any_of(colors, [&](const RenderColorInfo& color) {
		    return color.desc.info.samples != pass_samples;
	    })) {
		const auto raster =
		    render_sample_count(buffer.GetRegisters().GetAaConfig().msaa_num_samples);
		const auto dropped = std::ranges::remove_if(colors, [&](const RenderColorInfo& color) {
			return color.desc.info.samples != raster;
		});
		state.color_count -= static_cast<uint32_t>(dropped.size());
		if (state.depth_info.image_id && state.depth_info.desc.info.samples != raster) {
			state.depth_info = {};
		}
		static std::atomic_bool logged = false;
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog(
			    "Warning: dropping attachments whose sample count differs from the raster.\n");
		}
	}


	if (state.color_count == 0 && !state.depth->image_id && !state.ps_active) {
		LogFramebufferSkip(draw.Name(), state.colors[0], *state.depth, buffer, draw.index_count, 0);
		return false;
	}

	return true;
}

static PreparedIndexBuffer PrepareIndexBuffer(CommandBuffer&               buffer,
                                              const DrawIndexBufferSource& source) {
	PreparedIndexBuffer prepared;
	if (source.size == 0) {
		return prepared;
	}
	prepared.type = source.type;
	if (source.host_data != nullptr) {
		auto& stream = buffer.GetContext().GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		prepared.offset = stream.Copy(source.host_data, source.size, 16);
		prepared.buffer = stream.Handle();
	} else {
		auto [buffer_ptr, offset] =
		    buffer.GetContext().GetBufferCache().ObtainBuffer(source.address, source.size, false);
		prepared.buffer = buffer_ptr->Handle();
		prepared.offset = offset;
	}
	return prepared;
}

static void CommitVertexBuffers(CommandRecorder              vk_buffer,
                                const PreparedVertexBuffers& prepared) {
	for (uint32_t i = 0; i < prepared.count; i++) {
		EXIT_IF(prepared.buffers[i] == nullptr);
	}
	if (prepared.count != 0) {
		// Guest descriptor bounds must survive allocation merging in the cache.
		vk_buffer.bindVertexBuffers2(0, prepared.count, prepared.buffers.data(),
		                             prepared.offsets.data(), prepared.sizes.data(), nullptr);
	}
}

static void CommitIndexBuffer(CommandRecorder vk_buffer, const PreparedIndexBuffer& prepared) {
	if (prepared.buffer == nullptr) {
		return;
	}
	vk_buffer.bindIndexBuffer(prepared.buffer, prepared.offset, prepared.type);
}


// Buffer census lane (#316, control) + descriptor
// content witness (#317, control in #318) + PS state
// witness (#318 outfix348):
// #315 branch 2 acquitted g62 (episode-tied burst dumps are
// a sequential index table only); no sampled texture on
// the board_composite draw (pshash 0xf6d59530ca065410)
// holds the rows/logos, so census its buffer inputs.
// Bounded sample only (pure caps in experiments.h): first
// 64 matching draws + first 8 per accepted episode, hard
// session cap 128 lines + 1 cap line + at most 8 counters
// lines = at most 137 added lines by cap arithmetic; no
// rate claim. Definition sits here because DrawCallInfo /
// DrawEmitInfo / DrawIndexBufferSource /
// VertexBufferDescriptorSize are defined below
// LogCompositeCensus; the call site is beside
// LogPanelTraceDraw / LogCompositeCensus in
// ExecutePreparedDraw, after PrepareBindings and
// PrepareGraphicsBindings, before AcquireVertexBuffers /
// PrepareIndexBuffer. Census reads guest descriptors
// only; the #317 witness additionally reads the three
// censused vertex-stage descriptor ranges (v0.0/v0.1/
// v0.2, bounded to censused size, cap 4096) inside
// episode windows via LibKernel::Memory::TryReadBacking
// -- the textureCache paneldump guest-snapshot path,
// which fails closed on unbacked ranges. Never
// ObtainBuffer / FindBuffer (acquiring would perturb
// the binding state being measured) and never a direct
// guest-pointer deref. Descriptor buffers are enumerable via
// PreparedBindings::buffer_sources {address, size} with
// buffers[] host offset/range and buffer_keys[] V# words
// (pipeline/descriptors.h); that struct carries no
// uniform/storage kind field, so desc_kind=na is printed
// and the kind split is a named limitation (REPORT), not
// invented. Storage-image binds stay in the texture
// census; desc[] here is buffer-type descriptors only.
// Own mutex/seq, independent of the PanelTraceDrawWanted
// predicate; PanelTraceProbe bit 61 gates it,
// KYTY_PANELTRACE=0 kills it. Log-only.
struct OutFix332List {
	char   buf[4096] = {};
	size_t off       = 0;
	template <typename... Args>
	void Add(const char* format, Args... args) {
		if (off >= sizeof(buf) - 1) {
			return;
		}
		const int written =
		    std::snprintf(buf + off, sizeof(buf) - off, format, args...);
		if (written < 0 ||
		    static_cast<size_t>(written) >= sizeof(buf) - off) {
			off = sizeof(buf) - 1;
			return;
		}
		off += static_cast<size_t>(written);
	}
};
static void LogOutFix332(const CommandBuffer& buffer, const DrawCallInfo& draw,
                               const DrawEmitInfo& emit,
                               const DrawIndexBufferSource& index_source,
                               bool primitive_restart_enable,
                               const DrawRenderState& state,
                               std::span<const PreparedBindings> vertex_bindings,
                               const PreparedBindings* pixel,
                               std::span<const RenderColorInfo> colors, bool mesh_active,
                               uint64_t tick, uint64_t ps_hash) {
	namespace Exp = Common::Experiments;
	// Predicate first, one compare per draw, then the
	// board_tex + non-panel-RT confirmation (the g71/g62
	// registration triple). The line prints all inputs.
	if (ps_hash != Exp::kPanelG71G62BoardPshash ||
	    !Exp::Enabled(Exp::PanelTraceProbe)) {
		return;
	}
	const bool board_tex        = PanelTraceDrawBoardTexBound(pixel);
	bool       has_nonpanel_rt  = false;
	uint64_t   rt_addr          = 0;
	uint32_t   rt_width         = 0;
	uint32_t   rt_height        = 0;
	uint32_t   rt_slot          = 0;
	for (const auto& color: colors) {
		const auto& rt_info = color.desc.info;
		if (!PanelTraceFamily(PanelTraceDrawFormatCode(rt_info.pixel_format),
		                      rt_info.extent.width, rt_info.extent.height)) {
			has_nonpanel_rt = true;
			if (rt_addr == 0) {
				rt_addr   = rt_info.data.address;
				rt_width  = rt_info.extent.width;
				rt_height = rt_info.extent.height;
				rt_slot   = color.target_slot;
			}
		}
	}
	if (!Exp::PanelTraceOutFix332Wanted(board_tex, has_nonpanel_rt, ps_hash)) {
		return;
	}
	const int64_t now_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count();
	uint64_t   episode   = 0;
	const bool in_window = Exp::PanelTraceEpisodeWindow(now_ms, episode);

	uint64_t key = 0xcbf29ce484222325ull;
	const auto add = [&key](uint64_t value) {
		key = Exp::PanelTraceOutFix332Hash(key, value);
	};

	// Texture slot summary: proves each line is the same
	// draw family #307-#315 censused (s0 g177, s1 g62,
	// s2+s9 g71). Addresses excluded from the signature
	// here (extent class only); buffer addresses below
	// are included -- a rebind is a new signature.
	uint64_t tex_count       = 0;
	uint64_t table_tex_count = 0;
	uint64_t board_tex_addr  = 0;
	bool     slot_g177       = false;
	bool     slot_g62        = false;
	bool     slot_g71_s2     = false;
	bool     slot_g71_s9     = false;
	if (pixel != nullptr) {
		for (size_t i = 0; i < pixel->images.size(); i++) {
			const auto& binding = pixel->images[i];
			if (!binding.image_id) {
				continue;
			}
			++tex_count;
			const auto& info = binding.desc.info;
			const auto  slot = static_cast<int64_t>(i);
			if (PanelTraceBoardClass(
			        PanelTraceDrawFormatCode(info.pixel_format),
			        info.extent.width, info.extent.height) &&
			    board_tex_addr == 0) {
				board_tex_addr = info.data.address;
			}
			slot_g177 = slot_g177 ||
			            Exp::PanelTraceG177Candidate(
			                static_cast<uint32_t>(info.guest_format),
			                info.extent.width, info.extent.height, slot);
			slot_g62 = slot_g62 ||
			           Exp::PanelTraceG62Candidate(
			               static_cast<uint32_t>(info.guest_format),
			               info.extent.width, info.extent.height, slot);
			if (Exp::PanelTraceG71Candidate(
			        static_cast<uint32_t>(info.guest_format),
			        info.extent.width, info.extent.height, slot)) {
				slot_g71_s2 = slot_g71_s2 || slot == 2;
				slot_g71_s9 = slot_g71_s9 || slot == 9;
			}
		}
		for (const auto& binding: pixel->table_images) {
			if (binding.image_id) {
				++table_tex_count;
			}
		}
	}

	const auto& vs_info = state.vertex_info[0];
	const uint64_t vs_hash =
	    vs_info.stage ? vs_info.stage.program->shader_hash : 0;
	const uint64_t prim_type =
	    static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType());
	const auto&    svp = buffer.GetRegisters().GetScreenViewport();
	const auto&    vp  = svp.viewports[0];
	uint64_t       vp_hash = 0xcbf29ce484222325ull;
	const auto     add_vp  = [&vp_hash](uint64_t value) {
		vp_hash = Exp::PanelTraceOutFix332Hash(vp_hash, value);
	};
	uint32_t vp_bits = 0;
	std::memcpy(&vp_bits, &vp.xscale, sizeof(vp_bits));
	add_vp(vp_bits);
	std::memcpy(&vp_bits, &vp.xoffset, sizeof(vp_bits));
	add_vp(vp_bits);
	std::memcpy(&vp_bits, &vp.yscale, sizeof(vp_bits));
	add_vp(vp_bits);
	std::memcpy(&vp_bits, &vp.yoffset, sizeof(vp_bits));
	add_vp(vp_bits);
	add_vp(static_cast<uint32_t>(svp.screen_scissor_left));
	add_vp(static_cast<uint32_t>(svp.screen_scissor_top));
	add_vp(static_cast<uint32_t>(svp.screen_scissor_right));
	add_vp(static_cast<uint32_t>(svp.screen_scissor_bottom));

	add(ps_hash);
	add(vs_hash);
	add(vertex_bindings.size());
	add(mesh_active ? 1u : 0u);
	add(draw.IsIndexed() ? 1u : 0u);
	add(emit.indirect_stage != nullptr ? 1u : 0u);
	add(prim_type);
	add(draw.index_count);
	add(draw.instance_count);
	add(draw.first_instance);
	add(static_cast<uint32_t>(emit.vertex_offset));
	add(emit.first_vertex);
	add(emit.first_instance);
	add(rt_width);
	add(rt_height);
	add(rt_slot);
	add(tex_count);
	add(table_tex_count);
	add(slot_g177 ? 1u : 0u);
	add(slot_g62 ? 1u : 0u);
	add(slot_g71_s2 ? 1u : 0u);
	add(slot_g71_s9 ? 1u : 0u);
	add(vp_hash);

	// Vertex buffers + attributes, stage 0 in full (the
	// fetch surface); other vertex stages contribute
	// counts to the signature. RES_MAX is 32
	// (shader.h); counts are clamped before any walk.
	struct VbEntry {
		int      slot;
		uint64_t addr;
		uint32_t stride;
		uint32_t num_records;
		uint32_t fetch_index;
		uint64_t desc_size;
	};
	struct AttrEntry {
		int      index;
		int      buffer_index;
		uint64_t base48;
		uint64_t offset;
		bool     offset_valid;
		uint32_t raw_format;
		int      register_start;
		int      registers_num;
		uint32_t fetch_index;
		int      attr_id;
		uint32_t fields[4];
	};
	std::array<VbEntry, 8>    vb_entries {};
	size_t                    vb_shown = 0;
	std::array<AttrEntry, 16> attr_entries {};
	size_t                    attr_shown = 0;
	const int vb_num = std::clamp(vs_info.buffers_num, 0,
	                              ShaderVertexInputInfo::RES_MAX);
	const int attr_num = std::clamp(vs_info.resources_num, 0,
	                                ShaderVertexInputInfo::RES_MAX);
	add(static_cast<uint64_t>(vb_num));
	add(static_cast<uint64_t>(attr_num));
	add(vs_info.fetch_embedded ? 1u : 0u);
	add(vs_info.fetch_external ? 1u : 0u);
	for (size_t stage = 0; stage < state.vertex_info.size(); stage++) {
		add(static_cast<uint64_t>(
		    std::clamp(state.vertex_info[stage].buffers_num, 0,
		               ShaderVertexInputInfo::RES_MAX)));
		add(static_cast<uint64_t>(
		    std::clamp(state.vertex_info[stage].resources_num, 0,
		               ShaderVertexInputInfo::RES_MAX)));
	}
	for (int i = 0; i < vb_num; i++) {
		const auto& vb        = vs_info.buffers[i];
		const uint64_t size   = VertexBufferDescriptorSize(i, vs_info);
		add(vb.addr);
		add(vb.stride);
		add(vb.num_records);
		add(vb.fetch_index);
		add(size);
		if (vb_shown < vb_entries.size()) {
			vb_entries[vb_shown++] = {i, vb.addr, vb.stride, vb.num_records,
			                          vb.fetch_index, size};
		}
	}
	for (int i = 0; i < attr_num; i++) {
		const auto& resource = vs_info.resources[i];
		const auto& dst      = vs_info.resources_dst[i];
		const uint64_t base  = resource.Base48();
		uint64_t offset      = 0;
		bool     offset_valid = false;
		if (dst.buffer_index >= 0 && dst.buffer_index < vb_num &&
		    base >= vs_info.buffers[dst.buffer_index].addr) {
			offset       = base - vs_info.buffers[dst.buffer_index].addr;
			offset_valid = true;
		}
		add(static_cast<uint64_t>(dst.buffer_index + 2));
		add(base);
		add(offset);
		add(offset_valid ? 1u : 0u);
		add(resource.RawFormat());
		add(static_cast<uint64_t>(dst.register_start + 2));
		add(static_cast<uint64_t>(dst.registers_num + 2));
		add(dst.fetch_index);
		add(static_cast<uint64_t>(dst.attr_id + 2));
		for (const uint32_t field: resource.fields) {
			add(field);
		}
		if (attr_shown < attr_entries.size()) {
			AttrEntry entry {};
			entry.index          = i;
			entry.buffer_index   = dst.buffer_index;
			entry.base48         = base;
			entry.offset         = offset;
			entry.offset_valid   = offset_valid;
			entry.raw_format     = resource.RawFormat();
			entry.register_start = dst.register_start;
			entry.registers_num  = dst.registers_num;
			entry.fetch_index    = dst.fetch_index;
			entry.attr_id        = dst.attr_id;
			for (size_t f = 0; f < 4; f++) {
				entry.fields[f] = resource.fields[f];
			}
			attr_entries[attr_shown++] = entry;
		}
	}

	// Index buffer + indirect args (descriptors only).
	add(index_source.address);
	add(index_source.size);
	add(static_cast<uint32_t>(index_source.type));
	add(index_source.guest_element_size);
	add(index_source.host_data != nullptr ? 1u : 0u);
	add(primitive_restart_enable ? 1u : 0u);
	uint64_t indirect_args_addr  = 0;
	uint64_t indirect_count_addr = 0;
	uint32_t indirect_stride     = 0;
	uint32_t indirect_max_count  = 0;
	if (emit.indirect_stage != nullptr) {
		indirect_args_addr  = emit.indirect_stage->args_addr;
		indirect_count_addr = emit.indirect_stage->count_addr;
		indirect_stride     = emit.indirect_stage->stride;
		indirect_max_count  = emit.indirect_stage->max_count;
		add(indirect_args_addr);
		add(indirect_count_addr);
		add(indirect_stride);
		add(indirect_max_count);
		add(emit.indirect_stage->indexed ? 1u : 0u);
	}

	// Descriptor buffers per stage (vertex stages + pixel):
	// buffer_sources guest addr/size, buffers[] host
	// offset/range/present, buffer_keys[] V# word hash.
	// Print at most 16 across stages; hash covers all.
	struct DescEntry {
		char       stage_kind;
		uint32_t   stage;
		uint32_t   slot;
		uint64_t   addr;
		uint64_t   size;
		uint64_t   host_offset;
		uint64_t   host_range;
		bool       host_present;
		uint64_t   key_hash;
		vk::Buffer host_buffer {};
	};
	std::array<DescEntry, 16> desc_entries {};
	size_t                    desc_shown = 0;
	uint64_t                  desc_count = 0;
	uint64_t shader_data_count    = 0;
	uint64_t shader_data_hash     = 0xcbf29ce484222325ull;
	uint64_t ps_shader_data_count = 0;
	uint64_t ps_shader_data_hash  = 0xcbf29ce484222325ull;
	const auto census_stage = [&](const PreparedBindings& bindings,
	                              char stage_kind, uint32_t stage,
	                              uint64_t& data_count, uint64_t& data_hash) {
		add(stage_kind);
		add(stage);
		add(bindings.buffer_sources.size());
		add(bindings.buffers.size());
		add(bindings.buffer_keys.size());
		for (size_t i = 0; i < bindings.buffer_sources.size(); i++) {
			const auto& source = bindings.buffer_sources[i];
			uint64_t    host_offset  = 0;
			uint64_t    host_range   = 0;
			bool        host_present = false;
			vk::Buffer  host_buffer {};
			if (i < bindings.buffers.size()) {
				host_offset  = bindings.buffers[i].offset;
				host_range   = bindings.buffers[i].range;
				host_present = bindings.buffers[i].buffer != nullptr;
				host_buffer  = bindings.buffers[i].buffer;
			}
			uint64_t key_hash = 0xcbf29ce484222325ull;
			if (i < bindings.buffer_keys.size()) {
				const auto& value = bindings.buffer_keys[i].value;
				key_hash = Exp::PanelTraceOutFix332Hash(
				    key_hash, value.dword_count);
				const uint32_t dwords =
				    std::min<uint32_t>(value.dword_count, 8u);
				for (uint32_t d = 0; d < dwords; d++) {
					key_hash = Exp::PanelTraceOutFix332Hash(
					    key_hash, value.dwords[d]);
				}
			}
			add(source.address);
			add(source.size);
			add(host_offset);
			add(host_range);
			add(host_present ? 1u : 0u);
			add(key_hash);
			++desc_count;
			if (desc_shown < desc_entries.size()) {
				desc_entries[desc_shown++] = {
				    stage_kind, stage, static_cast<uint32_t>(i),
				    source.address, source.size, host_offset, host_range,
				    host_present, key_hash, host_buffer};
			}
		}
		// Host-only descriptor infos (no guest address):
		// hash offset/range/present so a change cannot
		// hide inside a same-signature suppression.
		const vk::DescriptorBufferInfo* const specials[4] = {
		    &bindings.gds, &bindings.flattened_srt,
		    &bindings.shader_data_buffer, &bindings.shared_memory};
		for (const auto* special: specials) {
			add(special->offset);
			add(special->range);
			add(special->buffer != nullptr ? 1u : 0u);
		}
		data_count = bindings.shader_data.size();
		for (const uint32_t dword: bindings.shader_data) {
			data_hash = Exp::PanelTraceOutFix332Hash(data_hash, dword);
		}
		add(data_count);
		add(data_hash);
	};
	for (size_t stage = 0; stage < vertex_bindings.size(); stage++) {
		uint64_t count = 0;
		uint64_t hash  = 0xcbf29ce484222325ull;
		census_stage(vertex_bindings[stage], 'v',
		             static_cast<uint32_t>(stage), count, hash);
		if (stage == 0) {
			shader_data_count = count;
			shader_data_hash  = hash;
		}
	}
	if (pixel != nullptr) {
		census_stage(*pixel, 'p', 0, ps_shader_data_count,
		             ps_shader_data_hash);
	}

	// Push/user data + samplers: count + hash (raw push
	// dwords already printed by LogPanelTraceDraw).
	uint64_t push_hash = 0xcbf29ce484222325ull;
	if (pixel != nullptr) {
		for (const uint32_t dword: pixel->push_dwords) {
			push_hash = Exp::PanelTraceOutFix332Hash(push_hash, dword);
		}
	}
	add(pixel != nullptr && pixel->push_dwords_valid ? 1u : 0u);
	add(push_hash);
	uint64_t user_data_count    = 0;
	uint64_t user_data_hash     = 0xcbf29ce484222325ull;
	uint64_t ps_user_data_count = 0;
	uint64_t ps_user_data_hash  = 0xcbf29ce484222325ull;
	if (vs_info.stage) {
		user_data_count = vs_info.stage.resources->user_data.size();
		for (const uint32_t dword: vs_info.stage.resources->user_data) {
			user_data_hash =
			    Exp::PanelTraceOutFix332Hash(user_data_hash, dword);
		}
	}
	if (state.ps_input_info.stage) {
		ps_user_data_count =
		    state.ps_input_info.stage.resources->user_data.size();
		for (const uint32_t dword:
		     state.ps_input_info.stage.resources->user_data) {
			ps_user_data_hash =
			    Exp::PanelTraceOutFix332Hash(ps_user_data_hash, dword);
		}
	}
	// #317: user_data/ps_user_data hashes leave the
	// signature key (#316: distinct on all 88 lines,
	// overflow 266750, shape only 3 variants); counts
	// stay in the key, churn is counted separately
	// (NoteUserData below) and printed on the lines.
	add(user_data_count);
	add(ps_user_data_count);
	uint64_t sampler_count    = 0;
	uint64_t sampler_raw_hash = 0xcbf29ce484222325ull;
	if (pixel != nullptr) {
		sampler_count = pixel->samplers.size();
		for (const auto sampler: pixel->samplers) {
			sampler_raw_hash = Exp::PanelTraceOutFix332Hash(
			    sampler_raw_hash,
			    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
			        static_cast<VkSampler>(sampler))));
		}
		sampler_raw_hash = Exp::PanelTraceOutFix332Hash(
		    sampler_raw_hash, pixel->last_samplers.size());
		for (const auto& value: pixel->last_samplers) {
			sampler_raw_hash = Exp::PanelTraceOutFix332Hash(
			    sampler_raw_hash, value.dword_count);
			const uint32_t dwords = std::min<uint32_t>(value.dword_count, 8u);
			for (uint32_t d = 0; d < dwords; d++) {
				sampler_raw_hash = Exp::PanelTraceOutFix332Hash(
				    sampler_raw_hash, value.dwords[d]);
			}
		}
	}
	add(sampler_count);
	add(sampler_raw_hash);

	// #318 PS/sampler/RT state tuple (pure cap state in
	// experiments.h; decision + dump under the census
	// mutex below). Enumerates what is reachable at this
	// hook: ALL pixel image/table bindings (the census
	// above only counts them + slot flags), stage
	// samplers (count/handles/raw S# words already in
	// sampler_raw_hash -- no per-binding sampler exists),
	// descriptor metadata for the unwitnessed inputs
	// (v0.3/v0.4 + p0.0/p0.1/p0.2 from desc_entries), RT
	// identity/view + blend control + write masks per
	// color slot, viewport/scissor hash. Tuple hash
	// EXCLUDES measured churn terms (v0.3 addr/key, push,
	// shader_data/ps_shader_data, user_data hashes --
	// #317 distinct overflow 351798 is that churn);
	// those values are printed in the dump, not hashed,
	// so a tuple change is a state change. Sub-hashes
	// (tex/desc/blend_rt) localize a change. No RT
	// readback, no ObtainBuffer/FindBuffer.
	struct PsTexEntry {
		int64_t  slot;
		int64_t  table;
		uint64_t addr;
		uint64_t size;
		uint32_t width;
		uint32_t height;
		uint32_t guest_fmt;
		uint32_t pix_fmt;
		uint32_t levels;
		uint32_t id_index;
		uint32_t id_generation;
		uint64_t view;
		uint32_t base_level;
		uint32_t level_count;
		uint32_t base_layer;
		uint32_t layer_count;
		uint32_t view_fmt;
		uint32_t desc_type;
		uint32_t layout;
	};
	std::array<PsTexEntry, 16> ps_tex_entries {};
	size_t                     ps_tex_shown = 0;
	uint64_t ps_tex_hash   = 0xcbf29ce484222325ull;
	uint64_t ps_desc_hash  = 0xcbf29ce484222325ull;
	uint64_t ps_blend_hash = 0xcbf29ce484222325ull;
	const auto ps_add = [](uint64_t& hash, uint64_t value) {
		hash = Exp::PanelTraceOutFix332Hash(hash, value);
	};
	if (pixel != nullptr) {
		const auto ps_consider = [&](const TextureBinding& binding,
		                             int64_t slot, int64_t table) {
			if (!binding.image_id) {
				return;
			}
			const auto& info      = binding.desc.info;
			const auto& view_info = binding.desc.view_info;
			const uint64_t view   = static_cast<uint64_t>(
			    reinterpret_cast<uintptr_t>(
			        static_cast<VkImageView>(binding.image_view)));
			ps_add(ps_tex_hash, static_cast<uint64_t>(slot + 2));
			ps_add(ps_tex_hash, static_cast<uint64_t>(table + 2));
			ps_add(ps_tex_hash, info.data.address);
			ps_add(ps_tex_hash, info.data.size);
			ps_add(ps_tex_hash, info.extent.width);
			ps_add(ps_tex_hash, info.extent.height);
			ps_add(ps_tex_hash,
			       static_cast<uint32_t>(info.guest_format));
			ps_add(ps_tex_hash,
			       static_cast<uint32_t>(info.pixel_format));
			ps_add(ps_tex_hash, info.resources.levels);
			ps_add(ps_tex_hash, binding.image_id.index);
			ps_add(ps_tex_hash, binding.image_id.generation);
			ps_add(ps_tex_hash, view_info.base_level);
			ps_add(ps_tex_hash, view_info.level_count);
			ps_add(ps_tex_hash, view_info.base_layer);
			ps_add(ps_tex_hash, view_info.layer_count);
			ps_add(ps_tex_hash,
			       static_cast<uint32_t>(view_info.format));
			ps_add(ps_tex_hash,
			       static_cast<uint32_t>(binding.desc.type));
			ps_add(ps_tex_hash,
			       static_cast<uint32_t>(binding.layout));
			if (ps_tex_shown < ps_tex_entries.size()) {
				ps_tex_entries[ps_tex_shown++] = {
				    slot,
				    table,
				    info.data.address,
				    info.data.size,
				    info.extent.width,
				    info.extent.height,
				    static_cast<uint32_t>(info.guest_format),
				    static_cast<uint32_t>(info.pixel_format),
				    info.resources.levels,
				    binding.image_id.index,
				    binding.image_id.generation,
				    view,
				    view_info.base_level,
				    view_info.level_count,
				    view_info.base_layer,
				    view_info.layer_count,
				    static_cast<uint32_t>(view_info.format),
				    static_cast<uint32_t>(binding.desc.type),
				    static_cast<uint32_t>(binding.layout)};
			}
		};
		for (size_t i = 0; i < pixel->images.size(); i++) {
			ps_consider(pixel->images[i], static_cast<int64_t>(i), -1);
		}
		for (size_t k = 0; k < pixel->table_images.size(); k++) {
			ps_consider(pixel->table_images[k], -1,
			            k < pixel->table_roots.size()
			                ? static_cast<int64_t>(
			                      pixel->table_roots[k])
			                : -1);
		}
	}
	// Unwitnessed descriptor inputs only: v0.3 (churn
	// addr -- size/host hashed, addr/key printed not
	// hashed), v0.4 (25.6 MB static atlas-class), p0.0
	// (two/three size variants), p0.1, p0.2.
	for (size_t i = 0; i < desc_shown; i++) {
		const auto& entry = desc_entries[i];
		const bool  ps_desc =
		    (entry.stage_kind == 'p' && entry.stage == 0) ||
		    (entry.stage_kind == 'v' && entry.stage == 0 &&
		     (entry.slot == 3 || entry.slot == 4));
		if (!ps_desc) {
			continue;
		}
		ps_add(ps_desc_hash, entry.stage_kind);
		ps_add(ps_desc_hash, entry.slot);
		ps_add(ps_desc_hash, entry.size);
		ps_add(ps_desc_hash, entry.host_offset);
		ps_add(ps_desc_hash, entry.host_range);
		ps_add(ps_desc_hash, entry.host_present ? 1u : 0u);
		if (!(entry.stage_kind == 'v' && entry.slot == 3)) {
			ps_add(ps_desc_hash, entry.addr);
			ps_add(ps_desc_hash, entry.key_hash);
		}
	}
	const auto&    ps_ctx       = buffer.GetRegisters();
	const uint64_t ps_rt_mask   = ps_ctx.GetRenderTargetMask();
	const uint64_t ps_cb_mask =
	    ps_ctx.GetShaderRegisters().m_cbShaderMask;
	ps_add(ps_blend_hash, ps_rt_mask);
	ps_add(ps_blend_hash, ps_cb_mask);
	ps_add(ps_blend_hash, colors.size());
	for (const auto& color: colors) {
		const auto& rt_info = color.desc.info;
		const auto& blend   = ps_ctx.GetBlendControl(color.target_slot);
		ps_add(ps_blend_hash, color.target_slot);
		ps_add(ps_blend_hash, rt_info.data.address);
		ps_add(ps_blend_hash, rt_info.data.size);
		ps_add(ps_blend_hash, rt_info.extent.width);
		ps_add(ps_blend_hash, rt_info.extent.height);
		ps_add(ps_blend_hash,
		       static_cast<uint32_t>(rt_info.pixel_format));
		ps_add(ps_blend_hash,
		       static_cast<uint32_t>(rt_info.guest_format));
		ps_add(ps_blend_hash, color.guest_mip_level);
		ps_add(ps_blend_hash, color.guest_array_layer);
		ps_add(ps_blend_hash, color.desc.view_info.base_level);
		ps_add(ps_blend_hash, color.desc.view_info.base_layer);
		ps_add(ps_blend_hash,
		       static_cast<uint32_t>(color.desc.view_info.format));
		ps_add(ps_blend_hash, color.image_id.index);
		ps_add(ps_blend_hash, color.image_id.generation);
		ps_add(ps_blend_hash, blend.enable ? 1u : 0u);
		ps_add(ps_blend_hash, blend.color_srcblend);
		ps_add(ps_blend_hash, blend.color_comb_fcn);
		ps_add(ps_blend_hash, blend.color_destblend);
		ps_add(ps_blend_hash, blend.alpha_srcblend);
		ps_add(ps_blend_hash, blend.alpha_comb_fcn);
		ps_add(ps_blend_hash, blend.alpha_destblend);
		ps_add(ps_blend_hash, blend.separate_alpha_blend ? 1u : 0u);
		ps_add(ps_blend_hash,
		       state.ps_input_info
		           .target_output_mode[color.target_slot]);
	}
	uint64_t ps_tuple_hash = 0xcbf29ce484222325ull;
	ps_add(ps_tuple_hash, ps_hash);
	ps_add(ps_tuple_hash, vs_hash);
	ps_add(ps_tuple_hash, prim_type);
	ps_add(ps_tuple_hash, vp_hash);
	ps_add(ps_tuple_hash, tex_count);
	ps_add(ps_tuple_hash, table_tex_count);
	ps_add(ps_tuple_hash, desc_count);
	ps_add(ps_tuple_hash, sampler_count);
	ps_add(ps_tuple_hash, sampler_raw_hash);
	ps_add(ps_tuple_hash, ps_tex_hash);
	ps_add(ps_tuple_hash, ps_desc_hash);
	ps_add(ps_tuple_hash, ps_blend_hash);

	static std::mutex                     outfix_mutex;
	static Exp::PanelTraceOutFix332State outfix;
	static Exp::PanelTraceOutFix332WitnessState outfix_witness;
	static Exp::PanelTraceOutFix332PsState outfix_ps;
	std::lock_guard                       lock {outfix_mutex};
	const auto decision = outfix.Offer(
	    key, episode, in_window, static_cast<uint64_t>(vb_num),
	    static_cast<uint64_t>(attr_num), desc_count);
	// #317 content witness, same predicate/mutex as the
	// census: hash v0.0/v0.1/v0.2 on matching draws inside
	// the published episode window (cap 512 evals/episode),
	// dump hex on hash change or variant-at-burst-offset
	// (cap 3/episode/range, 72/session; pure state in
	// experiments.h). Ranges come from desc_entries (the
	// censused buffer_sources), bounded to censused size;
	// guest bytes via TryReadBacking only -- no
	// ObtainBuffer/FindBuffer, no direct guest deref. A
	// refused read or oversize range is counted on the
	// counters line, never dumped and never acquitted.
	outfix.NoteUserData(user_data_hash, ps_user_data_hash);
	uint64_t wit_episode   = 0;
	int64_t  wit_accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(wit_episode, wit_accept_ms);
	const int64_t wit_ms =
	    wit_accept_ms >= 0 ? now_ms - wit_accept_ms : -1;
	if (in_window && wit_episode == episode &&
	    outfix_witness.WantHash(episode, wit_ms)) {
		for (size_t i = 0; i < desc_shown; i++) {
			const auto& entry = desc_entries[i];
			if (entry.stage_kind != 'v' || entry.stage != 0 ||
			    entry.slot >= Exp::kPanelOutFix332RangeCount) {
				continue;
			}
			std::array<uint8_t, Exp::kPanelOutFix332MaxRangeSize>
			    bytes {};
			const bool size_ok =
			    entry.size != 0 && entry.size <= bytes.size();
			const bool read_ok =
			    size_ok && entry.addr != 0 &&
			    LibKernel::Memory::TryReadBacking(
			        entry.addr, bytes.data(), entry.size);
			const uint64_t content_hash =
			    read_ok ? Exp::PanelTraceOutFix332ContentHash(
			                  bytes.data(), entry.size)
			            : 0;
			const auto wit = outfix_witness.Offer(
			    episode, wit_ms, entry.slot, entry.size,
			    content_hash, read_ok);
			if (!wit.dump) {
				continue;
			}
			std::string hex;
			hex.reserve(static_cast<size_t>(entry.size) * 2);
			static constexpr char kHex[] = "0123456789abcdef";
			for (uint64_t b = 0; b < entry.size; b++) {
				hex.push_back(kHex[bytes[b] >> 4u]);
				hex.push_back(kHex[bytes[b] & 0xfu]);
			}
			std::printf(
			    "NHL27PANELTRACE: src=draw outfix348-dump "
			    "outfix348=1 wit_seq=%llu episode=%llu "
			    "range=v0.%u addr=0x%llx size=%llu "
			    "index_count=%u reason=%s hash=0x%016llx "
			    "ms=%lld matching=%llu hex=%s\n",
			    static_cast<unsigned long long>(
			        outfix_witness.total_dumps),
			    static_cast<unsigned long long>(episode),
			    entry.slot,
			    static_cast<unsigned long long>(entry.addr),
			    static_cast<unsigned long long>(entry.size),
			    draw.index_count,
			    Exp::PanelTraceOutFix332WitnessReasonName(
			        wit.reason),
			    static_cast<unsigned long long>(content_hash),
			    static_cast<long long>(wit_ms),
			    static_cast<unsigned long long>(outfix.matching),
			    hex.c_str());
			std::fflush(stdout);
		}
	}

	// #318 PS state witness, same predicate/mutex/window
	// as the buffer witness above (kept as control):
	// hash-first cap 512/episode, dump full tuple on
	// tuple change (per variant class) or variant-at-
	// burst-offset, cap 3/episode, 72/session. Churn
	// terms (push/shader_data/user_data hashes, v0.3
	// addr/key in desc list) are printed, not hashed.
	// No RT readback in this probe.
	if (in_window && wit_episode == episode &&
	    outfix_ps.WantHash(episode, wit_ms)) {
		const auto ps_wit = outfix_ps.Offer(
		    episode, wit_ms, draw.index_count, ps_tuple_hash);
		if (ps_wit.dump) {
			OutFix332List ps_tex_list;
			for (size_t i = 0; i < ps_tex_shown; i++) {
				const auto& entry = ps_tex_entries[i];
				ps_tex_list.Add(
				    "%ss%lld:t%lld:%llx:%llu:%ux%u:g%u:p%u:L%u:"
				    "id%u:%u:v%llx:bl%u,lc%u,ba%u,la%u:vf%u:"
				    "dt%u:lay%u",
				    i == 0 ? "" : ",",
				    static_cast<long long>(entry.slot),
				    static_cast<long long>(entry.table),
				    static_cast<unsigned long long>(entry.addr),
				    static_cast<unsigned long long>(entry.size),
				    entry.width, entry.height, entry.guest_fmt,
				    entry.pix_fmt, entry.levels, entry.id_index,
				    entry.id_generation,
				    static_cast<unsigned long long>(entry.view),
				    entry.base_level, entry.level_count,
				    entry.base_layer, entry.layer_count,
				    entry.view_fmt, entry.desc_type, entry.layout);
			}
			OutFix332List ps_desc_list;
			bool               ps_desc_first = true;
			for (size_t i = 0; i < desc_shown; i++) {
				const auto& entry = desc_entries[i];
				const bool  ps_desc =
				    (entry.stage_kind == 'p' &&
				     entry.stage == 0) ||
				    (entry.stage_kind == 'v' &&
				     entry.stage == 0 &&
				     (entry.slot == 3 || entry.slot == 4));
				if (!ps_desc) {
					continue;
				}
				ps_desc_list.Add(
				    "%s%c%u.%u:%llx:%llu:host%llu+%llu/%u:"
				    "key%016llx",
				    ps_desc_first ? "" : ",", entry.stage_kind,
				    entry.stage, entry.slot,
				    static_cast<unsigned long long>(entry.addr),
				    static_cast<unsigned long long>(entry.size),
				    static_cast<unsigned long long>(
				        entry.host_offset),
				    static_cast<unsigned long long>(
				        entry.host_range),
				    entry.host_present ? 1u : 0u,
				    static_cast<unsigned long long>(
				        entry.key_hash));
				ps_desc_first = false;
			}
			OutFix332List ps_blend_list;
			for (size_t i = 0; i < colors.size(); i++) {
				const auto& color   = colors[i];
				const auto& rt_info = color.desc.info;
				const auto& blend =
				    ps_ctx.GetBlendControl(color.target_slot);
				ps_blend_list.Add(
				    "%sslot%u:rt%llx:%llu:%ux%u:p%u:g%u:mip%u:"
				    "layer%u:vb%u,%u:vf%u:id%u:%u:blend%u,%u,%u,"
				    "%u,%u,%u,%u,%u:export%u",
				    i == 0 ? "" : ",", color.target_slot,
				    static_cast<unsigned long long>(
				        rt_info.data.address),
				    static_cast<unsigned long long>(
				        rt_info.data.size),
				    rt_info.extent.width, rt_info.extent.height,
				    static_cast<uint32_t>(rt_info.pixel_format),
				    static_cast<uint32_t>(rt_info.guest_format),
				    color.guest_mip_level,
				    color.guest_array_layer,
				    color.desc.view_info.base_level,
				    color.desc.view_info.base_layer,
				    static_cast<uint32_t>(
				        color.desc.view_info.format),
				    color.image_id.index,
				    color.image_id.generation,
				    blend.enable ? 1u : 0u, blend.color_srcblend,
				    blend.color_comb_fcn, blend.color_destblend,
				    blend.alpha_srcblend, blend.alpha_comb_fcn,
				    blend.alpha_destblend,
				    blend.separate_alpha_blend ? 1u : 0u,
				    state.ps_input_info
				        .target_output_mode[color.target_slot]);
			}
			std::printf(
			    "NHL27PANELTRACE: src=draw outfix348-psdump "
			    "outfix348=1 ps_seq=%llu episode=%llu "
			    "index_count=%u reason=%s ms=%lld matching=%llu "
			    "tuple=0x%016llx tex_hash=0x%016llx "
			    "desc_hash=0x%016llx blend_hash=0x%016llx "
			    "sampler_hash=0x%016llx samplers=%llu "
			    "tex_count=%llu table_tex=%llu desc_count=%llu "
			    "rt_mask=0x%llx cb_mask=0x%llx vp_hash=0x%016llx "
			    "push=%u:0x%016llx:%08x,%08x,%08x,%08x,%08x,%08x,"
			    "%08x,%08x shader_data=%llu:0x%016llx "
			    "ps_shader_data=%llu:0x%016llx "
			    "user_data=%llu:0x%016llx "
			    "ps_user_data=%llu:0x%016llx tex=[%s] "
			    "desc=[%s] blend=[%s]\n",
			    static_cast<unsigned long long>(
			        outfix_ps.total_dumps),
			    static_cast<unsigned long long>(episode),
			    draw.index_count,
			    Exp::PanelTraceOutFix332PsReasonName(
			        ps_wit.reason),
			    static_cast<long long>(wit_ms),
			    static_cast<unsigned long long>(outfix.matching),
			    static_cast<unsigned long long>(ps_tuple_hash),
			    static_cast<unsigned long long>(ps_tex_hash),
			    static_cast<unsigned long long>(ps_desc_hash),
			    static_cast<unsigned long long>(ps_blend_hash),
			    static_cast<unsigned long long>(sampler_raw_hash),
			    static_cast<unsigned long long>(sampler_count),
			    static_cast<unsigned long long>(tex_count),
			    static_cast<unsigned long long>(table_tex_count),
			    static_cast<unsigned long long>(desc_count),
			    static_cast<unsigned long long>(ps_rt_mask),
			    static_cast<unsigned long long>(ps_cb_mask),
			    static_cast<unsigned long long>(vp_hash),
			    pixel != nullptr && pixel->push_dwords_valid ? 1u : 0u,
			    static_cast<unsigned long long>(push_hash),
			    pixel != nullptr ? pixel->push_dwords[0] : 0u,
			    pixel != nullptr ? pixel->push_dwords[1] : 0u,
			    pixel != nullptr ? pixel->push_dwords[2] : 0u,
			    pixel != nullptr ? pixel->push_dwords[3] : 0u,
			    pixel != nullptr ? pixel->push_dwords[4] : 0u,
			    pixel != nullptr ? pixel->push_dwords[5] : 0u,
			    pixel != nullptr ? pixel->push_dwords[6] : 0u,
			    pixel != nullptr ? pixel->push_dwords[7] : 0u,
			    static_cast<unsigned long long>(shader_data_count),
			    static_cast<unsigned long long>(shader_data_hash),
			    static_cast<unsigned long long>(ps_shader_data_count),
			    static_cast<unsigned long long>(ps_shader_data_hash),
			    static_cast<unsigned long long>(user_data_count),
			    static_cast<unsigned long long>(user_data_hash),
			    static_cast<unsigned long long>(ps_user_data_count),
			    static_cast<unsigned long long>(ps_user_data_hash),
			    ps_tex_list.buf, ps_desc_list.buf,
			    ps_blend_list.buf);
			std::fflush(stdout);
		}
	}

	// #321: same-eval CPU-backing v0.4 chunk stash, filled
	// by the big lane below (range 1) so the GPU lane can
	// compare GPU vs CPU chunk-by-chunk with no second
	// 25.6 MB CPU read. Static arrays, census mutex.
	static std::array<uint64_t, Exp::kPanelOutFix332Chunks>
	    cpu_v04_hash {};
	static std::array<uint64_t, Exp::kPanelOutFix332Chunks>
	    cpu_v04_nonzero {};
	static std::array<bool, Exp::kPanelOutFix332Chunks>
	    cpu_v04_readok {};
	bool     cpu_v04_valid          = false;
	uint64_t cpu_v04_total_hash     = 0;
	uint64_t cpu_v04_nonzero_chunks = 0;
	uint64_t cpu_v04_read_fail      = 0;
	// #320 big descriptor-buffer witness, same predicate/
	// mutex/window as the witnesses above (all kept as
	// control): burst-only evals at 0/600/1800 ms inside
	// the episode window (cap 3/episode, 24/session),
	// 4 KiB chunk hashes over v0.3/v0.4/p0.0 read in
	// 64 KiB blocks via TryReadBacking only -- no
	// ObtainBuffer/FindBuffer, no direct guest deref.
	// Summary per range per eval + bounded hex specimens
	// (changed chunks, else nonzero; spaced, cap 16/range
	// at eval 0, 4/range later). Oversize refused unread,
	// missing range named; neither is ever acquitted.
	static Exp::PanelTraceOutFix332BigState outfix_big;
	const int64_t big_eval =
	    in_window && wit_episode == episode
	        ? outfix_big.WantEval(episode, wit_ms)
	        : -1;
	if (big_eval >= 0) {
		static std::array<uint8_t, Exp::kPanelOutFix332BigBlockSize>
		    big_block {};
		static std::array<uint64_t, Exp::kPanelOutFix332BigMaxChunks>
		    big_hash {};
		static std::array<uint64_t, Exp::kPanelOutFix332BigMaxChunks>
		    big_nonzero {};
		static std::array<bool, Exp::kPanelOutFix332BigMaxChunks>
		    big_readok {};
		static std::array<bool, Exp::kPanelOutFix332BigMaxChunks>
		    big_flagged {};
		bool big_found[Exp::kPanelOutFix332BigRangeCount] {};
		for (size_t i = 0; i < desc_shown; i++) {
			const auto& entry = desc_entries[i];
			const int64_t range_id =
			    Exp::PanelTraceOutFix332BigRangeId(
			        entry.stage_kind, entry.stage, entry.slot);
			if (range_id < 0) {
				continue;
			}
			const uint64_t range =
			    static_cast<uint64_t>(range_id);
			big_found[range] = true;
			if (entry.size == 0 ||
			    entry.size >
			        Exp::PanelTraceOutFix332BigMaxSize(range) ||
			    entry.addr == 0) {
				++outfix_big.oversize;
				std::printf(
				    "NHL27PANELTRACE: src=draw outfix348-bigskip "
				    "episode=%llu eval=%lld range=%s "
				    "addr=0x%llx size=%llu reason=oversize "
				    "ms=%lld matching=%llu\n",
				    static_cast<unsigned long long>(episode),
				    static_cast<long long>(big_eval),
				    Exp::PanelTraceOutFix332BigRangeName(range),
				    static_cast<unsigned long long>(entry.addr),
				    static_cast<unsigned long long>(entry.size),
				    static_cast<long long>(wit_ms),
				    static_cast<unsigned long long>(
				        outfix.matching));
				std::fflush(stdout);
				continue;
			}
			if (!Exp::PanelTraceOutFix332BigSizeExpected(
			        range, entry.size)) {
				++outfix_big.unexpected_size;
			}
			const uint64_t chunks =
			    Exp::PanelTraceOutFix332BigChunkCount(entry.size);
			uint64_t read_fail_chunks = 0;
			for (uint64_t offset = 0; offset < entry.size;
			     offset += Exp::kPanelOutFix332BigBlockSize) {
				const uint64_t block_len = std::min<uint64_t>(
				    Exp::kPanelOutFix332BigBlockSize,
				    entry.size - offset);
				const bool block_ok =
				    LibKernel::Memory::TryReadBacking(
				        entry.addr + offset, big_block.data(),
				        block_len);
				const uint64_t first_chunk =
				    offset / Exp::kPanelOutFix332BigChunkSize;
				const uint64_t block_chunks =
				    Exp::PanelTraceOutFix332BigChunkCount(
				        block_len);
				for (uint64_t c = 0; c < block_chunks; c++) {
					const uint64_t chunk = first_chunk + c;
					const uint64_t chunk_off =
					    c * Exp::kPanelOutFix332BigChunkSize;
					const uint64_t chunk_len =
					    std::min<uint64_t>(
					        Exp::kPanelOutFix332BigChunkSize,
					        block_len - chunk_off);
					big_readok[chunk] = block_ok;
					if (!block_ok) {
						big_hash[chunk]    = 0;
						big_nonzero[chunk] = 0;
						++read_fail_chunks;
						continue;
					}
					const auto stats =
					    Exp::PanelTraceOutFix332ChunkHash(
					        big_block.data() + chunk_off,
					        chunk_len);
					big_hash[chunk]    = stats.hash;
					big_nonzero[chunk] = stats.nonzero_words;
				}
			}
			uint64_t nonzero_chunks = 0;
			uint64_t nonzero_words  = 0;
			int64_t  first_nonzero  = -1;
			int64_t  last_nonzero   = -1;
			uint64_t total_hash     = 0xcbf29ce484222325ull;
			total_hash = Exp::PanelTraceOutFix332Hash(
			    total_hash, entry.size);
			for (uint64_t c = 0; c < chunks; c++) {
				total_hash = Exp::PanelTraceOutFix332Hash(
				    total_hash, big_hash[c]);
				if (big_readok[c] && big_nonzero[c] > 0) {
					++nonzero_chunks;
					nonzero_words += big_nonzero[c];
					if (first_nonzero < 0) {
						first_nonzero =
						    static_cast<int64_t>(c);
					}
					last_nonzero = static_cast<int64_t>(c);
				}
			}
			const bool have_baseline =
			    outfix_big.baseline_valid[range];
			uint64_t changed_count = 0;
			int64_t  first_changed = -1;
			int64_t  last_changed  = -1;
			for (uint64_t c = 0; c < chunks; c++) {
				bool changed = false;
				if (have_baseline && big_readok[c] &&
				    c < outfix_big.baseline_chunks[range] &&
				    outfix_big.baseline_readok[range][c]) {
					changed =
					    big_hash[c] !=
					    outfix_big.baseline_hash[range][c];
				}
				big_flagged[c] = changed;
				if (changed) {
					++changed_count;
					if (first_changed < 0) {
						first_changed =
						    static_cast<int64_t>(c);
					}
					last_changed = static_cast<int64_t>(c);
				}
			}
			const bool specimen_changed =
			    have_baseline && changed_count > 0;
			if (!specimen_changed) {
				for (uint64_t c = 0; c < chunks; c++) {
					big_flagged[c] =
					    big_readok[c] && big_nonzero[c] > 0;
				}
			}
			uint64_t specimens[Exp::kPanelOutFix332BigSpecimenCapFirst] {};
			const uint64_t specimen_cap =
			    big_eval == 0
			        ? Exp::kPanelOutFix332BigSpecimenCapFirst
			        : Exp::kPanelOutFix332BigSpecimenCapLater;
			const uint64_t specimen_count =
			    Exp::PanelTraceOutFix332SelectSpecimens(
			        big_flagged.data(), chunks, specimen_cap,
			        specimens,
			        Exp::kPanelOutFix332BigSpecimenCapFirst);
			if (range == 1 &&
			    chunks == Exp::kPanelOutFix332Chunks) {
				cpu_v04_valid          = true;
				cpu_v04_total_hash     = total_hash;
				cpu_v04_nonzero_chunks = nonzero_chunks;
				cpu_v04_read_fail      = read_fail_chunks;
				for (uint64_t c = 0; c < chunks; c++) {
					cpu_v04_hash[c]    = big_hash[c];
					cpu_v04_nonzero[c] = big_nonzero[c];
					cpu_v04_readok[c]  = big_readok[c];
				}
			}
			outfix_big.changed_chunks += changed_count;
			outfix_big.read_fail_chunks += read_fail_chunks;
			++outfix_big.summaries;
			std::printf(
			    "NHL27PANELTRACE: src=draw outfix348-bigsum "
			    "outfix348=1 episode=%llu eval=%lld range=%s "
			    "addr=0x%llx size=%llu index_count=%u ms=%lld "
			    "matching=%llu chunks=%llu nonzero_chunks=%llu "
			    "zero_chunks=%llu nonzero_words=%llu "
			    "first_nonzero=%lld last_nonzero=%lld "
			    "total_hash=0x%016llx baseline=%u "
			    "baseline_episode=%llu addr_changed=%u "
			    "size_changed=%u changed_chunks=%llu "
			    "first_changed=%lld last_changed=%lld "
			    "read_fail_chunks=%llu specimens=%llu "
			    "specimen_kind=%s\n",
			    static_cast<unsigned long long>(episode),
			    static_cast<long long>(big_eval),
			    Exp::PanelTraceOutFix332BigRangeName(range),
			    static_cast<unsigned long long>(entry.addr),
			    static_cast<unsigned long long>(entry.size),
			    draw.index_count,
			    static_cast<long long>(wit_ms),
			    static_cast<unsigned long long>(outfix.matching),
			    static_cast<unsigned long long>(chunks),
			    static_cast<unsigned long long>(nonzero_chunks),
			    static_cast<unsigned long long>(
			        chunks - read_fail_chunks - nonzero_chunks),
			    static_cast<unsigned long long>(nonzero_words),
			    static_cast<long long>(first_nonzero),
			    static_cast<long long>(last_nonzero),
			    static_cast<unsigned long long>(total_hash),
			    have_baseline ? 1u : 0u,
			    static_cast<unsigned long long>(
			        outfix_big.baseline_episode[range]),
			    have_baseline &&
			            outfix_big.baseline_addr[range] != entry.addr
			        ? 1u
			        : 0u,
			    have_baseline &&
			            outfix_big.baseline_size[range] != entry.size
			        ? 1u
			        : 0u,
			    static_cast<unsigned long long>(changed_count),
			    static_cast<long long>(first_changed),
			    static_cast<long long>(last_changed),
			    static_cast<unsigned long long>(read_fail_chunks),
			    static_cast<unsigned long long>(specimen_count),
			    specimen_changed ? "changed" : "nonzero");
			std::fflush(stdout);
			for (uint64_t s = 0; s < specimen_count; s++) {
				const uint64_t chunk = specimens[s];
				const uint64_t chunk_off =
				    chunk * Exp::kPanelOutFix332BigChunkSize;
				const uint64_t chunk_len = std::min<uint64_t>(
				    Exp::kPanelOutFix332BigChunkSize,
				    entry.size - chunk_off);
				static std::array<
				    uint8_t, Exp::kPanelOutFix332BigChunkSize>
				    big_chunk {};
				const bool chunk_ok =
				    LibKernel::Memory::TryReadBacking(
				        entry.addr + chunk_off, big_chunk.data(),
				        chunk_len);
				const uint64_t chunk_hash =
				    chunk_ok
				        ? Exp::PanelTraceOutFix332ChunkHash(
				              big_chunk.data(), chunk_len)
				              .hash
				        : 0;
				if (!chunk_ok) {
					++outfix_big.specimen_read_fail;
				}
				++outfix_big.specimen_dumps;
				std::string hex;
				if (chunk_ok) {
					hex.reserve(
					    static_cast<size_t>(chunk_len) * 2);
					static constexpr char kHex[] =
					    "0123456789abcdef";
					for (uint64_t b = 0; b < chunk_len; b++) {
						hex.push_back(
						    kHex[big_chunk[b] >> 4u]);
						hex.push_back(
						    kHex[big_chunk[b] & 0xfu]);
					}
				}
				std::printf(
				    "NHL27PANELTRACE: src=draw outfix348-bigchunk "
				    "outfix348=1 episode=%llu eval=%lld "
				    "range=%s chunk=%llu offset=%llu "
				    "chunk_len=%llu hash=0x%016llx "
				    "scan_hash=0x%016llx hash_match=%u "
				    "read_ok=%u nonzero_words=%llu hex=%s\n",
				    static_cast<unsigned long long>(episode),
				    static_cast<long long>(big_eval),
				    Exp::PanelTraceOutFix332BigRangeName(range),
				    static_cast<unsigned long long>(chunk),
				    static_cast<unsigned long long>(chunk_off),
				    static_cast<unsigned long long>(chunk_len),
				    static_cast<unsigned long long>(chunk_hash),
				    static_cast<unsigned long long>(
				        big_hash[chunk]),
				    chunk_ok && chunk_hash == big_hash[chunk]
				        ? 1u
				        : 0u,
				    chunk_ok ? 1u : 0u,
				    static_cast<unsigned long long>(
				        big_nonzero[chunk]),
				    hex.c_str());
				std::fflush(stdout);
			}
			if (big_eval == 0) {
				outfix_big.baseline_valid[range]   = true;
				outfix_big.baseline_episode[range] = episode;
				outfix_big.baseline_addr[range]    = entry.addr;
				outfix_big.baseline_size[range]    = entry.size;
				outfix_big.baseline_chunks[range]  = chunks;
				for (uint64_t c = 0; c < chunks; c++) {
					outfix_big.baseline_hash[range][c] =
					    big_hash[c];
					outfix_big.baseline_readok[range][c] =
					    big_readok[c];
				}
			}
		}
		for (uint64_t range = 0;
		     range < Exp::kPanelOutFix332BigRangeCount; range++) {
			if (big_found[range]) {
				continue;
			}
			++outfix_big.missing;
			std::printf(
			    "NHL27PANELTRACE: src=draw outfix348-bigskip "
			    "episode=%llu eval=%lld range=%s "
			    "reason=missing ms=%lld matching=%llu\n",
			    static_cast<unsigned long long>(episode),
			    static_cast<long long>(big_eval),
			    Exp::PanelTraceOutFix332BigRangeName(range),
			    static_cast<long long>(wit_ms),
			    static_cast<unsigned long long>(outfix.matching));
			std::fflush(stdout);
		}
	}

	// #321 GPU-side v0.4 witness, same predicate/mutex/
	// window as the lanes above (all kept as control):
	// burst-only evals at 0/600/1800 ms (cap 3/episode,
	// 24/session, single-flight). The bound host buffer
	// range is copied pre-draw (this hook runs after
	// PrepareBindings/PrepareGraphicsBindings, before
	// CommitBindings) into a dedicated Download buffer;
	// barriers + copy mirror DownloadBufferMemory, the
	// hash/compare/specimens run in a DeferHostOperation
	// (paneldump pattern) -- no synchronous wait, no
	// ObtainBuffer/FindBuffer. A skip (missing/drift/
	// busy/dst_small) is named and counted, never
	// acquitted. gpurecord proves bind+record at record
	// time; gpusum/gpuchunk land when the tick completes.
	static Exp::PanelTraceOutFix332GpuState outfix_gpu;
	static std::atomic<bool>             outfix_gpu_busy {false};
	static std::shared_ptr<Buffer>       outfix_gpu_dst;
	const int64_t gpu_eval =
	    in_window && wit_episode == episode
	        ? outfix_gpu.WantEval(episode, wit_ms)
	        : -1;
	if (gpu_eval >= 0) {
		const DescEntry* gpu_entry = nullptr;
		for (size_t i = 0; i < desc_shown; i++) {
			if (desc_entries[i].stage_kind == 'v' &&
			    desc_entries[i].stage == 0 &&
			    desc_entries[i].slot == 4) {
				gpu_entry = &desc_entries[i];
				break;
			}
		}
		if (outfix_gpu_dst == nullptr) {
			outfix_gpu_dst = std::make_shared<Buffer>(
			    buffer.GetContext().GetGraphics(),
			    buffer.GetContext().GetCommandScheduler(),
			    MemoryUsage::Download, 0, AllFlags,
			    Exp::kPanelOutFix332Size);
		}
		const uint64_t gpu_dst_size =
		    outfix_gpu_dst != nullptr
		        ? static_cast<uint64_t>(
		              outfix_gpu_dst->Mapped().size())
		        : 0;
		const bool gpu_busy =
		    outfix_gpu_busy.load(std::memory_order_acquire);
		const auto gpu_plan = Exp::PanelTraceOutFix332Plan(
		    gpu_entry != nullptr,
		    gpu_entry != nullptr ? gpu_entry->stage_kind : '?',
		    gpu_entry != nullptr ? gpu_entry->stage : 0,
		    gpu_entry != nullptr ? gpu_entry->slot : 0,
		    gpu_entry != nullptr ? gpu_entry->size : 0,
		    gpu_entry != nullptr && gpu_entry->host_present,
		    gpu_entry != nullptr ? gpu_entry->host_offset : 0,
		    gpu_entry != nullptr ? gpu_entry->host_range : 0,
		    gpu_dst_size, gpu_busy);
		if (!gpu_plan.ok) {
			outfix_gpu.skips.fetch_add(
			    1, std::memory_order_relaxed);
			if (gpu_plan.reason ==
			    Exp::kPanelOutFix332PlanBusy) {
				outfix_gpu.busy_skips.fetch_add(
				    1, std::memory_order_relaxed);
			}
			std::printf(
			    "NHL27PANELTRACE: src=draw outfix348-gpuskip "
			    "outfix348=1 episode=%llu eval=%lld "
			    "reason=%s addr=0x%llx size=%llu "
			    "host_offset=%llu host_range=%llu "
			    "host_present=%u dst_size=%llu ms=%lld "
			    "matching=%llu index_count=%u\n",
			    static_cast<unsigned long long>(episode),
			    static_cast<long long>(gpu_eval),
			    Exp::PanelTraceOutFix332PlanName(gpu_plan.reason),
			    static_cast<unsigned long long>(
			        gpu_entry != nullptr ? gpu_entry->addr : 0),
			    static_cast<unsigned long long>(
			        gpu_entry != nullptr ? gpu_entry->size : 0),
			    static_cast<unsigned long long>(
			        gpu_entry != nullptr
			            ? gpu_entry->host_offset
			            : 0),
			    static_cast<unsigned long long>(
			        gpu_entry != nullptr ? gpu_entry->host_range
			                             : 0),
			    gpu_entry != nullptr && gpu_entry->host_present
			        ? 1u
			        : 0u,
			    static_cast<unsigned long long>(gpu_dst_size),
			    static_cast<long long>(wit_ms),
			    static_cast<unsigned long long>(
			        outfix.matching),
			    draw.index_count);
			std::fflush(stdout);
		} else {
			outfix_gpu_busy.store(true,
			                      std::memory_order_release);
			auto& scheduler =
			    buffer.GetContext().GetCommandScheduler();
			buffer.EndRendering();
			const auto command = buffer.Handle();
			vk::BufferMemoryBarrier before {};
			before.srcAccessMask = vk::AccessFlagBits::eMemoryRead |
			                       vk::AccessFlagBits::eMemoryWrite;
			before.dstAccessMask = vk::AccessFlagBits::eTransferRead;
			before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			before.buffer = gpu_entry->host_buffer;
			before.offset = gpu_plan.src_offset;
			before.size   = gpu_plan.bytes;
			command.pipelineBarrier(
			    vk::PipelineStageFlagBits::eAllCommands,
			    vk::PipelineStageFlagBits::eTransfer, {}, 0,
			    nullptr, 1, &before, 0, nullptr);
			const vk::BufferCopy copy {gpu_plan.src_offset,
			                           gpu_plan.dst_offset,
			                           gpu_plan.bytes};
			command.copyBuffer(gpu_entry->host_buffer,
			                   outfix_gpu_dst->Handle(), 1, &copy);
			auto after          = before;
			after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
			after.dstAccessMask = vk::AccessFlagBits::eHostRead;
			after.buffer        = outfix_gpu_dst->Handle();
			after.offset        = gpu_plan.dst_offset;
			after.size          = gpu_plan.bytes;
			command.pipelineBarrier(
			    vk::PipelineStageFlagBits::eTransfer,
			    vk::PipelineStageFlagBits::eAllCommands |
			        vk::PipelineStageFlagBits::eHost,
			    {}, 0, nullptr, 1, &after, 0, nullptr);
			outfix_gpu.records.fetch_add(
			    1, std::memory_order_relaxed);
			const bool cpu_match =
			    cpu_v04_valid && big_eval == gpu_eval;
			std::printf(
			    "NHL27PANELTRACE: src=draw outfix348-gpurecord "
			    "outfix348=1 episode=%llu eval=%lld "
			    "addr=0x%llx size=%llu host_handle=0x%llx "
			    "host_offset=%llu host_range=%llu "
			    "key_hash=0x%016llx index_count=%u ms=%lld "
			    "matching=%llu tick=%llu cpu_match=%u "
			    "cpu_nonzero_chunks=%llu "
			    "cpu_total_hash=0x%016llx "
			    "cpu_read_fail=%llu dst_handle=0x%llx "
			    "bytes=%llu\n",
			    static_cast<unsigned long long>(episode),
			    static_cast<long long>(gpu_eval),
			    static_cast<unsigned long long>(gpu_entry->addr),
			    static_cast<unsigned long long>(gpu_entry->size),
			    static_cast<unsigned long long>(
			        reinterpret_cast<uintptr_t>(
			            static_cast<VkBuffer>(
			                gpu_entry->host_buffer))),
			    static_cast<unsigned long long>(
			        gpu_entry->host_offset),
			    static_cast<unsigned long long>(
			        gpu_entry->host_range),
			    static_cast<unsigned long long>(
			        gpu_entry->key_hash),
			    draw.index_count,
			    static_cast<long long>(wit_ms),
			    static_cast<unsigned long long>(
			        outfix.matching),
			    static_cast<unsigned long long>(tick),
			    cpu_match ? 1u : 0u,
			    static_cast<unsigned long long>(
			        cpu_match ? cpu_v04_nonzero_chunks : 0),
			    static_cast<unsigned long long>(
			        cpu_match ? cpu_v04_total_hash : 0),
			    static_cast<unsigned long long>(
			        cpu_match ? cpu_v04_read_fail : 0),
			    static_cast<unsigned long long>(
			        reinterpret_cast<uintptr_t>(
			            static_cast<VkBuffer>(
			                outfix_gpu_dst->Handle()))),
			    static_cast<unsigned long long>(gpu_plan.bytes));
			std::fflush(stdout);
			auto cpu_hash = std::make_shared<
			    std::array<uint64_t, Exp::kPanelOutFix332Chunks>>(
			    cpu_v04_hash);
			auto cpu_nonzero = std::make_shared<
			    std::array<uint64_t, Exp::kPanelOutFix332Chunks>>(
			    cpu_v04_nonzero);
			auto cpu_readok = std::make_shared<
			    std::array<bool, Exp::kPanelOutFix332Chunks>>(
			    cpu_v04_readok);
			const uint64_t gpu_episode    = episode;
			const int64_t  gpu_eval_copy  = gpu_eval;
			const uint64_t gpu_addr       = gpu_entry->addr;
			const uint64_t gpu_key_hash   = gpu_entry->key_hash;
			const uint32_t gpu_index      = draw.index_count;
			const uint64_t gpu_matching   = outfix.matching;
			const uint64_t gpu_cpu_total  = cpu_v04_total_hash;
			const bool     gpu_cpu_match  = cpu_match;
			auto           gpu_dst        = outfix_gpu_dst;
			auto*          gpu_state      = &outfix_gpu;
			auto*          gpu_busy_flag  = &outfix_gpu_busy;
			scheduler.DeferHostOperation(
			    [gpu_dst, cpu_hash, cpu_nonzero, cpu_readok,
			     gpu_episode, gpu_eval_copy, gpu_addr,
			     gpu_key_hash, gpu_index, gpu_matching,
			     gpu_cpu_total, gpu_cpu_match, gpu_state,
			     gpu_busy_flag] {
				    namespace Exp = Common::Experiments;
				    gpu_dst->Invalidate(
				        0, Exp::kPanelOutFix332Size);
				    const auto mapped = gpu_dst->Mapped();
				    if (mapped.size() <
				        Exp::kPanelOutFix332Size) {
					    gpu_state->read_fail_chunks
					        .fetch_add(
					            Exp::kPanelOutFix332Chunks,
					            std::memory_order_relaxed);
					    gpu_state->summaries.fetch_add(
					        1, std::memory_order_relaxed);
					    std::printf(
					        "NHL27PANELTRACE: src=draw "
					        "outfix348-gpusum outfix348=1 "
					        "episode=%llu eval=%lld "
					        "addr=0x%llx read_ok=0 "
					        "read_fail_chunks=%llu\n",
					        static_cast<unsigned long long>(
					            gpu_episode),
					        static_cast<long long>(
					            gpu_eval_copy),
					        static_cast<unsigned long long>(
					            gpu_addr),
					        static_cast<unsigned long long>(
					            Exp::kPanelOutFix332Chunks));
					    std::fflush(stdout);
					    gpu_busy_flag->store(
					        false,
					        std::memory_order_release);
					    return;
				    }
				    const auto* bytes =
				        static_cast<const uint8_t*>(
				            mapped.data());
				    static std::array<
				        uint64_t, Exp::kPanelOutFix332Chunks>
				        gpu_hash {};
				    static std::array<
				        uint64_t, Exp::kPanelOutFix332Chunks>
				        gpu_nonzero {};
				    static std::array<
				        bool, Exp::kPanelOutFix332Chunks>
				        gpu_flagged {};
				    for (uint64_t c = 0;
				         c < Exp::kPanelOutFix332Chunks; c++) {
					    const auto stats = Exp::
					        PanelTraceOutFix332ChunkHash(
					            bytes +
					                c * Exp::
					                    kPanelOutFix332BigChunkSize,
					            Exp::
					                kPanelOutFix332BigChunkSize);
					    gpu_hash[c]    = stats.hash;
					    gpu_nonzero[c] = stats.nonzero_words;
				    }
				    const auto cmp = Exp::
				        PanelTraceOutFix332CompareChunks(
				            gpu_hash.data(), gpu_nonzero.data(),
				            cpu_hash->data(),
				            cpu_nonzero->data(),
				            cpu_readok->data(),
				            Exp::kPanelOutFix332Chunks);
				    const bool have_baseline =
				        gpu_state->baseline_valid;
				    uint64_t changed_count = 0;
				    int64_t  first_changed = -1;
				    int64_t  last_changed  = -1;
				    for (uint64_t c = 0;
				         c < Exp::kPanelOutFix332Chunks; c++) {
					    const bool changed =
					        have_baseline &&
					        gpu_hash[c] !=
					            gpu_state->baseline_hash[c];
					    gpu_flagged[c] = changed;
					    if (changed) {
						    ++changed_count;
						    if (first_changed < 0) {
							    first_changed =
							        static_cast<int64_t>(c);
						    }
						    last_changed =
						        static_cast<int64_t>(c);
					    }
				    }
				    const bool specimen_changed =
				        have_baseline && changed_count > 0;
				    if (!specimen_changed) {
					    for (uint64_t c = 0;
					         c < Exp::kPanelOutFix332Chunks;
					         c++) {
						    gpu_flagged[c] =
						        gpu_nonzero[c] > 0;
					    }
				    }
				    uint64_t specimens[Exp::
				        kPanelOutFix332SpecimenCapFirst] {};
				    const uint64_t specimen_cap =
				        gpu_eval_copy == 0
				            ? Exp::
				                  kPanelOutFix332SpecimenCapFirst
				            : Exp::
				                  kPanelOutFix332SpecimenCapLater;
				    const uint64_t specimen_count = Exp::
				        PanelTraceOutFix332SelectSpecimens(
				            gpu_flagged.data(),
				            Exp::kPanelOutFix332Chunks,
				            specimen_cap, specimens,
				            Exp::kPanelOutFix332SpecimenCapFirst);
				    gpu_state->changed_chunks.fetch_add(
				        changed_count,
				        std::memory_order_relaxed);
				    gpu_state->summaries.fetch_add(
				        1, std::memory_order_relaxed);
				    const bool completes =
				        gpu_state->NoteSummary(gpu_episode);
				    const uint64_t complete_eps =
				        gpu_state->complete_episodes.load(
				            std::memory_order_relaxed);
				    const bool gate = Exp::
				        PanelTraceOutFix332CoverageGate(
				            complete_eps,
				            gpu_state->read_fail_chunks.load(
				                std::memory_order_relaxed),
				            gpu_state->summaries.load(
				                std::memory_order_relaxed));
				    std::printf(
				        "NHL27PANELTRACE: src=draw "
				        "outfix348-gpusum outfix348=1 "
				        "episode=%llu eval=%lld addr=0x%llx "
				        "size=%llu key_hash=0x%016llx "
				        "index_count=%u matching=%llu "
				        "read_ok=1 chunks=%llu "
				        "gpu_nonzero_chunks=%llu "
				        "gpu_zero_chunks=%llu "
				        "gpu_nonzero_words=%llu "
				        "gpu_first_nonzero=%lld "
				        "gpu_last_nonzero=%lld "
				        "gpu_total_hash=0x%016llx "
				        "cpu_match=%u cpu_nonzero_chunks=%llu "
				        "cpu_total_hash=0x%016llx "
				        "gpu_only_nonzero=%llu "
				        "cpu_only_nonzero=%llu "
				        "hash_diff_chunks=%llu "
				        "first_diff=%lld last_diff=%lld "
				        "cpu_read_fail=%llu baseline=%u "
				        "baseline_episode=%llu "
				        "changed_chunks=%llu "
				        "first_changed=%lld "
				        "last_changed=%lld "
				        "read_fail_chunks=0 specimens=%llu "
				        "specimen_kind=%s "
				        "complete_episodes=%llu "
				        "episode_complete=%u gate=%u\n",
				        static_cast<unsigned long long>(
				            gpu_episode),
				        static_cast<long long>(gpu_eval_copy),
				        static_cast<unsigned long long>(
				            gpu_addr),
				        static_cast<unsigned long long>(
				            Exp::kPanelOutFix332Size),
				        static_cast<unsigned long long>(
				            gpu_key_hash),
				        gpu_index,
				        static_cast<unsigned long long>(
				            gpu_matching),
				        static_cast<unsigned long long>(
				            Exp::kPanelOutFix332Chunks),
				        static_cast<unsigned long long>(
				            cmp.gpu_nonzero_chunks),
				        static_cast<unsigned long long>(
				            Exp::kPanelOutFix332Chunks -
				            cmp.gpu_nonzero_chunks),
				        static_cast<unsigned long long>(
				            cmp.gpu_nonzero_words),
				        static_cast<long long>(
				            cmp.gpu_first_nonzero),
				        static_cast<long long>(
				            cmp.gpu_last_nonzero),
				        static_cast<unsigned long long>(
				            cmp.gpu_total_hash),
				        gpu_cpu_match ? 1u : 0u,
				        static_cast<unsigned long long>(
				            cmp.cpu_nonzero_chunks),
				        static_cast<unsigned long long>(
				            gpu_cpu_total),
				        static_cast<unsigned long long>(
				            cmp.gpu_only_nonzero),
				        static_cast<unsigned long long>(
				            cmp.cpu_only_nonzero),
				        static_cast<unsigned long long>(
				            cmp.hash_diff_chunks),
				        static_cast<long long>(cmp.first_diff),
				        static_cast<long long>(cmp.last_diff),
				        static_cast<unsigned long long>(
				            cmp.cpu_read_fail),
				        have_baseline ? 1u : 0u,
				        static_cast<unsigned long long>(
				            gpu_state->baseline_episode),
				        static_cast<unsigned long long>(
				            changed_count),
				        static_cast<long long>(first_changed),
				        static_cast<long long>(last_changed),
				        static_cast<unsigned long long>(
				            specimen_count),
				        specimen_changed ? "changed" : "nonzero",
				        static_cast<unsigned long long>(
				            complete_eps),
				        completes ? 1u : 0u, gate ? 1u : 0u);
				    std::fflush(stdout);
				    for (uint64_t s = 0; s < specimen_count;
				         s++) {
					    const uint64_t chunk = specimens[s];
					    const uint64_t chunk_off =
					        chunk *
					        Exp::kPanelOutFix332BigChunkSize;
					    std::string hex;
					    hex.reserve(
					        static_cast<size_t>(
					            Exp::
					                kPanelOutFix332BigChunkSize) *
					        2);
					    static constexpr char kHex[] =
					        "0123456789abcdef";
					    for (uint64_t b = 0;
					         b <
					         Exp::kPanelOutFix332BigChunkSize;
					         b++) {
						    const uint8_t byte =
						        bytes[chunk_off + b];
						    hex.push_back(kHex[byte >> 4u]);
						    hex.push_back(
						        kHex[byte & 0xfu]);
					    }
					    gpu_state->specimen_dumps.fetch_add(
					        1, std::memory_order_relaxed);
					    std::printf(
					        "NHL27PANELTRACE: src=draw "
					        "outfix348-gpuchunk outfix348=1 "
					        "episode=%llu eval=%lld "
					        "chunk=%llu offset=%llu "
					        "chunk_len=%llu "
					        "hash=0x%016llx "
					        "cpu_hash=0x%016llx "
					        "hash_match_cpu=%u "
					        "nonzero_words=%llu hex=%s\n",
					        static_cast<unsigned long long>(
					            gpu_episode),
					        static_cast<long long>(
					            gpu_eval_copy),
					        static_cast<unsigned long long>(
					            chunk),
					        static_cast<unsigned long long>(
					            chunk_off),
					        static_cast<unsigned long long>(
					            Exp::
					                kPanelOutFix332BigChunkSize),
					        static_cast<unsigned long long>(
					            gpu_hash[chunk]),
					        static_cast<unsigned long long>(
					            (*cpu_hash)[chunk]),
					        gpu_hash[chunk] ==
					                (*cpu_hash)[chunk]
					            ? 1u
					            : 0u,
					        static_cast<unsigned long long>(
					            gpu_nonzero[chunk]),
					        hex.c_str());
					    std::fflush(stdout);
				    }
				    if (gpu_eval_copy == 0) {
					    gpu_state->baseline_valid   = true;
					    gpu_state->baseline_episode =
					        gpu_episode;
					    for (uint64_t c = 0;
					         c < Exp::kPanelOutFix332Chunks;
					         c++) {
						    gpu_state->baseline_hash[c] =
						        gpu_hash[c];
					    }
				    }
				    gpu_busy_flag->store(
				        false, std::memory_order_release);
			    });
		}
	}
	if (decision.counters_line) {
		std::printf(
		    "NHL27PANELTRACE: src=draw outfix348-counters tick=%llu "
		    "matching=%llu emitted=%llu first=%llu ep_emitted=%llu "
		    "episode=%llu distinct=%llu distinct_overflow=%llu "
		    "suppressed=%llu max_vb=%llu max_attr=%llu max_desc=%llu "
		    "user_data_churn=%llu ps_user_data_churn=%llu "
		    "wit_hash_evals=%llu wit_dumps=%llu "
		    "wit_hash_changes=%llu wit_read_fail=%llu "
		    "wit_oversize=%llu wit_unexpected_size=%llu "
		    "ps_hash_evals=%llu ps_dumps=%llu "
		    "ps_hash_changes=%llu ps_burst_dumps=%llu "
		    "big_evals=%llu big_summaries=%llu "
		    "big_specimens=%llu big_changed_chunks=%llu "
		    "big_read_fail_chunks=%llu big_oversize=%llu "
		    "big_unexpected_size=%llu big_missing=%llu "
		    "gpu_evals=%llu gpu_records=%llu "
		    "gpu_summaries=%llu gpu_specimens=%llu "
		    "gpu_skips=%llu gpu_busy=%llu "
		    "gpu_read_fail_chunks=%llu "
		    "gpu_complete_episodes=%llu "
		    "counters_lines=%llu\n",
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(outfix.matching),
		    static_cast<unsigned long long>(outfix.emitted),
		    static_cast<unsigned long long>(outfix.first_emitted),
		    static_cast<unsigned long long>(outfix.ep_emitted),
		    static_cast<unsigned long long>(episode),
		    static_cast<unsigned long long>(outfix.distinct_count),
		    static_cast<unsigned long long>(outfix.distinct_overflow),
		    static_cast<unsigned long long>(outfix.suppressed),
		    static_cast<unsigned long long>(outfix.max_vb),
		    static_cast<unsigned long long>(outfix.max_attr),
		    static_cast<unsigned long long>(outfix.max_desc),
		    static_cast<unsigned long long>(outfix.user_data_churn),
		    static_cast<unsigned long long>(
		        outfix.ps_user_data_churn),
		    static_cast<unsigned long long>(outfix_witness.hash_evals),
		    static_cast<unsigned long long>(outfix_witness.total_dumps),
		    static_cast<unsigned long long>(
		        outfix_witness.hash_changes),
		    static_cast<unsigned long long>(outfix_witness.read_fail),
		    static_cast<unsigned long long>(outfix_witness.oversize),
		    static_cast<unsigned long long>(
		        outfix_witness.unexpected_size),
		    static_cast<unsigned long long>(outfix_ps.hash_evals),
		    static_cast<unsigned long long>(outfix_ps.total_dumps),
		    static_cast<unsigned long long>(outfix_ps.hash_changes),
		    static_cast<unsigned long long>(outfix_ps.burst_dumps),
		    static_cast<unsigned long long>(outfix_big.total_evals),
		    static_cast<unsigned long long>(outfix_big.summaries),
		    static_cast<unsigned long long>(outfix_big.specimen_dumps),
		    static_cast<unsigned long long>(outfix_big.changed_chunks),
		    static_cast<unsigned long long>(
		        outfix_big.read_fail_chunks),
		    static_cast<unsigned long long>(outfix_big.oversize),
		    static_cast<unsigned long long>(
		        outfix_big.unexpected_size),
		    static_cast<unsigned long long>(outfix_big.missing),
		    static_cast<unsigned long long>(outfix_gpu.total_evals),
		    static_cast<unsigned long long>(
		        outfix_gpu.records.load(
		            std::memory_order_relaxed)),
		    static_cast<unsigned long long>(
		        outfix_gpu.summaries.load(
		            std::memory_order_relaxed)),
		    static_cast<unsigned long long>(
		        outfix_gpu.specimen_dumps.load(
		            std::memory_order_relaxed)),
		    static_cast<unsigned long long>(
		        outfix_gpu.skips.load(std::memory_order_relaxed)),
		    static_cast<unsigned long long>(
		        outfix_gpu.busy_skips.load(
		            std::memory_order_relaxed)),
		    static_cast<unsigned long long>(
		        outfix_gpu.read_fail_chunks.load(
		            std::memory_order_relaxed)),
		    static_cast<unsigned long long>(
		        outfix_gpu.complete_episodes.load(
		            std::memory_order_relaxed)),
		    static_cast<unsigned long long>(outfix.counters_lines));
		std::fflush(stdout);
	}
	if (decision.cap_line) {
		std::printf(
		    "NHL27PANELTRACE: src=draw outfix348-cap tick=%llu "
		    "matching=%llu emitted=%llu cap=%llu episode=%llu "
		    "distinct=%llu distinct_overflow=%llu suppressed=%llu "
		    "max_vb=%llu max_attr=%llu max_desc=%llu\n",
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(outfix.matching),
		    static_cast<unsigned long long>(outfix.emitted),
		    static_cast<unsigned long long>(
		        Exp::kPanelOutFix332SessionCap),
		    static_cast<unsigned long long>(episode),
		    static_cast<unsigned long long>(outfix.distinct_count),
		    static_cast<unsigned long long>(outfix.distinct_overflow),
		    static_cast<unsigned long long>(outfix.suppressed),
		    static_cast<unsigned long long>(outfix.max_vb),
		    static_cast<unsigned long long>(outfix.max_attr),
		    static_cast<unsigned long long>(outfix.max_desc));
		std::fflush(stdout);
	}
	if (!decision.emit) {
		return;
	}
	// Lists are formatted only on emit (bounded lines);
	// suppressed matching draws pay the hash + Offer only.
	OutFix332List vb_list;
	for (size_t i = 0; i < vb_shown; i++) {
		const auto& entry = vb_entries[i];
		vb_list.Add("%s%d:%llx:%u:%u:%u:%llu", i == 0 ? "" : ",",
		            entry.slot,
		            static_cast<unsigned long long>(entry.addr),
		            entry.stride, entry.num_records, entry.fetch_index,
		            static_cast<unsigned long long>(entry.desc_size));
	}
	OutFix332List attr_list;
	for (size_t i = 0; i < attr_shown; i++) {
		const auto& entry = attr_entries[i];
		attr_list.Add(
		    "%s%d:b%d:off%llx/%u:base%llx:f%u:r%d+%d:fetch%u:aid%d:"
		    "sharp%08x.%08x.%08x.%08x",
		    i == 0 ? "" : ",", entry.index, entry.buffer_index,
		    static_cast<unsigned long long>(entry.offset),
		    entry.offset_valid ? 1u : 0u,
		    static_cast<unsigned long long>(entry.base48),
		    entry.raw_format, entry.register_start, entry.registers_num,
		    entry.fetch_index, entry.attr_id, entry.fields[0],
		    entry.fields[1], entry.fields[2], entry.fields[3]);
	}
	OutFix332List desc_list;
	for (size_t i = 0; i < desc_shown; i++) {
		const auto& entry = desc_entries[i];
		desc_list.Add("%s%c%u.%u:%llx:%llu:host%llu+%llu/%u:key%016llx",
		              i == 0 ? "" : ",", entry.stage_kind, entry.stage,
		              entry.slot,
		              static_cast<unsigned long long>(entry.addr),
		              static_cast<unsigned long long>(entry.size),
		              static_cast<unsigned long long>(entry.host_offset),
		              static_cast<unsigned long long>(entry.host_range),
		              entry.host_present ? 1u : 0u,
		              static_cast<unsigned long long>(entry.key_hash));
	}
	std::printf(
	    "NHL27PANELTRACE: src=draw outfix348 outfix348=1 "
	    "outfix_seq=%llu reason=%s tick=%llu matching=%llu "
	    "episode=%llu in_window=%u board_tex=1 nonpanel_rt=1 "
	    "pshash=0x%016llx vshash=0x%016llx vstages=%llu mesh=%u "
	    "indexed=%u indirect=%u prim=%llu draw=%u,%u,%u "
	    "emit=%d,%u,%u rt=0x%llx rtextent=%ux%u rtslot=%u "
	    "board_tex_addr=0x%llx tex_count=%llu table_tex=%llu "
	    "slots=s0:%u,s1:%u,s2:%u,s9:%u vp_hash=0x%016llx "
	    "vb_num=%d vb_more=%llu vb=[%s] attr_num=%d attr_more=%llu "
	    "attr=[%s] index=0x%llx,%llu,%u,%u,host:%u,restart:%u "
	    "indirect_args=0x%llx,0x%llx,%u,%u desc_count=%llu "
	    "desc_more=%llu desc_kind=na desc=[%s] "
	    "push=%u:0x%016llx shader_data=%llu:0x%016llx "
	    "ps_shader_data=%llu:0x%016llx user_data=%llu:0x%016llx "
	    "ps_user_data=%llu:0x%016llx samplers=%llu:0x%016llx "
	    "sig=0x%016llx distinct=%llu distinct_overflow=%llu "
	    "suppressed=%llu max_vb=%llu max_attr=%llu max_desc=%llu "
	    "user_data_churn=%llu ps_user_data_churn=%llu\n",
	    static_cast<unsigned long long>(outfix.emitted),
	    Exp::PanelTraceOutFix332ReasonName(decision.reason),
	    static_cast<unsigned long long>(tick),
	    static_cast<unsigned long long>(outfix.matching),
	    static_cast<unsigned long long>(episode), in_window ? 1u : 0u,
	    static_cast<unsigned long long>(ps_hash),
	    static_cast<unsigned long long>(vs_hash),
	    static_cast<unsigned long long>(vertex_bindings.size()),
	    mesh_active ? 1u : 0u, draw.IsIndexed() ? 1u : 0u,
	    emit.indirect_stage != nullptr ? 1u : 0u,
	    static_cast<unsigned long long>(prim_type), draw.index_count,
	    draw.instance_count, draw.first_instance, emit.vertex_offset,
	    emit.first_vertex, emit.first_instance,
	    static_cast<unsigned long long>(rt_addr), rt_width, rt_height,
	    rt_slot, static_cast<unsigned long long>(board_tex_addr),
	    static_cast<unsigned long long>(tex_count),
	    static_cast<unsigned long long>(table_tex_count),
	    slot_g177 ? 1u : 0u, slot_g62 ? 1u : 0u, slot_g71_s2 ? 1u : 0u,
	    slot_g71_s9 ? 1u : 0u, static_cast<unsigned long long>(vp_hash),
	    vb_num,
	    static_cast<unsigned long long>(
	        static_cast<uint64_t>(vb_num) - vb_shown),
	    vb_list.buf, attr_num,
	    static_cast<unsigned long long>(
	        static_cast<uint64_t>(attr_num) - attr_shown),
	    attr_list.buf,
	    static_cast<unsigned long long>(index_source.address),
	    static_cast<unsigned long long>(index_source.size),
	    static_cast<uint32_t>(index_source.type),
	    index_source.guest_element_size,
	    index_source.host_data != nullptr ? 1u : 0u,
	    primitive_restart_enable ? 1u : 0u,
	    static_cast<unsigned long long>(indirect_args_addr),
	    static_cast<unsigned long long>(indirect_count_addr),
	    indirect_stride, indirect_max_count,
	    static_cast<unsigned long long>(desc_count),
	    static_cast<unsigned long long>(desc_count - desc_shown),
	    desc_list.buf,
	    pixel != nullptr && pixel->push_dwords_valid ? 1u : 0u,
	    static_cast<unsigned long long>(push_hash),
	    static_cast<unsigned long long>(shader_data_count),
	    static_cast<unsigned long long>(shader_data_hash),
	    static_cast<unsigned long long>(ps_shader_data_count),
	    static_cast<unsigned long long>(ps_shader_data_hash),
	    static_cast<unsigned long long>(user_data_count),
	    static_cast<unsigned long long>(user_data_hash),
	    static_cast<unsigned long long>(ps_user_data_count),
	    static_cast<unsigned long long>(ps_user_data_hash),
	    static_cast<unsigned long long>(sampler_count),
	    static_cast<unsigned long long>(sampler_raw_hash),
	    static_cast<unsigned long long>(key),
	    static_cast<unsigned long long>(outfix.distinct_count),
	    static_cast<unsigned long long>(outfix.distinct_overflow),
	    static_cast<unsigned long long>(outfix.suppressed),
	    static_cast<unsigned long long>(outfix.max_vb),
	    static_cast<unsigned long long>(outfix.max_attr),
	    static_cast<unsigned long long>(outfix.max_desc),
	    static_cast<unsigned long long>(outfix.user_data_churn),
	    static_cast<unsigned long long>(outfix.ps_user_data_churn));
	std::fflush(stdout);
}

// Outside census control + exact-extent discriminator
// (#327 outfix348; pure core in experiments.h). Called for
// EVERY draw at the ExecutePreparedDraw hook, before the
// composite census/witness function, after PrepareBindings
// + PrepareGraphicsBindings. #326 verdict branch 2 in
// substance (3 complete + 3 late, gate=1,
// learned_complete=1, zero overflow at eval3, boards 190
// defective / 0 clean): #327 keeps every #326 lane as
// control and adds exact-extent scene (1281x720) + mid
// (684x384) writer sampling regardless of learned status
// (partition accounting, distinct-sig registry with exact
// overflow_distinct, hard caps, logo-plausible cand
// witness), cache-side exact-extent census counters on
// the outsummary, and CopyDepthToColor/ResolveColorTargets
// bypass counters. Compute dispatch has no hook in the
// staged files: silence never acquits compute. Matching
// draws teach the learned set and offer exact-extent
// targets with a known-before-teach snapshot. No
// ObtainBuffer/FindBuffer, no guest deref.
// Exact-extent scene/mid lanes + bypass state (#327;
// pure core in experiments.h). Lane/near state is touched
// only under the outside census mutex; bypass state has
// its own mutex (its hooks run outside that mutex, and
// the summary takes bypass after outside -- never the
// reverse).
static Common::Experiments::PanelTraceOut332LaneState
    g_out332_lanes[Common::Experiments::kPanelOut332LaneCount];
static Common::Experiments::PanelTraceOut332NearState
    g_out332_near;
static std::mutex g_out332_bypass_mutex;
static Common::Experiments::PanelTraceOut332BypassState
    g_out332_bypass;
static const char* Out332LaneName(uint64_t lane) {
	return lane == 0 ? "scene" : "mid";
}
// Census-bypass hook (#327): CopyDepthToColor success and
// ResolveColorTargets success never reach the outside
// census. Counted in-window at any extent; exact-extent
// events sampled under the shared bypass cap.
static void Out332Bypass(uint64_t kind, uint64_t tick,
                         uint64_t src_addr, uint32_t src_width,
                         uint32_t src_height,
                         uint32_t src_guest_format,
                         uint64_t dst_addr, uint32_t dst_width,
                         uint32_t dst_height,
                         uint32_t dst_guest_format) {
	namespace Exp = Common::Experiments;
	if (!Exp::Enabled(Exp::PanelTraceProbe)) {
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
	const int64_t src_lane =
	    Exp::PanelTraceOut332LaneOf(src_width, src_height);
	const int64_t dst_lane =
	    Exp::PanelTraceOut332LaneOf(dst_width, dst_height);
	const bool     exact = src_lane >= 0 || dst_lane >= 0;
	const uint64_t sig   = Exp::PanelTraceOut332CacheSignature(
	    dst_lane >= 0 ? static_cast<uint64_t>(dst_lane) : 0,
	    kind + 0x3272ull, 0, src_width, src_height,
	    src_guest_format, 0, dst_width, dst_height,
	    dst_guest_format, 0, 0, 0, 0, 0);
	std::lock_guard lock {g_out332_bypass_mutex};
	uint64_t        occ    = 0;
	const auto      result = g_out332_bypass.Offer(
	    episode, kind, exact, sig, occ);
	if (result != Exp::PanelTraceOut332Registry<
	                  Exp::kPanelOut332CacheDistinctCap,
	                  Exp::kPanelOut332CacheTableSize>::Offer::Log) {
		return;
	}
	std::printf(
	    "NHL27PANELTRACE: src=draw outfix348-bypass "
	    "outfix348=1 episode=%llu ms=%lld tick=%llu kind=%s "
	    "src=0x%llx:%ux%u:g%u dst=0x%llx:%ux%u:g%u "
	    "src_lane=%lld dst_lane=%lld sig=0x%016llx occ=%llu "
	    "copydepth_ep=%llu resolve_ep=%llu exact_ep=%llu "
	    "logged_ep=%llu overflow_distinct_ep=%llu\n",
	    static_cast<unsigned long long>(episode),
	    static_cast<long long>(ms),
	    static_cast<unsigned long long>(tick),
	    kind == 0 ? "copydepth" : "resolve",
	    static_cast<unsigned long long>(src_addr), src_width,
	    src_height, src_guest_format,
	    static_cast<unsigned long long>(dst_addr), dst_width,
	    dst_height, dst_guest_format,
	    static_cast<long long>(src_lane),
	    static_cast<long long>(dst_lane),
	    static_cast<unsigned long long>(sig),
	    static_cast<unsigned long long>(occ),
	    static_cast<unsigned long long>(
	        g_out332_bypass.copydepth_ep),
	    static_cast<unsigned long long>(
	        g_out332_bypass.resolve_ep),
	    static_cast<unsigned long long>(g_out332_bypass.exact_ep),
	    static_cast<unsigned long long>(
	        g_out332_bypass.registry.logged_ep),
	    static_cast<unsigned long long>(
	        g_out332_bypass.registry.overflow_distinct_ep));
	std::fflush(stdout);
}
static void LogOut332Summary(
    const Common::Experiments::PanelTraceOut332State& out,
    const Common::Experiments::PanelTraceOut332CandState& cand,
    uint64_t episode, int64_t eval_index, int64_t ms,
    uint64_t tick, int64_t frame) {
	namespace Exp = Common::Experiments;
	// #327 fields: near-extent list, cache counters
	// (episode-tag guarded), bypass counters.
	OutFix332List near_list;
	for (uint64_t i = 0; i < g_out332_near.distinct; i++) {
		const uint64_t extent = g_out332_near.extents[i];
		near_list.Add("%s%llux%llu:%llu",
		              i == 0 ? "" : ",",
		              static_cast<unsigned long long>(
		                  extent >> 32u),
		              static_cast<unsigned long long>(
		                  extent & 0xffffffffull),
		              static_cast<unsigned long long>(
		                  g_out332_near.counts_ep[i]));
	}
	const uint64_t cache_ep_tag =
	    Exp::g_panel_out332_cache_episode.load(
	        std::memory_order_acquire);
	uint64_t cache_counts[Exp::kPanelOut332LaneCount]
	                     [Exp::kPanelOut332CacheOpCount] = {};
	uint64_t cache_logged[Exp::kPanelOut332LaneCount]   = {};
	uint64_t cache_overflow[Exp::kPanelOut332LaneCount] = {};
	uint64_t cache_full[Exp::kPanelOut332LaneCount]     = {};
	if (cache_ep_tag == episode) {
		for (uint64_t lane = 0;
		     lane < Exp::kPanelOut332LaneCount; lane++) {
			for (uint64_t op = 0;
			     op < Exp::kPanelOut332CacheOpCount; op++) {
				cache_counts[lane][op] =
				    Exp::g_panel_out332_cache_ep[lane][op]
				        .load(std::memory_order_relaxed);
			}
			cache_logged[lane] =
			    Exp::g_panel_out332_cache_logged_ep[lane].load(
			        std::memory_order_relaxed);
			cache_overflow[lane] =
			    Exp::g_panel_out332_cache_overflow_ep[lane]
			        .load(std::memory_order_relaxed);
			cache_full[lane] =
			    Exp::g_panel_out332_cache_full[lane].load(
			        std::memory_order_relaxed);
		}
	}
	uint64_t bypass_copydepth_ep = 0, bypass_resolve_ep = 0;
	uint64_t bypass_exact_ep = 0, bypass_logged_ep = 0;
	uint64_t bypass_overflow_ep = 0;
	uint64_t bypass_copydepth_session = 0;
	uint64_t bypass_resolve_session   = 0;
	{
		std::lock_guard bypass_lock {g_out332_bypass_mutex};
		if (g_out332_bypass.episode == episode) {
			bypass_copydepth_ep = g_out332_bypass.copydepth_ep;
			bypass_resolve_ep   = g_out332_bypass.resolve_ep;
			bypass_exact_ep     = g_out332_bypass.exact_ep;
			bypass_logged_ep =
			    g_out332_bypass.registry.logged_ep;
			bypass_overflow_ep =
			    g_out332_bypass.registry
			        .overflow_distinct_ep;
		}
		bypass_copydepth_session =
		    g_out332_bypass.copydepth_session;
		bypass_resolve_session = g_out332_bypass.resolve_session;
	}
	std::printf(
	    "NHL27PANELTRACE: src=draw outfix348-outsummary "
	    "outfix348=1 episode=%llu eval=%lld ms=%lld tick=%llu "
	    "frame=%lld total_ep=%llu matching_ep=%llu outside_ep=%llu "
	    "relevant_ep=%llu counteronly_ep=%llu rel_rt_addr=%llu "
	    "rel_rt_extent=%llu rel_after=%llu rel_rt_logo=%llu "
	    "rel_tex=%llu rel_buffer=%llu rel_ubiq=%llu "
	    "rel_scene=%llu rel_mid=%llu "
	    "logged_ep=%llu,%llu,%llu,%llu,%llu "
	    "overflow_ep=%llu,%llu,%llu,%llu,%llu "
	    "repeat_ep=%llu size_scan_skipped_ep=%llu "
	    "cand_seen_ep=%llu cand_logged_ep=%llu "
	    "cand_overflow_ep=%llu cand_named_logged_ep=%llu "
	    "cand_named_overflow_ep=%llu "
	    "cand_tier1_logged_ep=%llu "
	    "cand_tier1_overflow_ep=%llu "
	    "total=%llu matching=%llu outside=%llu relevant=%llu "
	    "counteronly=%llu logged_session=%llu "
	    "overflow_session=%llu repeat_session=%llu "
	    "size_scan_skipped=%llu distinct=%llu learned_rt=%llu "
	    "learned_extents=%llu learned_attempts=%llu "
	    "learned_repeat_attempts=%llu learned_distinct=%llu "
	    "learned_evictions=%llu learned_relearns=%llu "
	    "learned_extent_evictions=%llu learned_complete=%u "
	    "cand_seen=%llu cand_logged=%llu cand_overflow=%llu "
	    "cand_named_logged=%llu cand_named_overflow=%llu "
	    "cand_tier1_logged=%llu cand_tier1_overflow=%llu "
	    "last_composite_frame=%lld last_composite_order=%llu "
	    "scene_offers_ep=%llu scene_part=%llu,%llu,%llu,%llu "
	    "scene_blend_on_ep=%llu scene_vp_full_ep=%llu scene_vp_subrect_ep=%llu "
	    "scene_scissor_subrect_ep=%llu scene_known_tex_ep=%llu "
	    "scene_board_tex_ep=%llu scene_known_desc_ep=%llu "
	    "scene_unlearned_ep=%llu scene_distinct_addr_ep=%llu "
	    "scene_addr_overflow_ep=%llu scene_distinct=%llu scene_logged_ep=%llu "
	    "scene_overflow_distinct_ep=%llu scene_registry_full=%llu "
	    "scene_cand_seen_ep=%llu scene_cand_logged_ep=%llu "
	    "scene_cand_overflow_ep=%llu mid_offers_ep=%llu "
	    "mid_part=%llu,%llu,%llu,%llu mid_blend_on_ep=%llu mid_vp_full_ep=%llu "
	    "mid_vp_subrect_ep=%llu mid_scissor_subrect_ep=%llu "
	    "mid_known_tex_ep=%llu mid_board_tex_ep=%llu mid_known_desc_ep=%llu "
	    "mid_unlearned_ep=%llu mid_distinct_addr_ep=%llu "
	    "mid_addr_overflow_ep=%llu mid_distinct=%llu mid_logged_ep=%llu "
	    "mid_overflow_distinct_ep=%llu mid_registry_full=%llu "
	    "mid_cand_seen_ep=%llu mid_cand_logged_ep=%llu mid_cand_overflow_ep=%llu "
	    "near_distinct=%llu near_offers_ep=%llu near_overflow_ep=%llu near=[%s] "
	    "cache_ep=%llu "
	    "cache_scene=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu "
	    "cache_mid=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu "
	    "cache_logged_ep=%llu,%llu cache_overflow_ep=%llu,%llu "
	    "cache_registry_full=%llu,%llu bypass_copydepth_ep=%llu "
	    "bypass_resolve_ep=%llu bypass_exact_ep=%llu bypass_logged_ep=%llu "
	    "bypass_overflow_ep=%llu bypass_copydepth=%llu bypass_resolve=%llu "
	    "summaries=%llu late_episodes=%llu "
	    "complete_episodes=%llu gate=%u\n",
	    static_cast<unsigned long long>(episode),
	    static_cast<long long>(eval_index),
	    static_cast<long long>(ms),
	    static_cast<unsigned long long>(tick),
	    static_cast<long long>(frame),
	    static_cast<unsigned long long>(out.total_ep),
	    static_cast<unsigned long long>(out.matching_ep),
	    static_cast<unsigned long long>(out.outside_ep),
	    static_cast<unsigned long long>(out.relevant_ep),
	    static_cast<unsigned long long>(out.counteronly_ep),
	    static_cast<unsigned long long>(out.rel_ep[0]),
	    static_cast<unsigned long long>(out.rel_ep[1]),
	    static_cast<unsigned long long>(out.rel_ep[2]),
	    static_cast<unsigned long long>(out.rel_ep[3]),
	    static_cast<unsigned long long>(out.rel_ep[4]),
	    static_cast<unsigned long long>(out.rel_ep[5]),
	    static_cast<unsigned long long>(out.rel_ep[6]),
	    static_cast<unsigned long long>(out.rel_ep[7]),
	    static_cast<unsigned long long>(out.rel_ep[8]),
	    static_cast<unsigned long long>(out.logged_ep[0]),
	    static_cast<unsigned long long>(out.logged_ep[1]),
	    static_cast<unsigned long long>(out.logged_ep[2]),
	    static_cast<unsigned long long>(out.logged_ep[3]),
	    static_cast<unsigned long long>(out.logged_ep[4]),
	    static_cast<unsigned long long>(out.overflow_ep[0]),
	    static_cast<unsigned long long>(out.overflow_ep[1]),
	    static_cast<unsigned long long>(out.overflow_ep[2]),
	    static_cast<unsigned long long>(out.overflow_ep[3]),
	    static_cast<unsigned long long>(out.overflow_ep[4]),
	    static_cast<unsigned long long>(out.repeat_ep),
	    static_cast<unsigned long long>(out.size_scan_skipped_ep),
	    static_cast<unsigned long long>(cand.seen_ep),
	    static_cast<unsigned long long>(cand.logged_ep),
	    static_cast<unsigned long long>(cand.overflow_ep),
	    static_cast<unsigned long long>(cand.logged_named_ep),
	    static_cast<unsigned long long>(cand.overflow_named_ep),
	    static_cast<unsigned long long>(cand.logged_tier1_ep),
	    static_cast<unsigned long long>(cand.overflow_tier1_ep),
	    static_cast<unsigned long long>(out.total),
	    static_cast<unsigned long long>(out.matching),
	    static_cast<unsigned long long>(out.outside),
	    static_cast<unsigned long long>(out.relevant),
	    static_cast<unsigned long long>(out.counteronly),
	    static_cast<unsigned long long>(out.logged_session),
	    static_cast<unsigned long long>(out.overflow_session),
	    static_cast<unsigned long long>(out.repeat_session),
	    static_cast<unsigned long long>(out.size_scan_skipped),
	    static_cast<unsigned long long>(out.sig_count),
	    static_cast<unsigned long long>(out.learned_count),
	    static_cast<unsigned long long>(out.learned_extent_count),
	    static_cast<unsigned long long>(out.learned_attempts),
	    static_cast<unsigned long long>(
	        out.learned_repeat_attempts),
	    static_cast<unsigned long long>(out.learned_distinct),
	    static_cast<unsigned long long>(out.learned_evictions),
	    static_cast<unsigned long long>(out.learned_relearns),
	    static_cast<unsigned long long>(
	        out.learned_extent_evictions),
	    out.LearnedComplete() ? 1u : 0u,
	    static_cast<unsigned long long>(cand.seen_session),
	    static_cast<unsigned long long>(cand.logged_session),
	    static_cast<unsigned long long>(cand.overflow_session),
	    static_cast<unsigned long long>(
	        cand.logged_named_session),
	    static_cast<unsigned long long>(
	        cand.overflow_named_session),
	    static_cast<unsigned long long>(
	        cand.logged_tier1_session),
	    static_cast<unsigned long long>(
	        cand.overflow_tier1_session),
	    static_cast<long long>(out.last_composite_frame),
	    static_cast<unsigned long long>(out.last_composite_order),
	    static_cast<unsigned long long>(g_out332_lanes[0].offers_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].partition_ep[0]),
	    static_cast<unsigned long long>(g_out332_lanes[0].partition_ep[1]),
	    static_cast<unsigned long long>(g_out332_lanes[0].partition_ep[2]),
	    static_cast<unsigned long long>(g_out332_lanes[0].partition_ep[3]),
	    static_cast<unsigned long long>(g_out332_lanes[0].blend_on_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].vp_full_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].vp_subrect_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].scissor_subrect_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].known_tex_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].board_tex_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].known_desc_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].unlearned_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].addr_count),
	    static_cast<unsigned long long>(g_out332_lanes[0].addr_overflow_ep ? 1ull : 0ull),
	    static_cast<unsigned long long>(g_out332_lanes[0].registry.distinct),
	    static_cast<unsigned long long>(g_out332_lanes[0].registry.logged_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].registry.overflow_distinct_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].registry.registry_full ? 1ull : 0ull),
	    static_cast<unsigned long long>(g_out332_lanes[0].cand_seen_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].cand_logged_ep),
	    static_cast<unsigned long long>(g_out332_lanes[0].cand_overflow_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].offers_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].partition_ep[0]),
	    static_cast<unsigned long long>(g_out332_lanes[1].partition_ep[1]),
	    static_cast<unsigned long long>(g_out332_lanes[1].partition_ep[2]),
	    static_cast<unsigned long long>(g_out332_lanes[1].partition_ep[3]),
	    static_cast<unsigned long long>(g_out332_lanes[1].blend_on_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].vp_full_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].vp_subrect_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].scissor_subrect_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].known_tex_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].board_tex_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].known_desc_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].unlearned_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].addr_count),
	    static_cast<unsigned long long>(g_out332_lanes[1].addr_overflow_ep ? 1ull : 0ull),
	    static_cast<unsigned long long>(g_out332_lanes[1].registry.distinct),
	    static_cast<unsigned long long>(g_out332_lanes[1].registry.logged_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].registry.overflow_distinct_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].registry.registry_full ? 1ull : 0ull),
	    static_cast<unsigned long long>(g_out332_lanes[1].cand_seen_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].cand_logged_ep),
	    static_cast<unsigned long long>(g_out332_lanes[1].cand_overflow_ep),
	    static_cast<unsigned long long>(g_out332_near.distinct),
	    static_cast<unsigned long long>(g_out332_near.offers_ep),
	    static_cast<unsigned long long>(g_out332_near.overflow_ep),
	    near_list.buf,
	    static_cast<unsigned long long>(cache_ep_tag),
	    static_cast<unsigned long long>(cache_counts[0][0]),
	    static_cast<unsigned long long>(cache_counts[0][1]),
	    static_cast<unsigned long long>(cache_counts[0][2]),
	    static_cast<unsigned long long>(cache_counts[0][3]),
	    static_cast<unsigned long long>(cache_counts[0][4]),
	    static_cast<unsigned long long>(cache_counts[0][5]),
	    static_cast<unsigned long long>(cache_counts[0][6]),
	    static_cast<unsigned long long>(cache_counts[0][7]),
	    static_cast<unsigned long long>(cache_counts[0][8]),
	    static_cast<unsigned long long>(cache_counts[0][9]),
	    static_cast<unsigned long long>(cache_counts[1][0]),
	    static_cast<unsigned long long>(cache_counts[1][1]),
	    static_cast<unsigned long long>(cache_counts[1][2]),
	    static_cast<unsigned long long>(cache_counts[1][3]),
	    static_cast<unsigned long long>(cache_counts[1][4]),
	    static_cast<unsigned long long>(cache_counts[1][5]),
	    static_cast<unsigned long long>(cache_counts[1][6]),
	    static_cast<unsigned long long>(cache_counts[1][7]),
	    static_cast<unsigned long long>(cache_counts[1][8]),
	    static_cast<unsigned long long>(cache_counts[1][9]),
	    static_cast<unsigned long long>(cache_logged[0]),
	    static_cast<unsigned long long>(cache_logged[1]),
	    static_cast<unsigned long long>(cache_overflow[0]),
	    static_cast<unsigned long long>(cache_overflow[1]),
	    static_cast<unsigned long long>(cache_full[0]),
	    static_cast<unsigned long long>(cache_full[1]),
	    static_cast<unsigned long long>(bypass_copydepth_ep),
	    static_cast<unsigned long long>(bypass_resolve_ep),
	    static_cast<unsigned long long>(bypass_exact_ep),
	    static_cast<unsigned long long>(bypass_logged_ep),
	    static_cast<unsigned long long>(bypass_overflow_ep),
	    static_cast<unsigned long long>(bypass_copydepth_session),
	    static_cast<unsigned long long>(bypass_resolve_session),
	    static_cast<unsigned long long>(out.total_summaries),
	    static_cast<unsigned long long>(out.late_episodes),
	    static_cast<unsigned long long>(out.complete_episodes),
	    Exp::PanelTraceOut332CoverageGate(out.complete_episodes,
	                                      out.total_summaries,
	                                      out.late_episodes)
	        ? 1u
	        : 0u);
	std::fflush(stdout);
}
// Bounded CPU-backing sample for the candidate witness:
// hash + nonzero over at most kPanelOut332CandSampleBytes
// prefix bytes via TryReadBacking (fails closed on
// unbacked ranges). ok=false = unwitnessed, never zero-
// content proof.
static bool Out332SampleBacking(uint64_t addr, uint64_t size,
                                uint64_t& hash_out,
                                uint64_t& nonzero_out,
                                uint64_t& sample_bytes_out) {
	namespace Exp = Common::Experiments;
	hash_out         = 0;
	nonzero_out      = 0;
	sample_bytes_out = 0;
	if (addr == 0 || size == 0) {
		return false;
	}
	const uint64_t sample =
	    size < Exp::kPanelOut332CandSampleBytes
	        ? size
	        : Exp::kPanelOut332CandSampleBytes;
	static thread_local std::array<
	    uint8_t, Exp::kPanelOut332CandSampleBytes>
	    bytes {};
	if (!LibKernel::Memory::TryReadBacking(addr, bytes.data(),
	                                       sample)) {
		return false;
	}
	sample_bytes_out = sample;
	hash_out = Exp::PanelTraceOut332SampleHash(
	    bytes.data(), sample, nonzero_out);
	return true;
}
// Stratified RT sample for the cand witness (#325):
// 8 chunks x 8 KiB spread over the whole backing (same
// 64 KiB budget as the #323 prefix), per-chunk
// off:ok:hash:nz appended to chunk_list when non-null.
// Combined hash folds chunk offset+hash; ok = at least
// one chunk read. A chunk that fails reads ok0 in the
// list and contributes nothing -- unwitnessed region,
// never zero-content proof.
static bool Out332SampleBackingStratified(
    uint64_t addr, uint64_t size, uint64_t& hash_out,
    uint64_t& nonzero_out, uint64_t& sample_bytes_out,
    OutFix332List* chunk_list) {
	namespace Exp = Common::Experiments;
	hash_out         = 0;
	nonzero_out      = 0;
	sample_bytes_out = 0;
	if (addr == 0 || size == 0) {
		return false;
	}
	const uint64_t count =
	    Exp::PanelTraceOut332SampleChunkCount(size);
	const uint64_t chunk_bytes =
	    Exp::PanelTraceOut332SampleChunkBytes(size);
	static thread_local std::array<
	    uint8_t, Exp::kPanelOut332CandChunkBytes>
	    bytes {};
	uint64_t combined = 0xcbf29ce484222325ull;
	bool     any_ok   = false;
	for (uint64_t chunk = 0; chunk < count; chunk++) {
		const uint64_t offset =
		    Exp::PanelTraceOut332SampleChunkOffset(size, chunk);
		uint64_t hash = 0, nonzero = 0;
		const bool ok = LibKernel::Memory::TryReadBacking(
		    addr + offset, bytes.data(), chunk_bytes);
		if (ok) {
			hash = Exp::PanelTraceOut332SampleHash(
			    bytes.data(), chunk_bytes, nonzero);
			combined = Exp::PanelTraceOutFix332Hash(
			    combined, offset);
			combined = Exp::PanelTraceOutFix332Hash(
			    combined, hash);
			nonzero_out += nonzero;
			sample_bytes_out += chunk_bytes;
			any_ok = true;
		}
		if (chunk_list != nullptr) {
			chunk_list->Add(
			    "%s%llu:ok%u:hash%016llx:nz%llu",
			    chunk == 0 ? "" : ",",
			    static_cast<unsigned long long>(offset),
			    ok ? 1u : 0u,
			    static_cast<unsigned long long>(hash),
			    static_cast<unsigned long long>(nonzero));
		}
	}
	hash_out = any_ok ? combined : 0;
	return any_ok;
}
// Sampled-cand after-sample for one lane (own pending
// slot; taken at the first in-window draw after the cand,
// matching or outside). Caller holds the outside mutex.
static void Out332TakePending(uint64_t lane, uint64_t episode,
                              uint64_t order, uint64_t tick) {
	auto& state = g_out332_lanes[lane];
	if (!state.pending) {
		return;
	}
	if (state.pending_episode != episode) {
		state.pending = false;
		return;
	}
	uint64_t   hash = 0, nonzero = 0, sample_bytes = 0;
	const bool ok = Out332SampleBackingStratified(
	    state.pending_rt_addr, state.pending_rt_size, hash,
	    nonzero, sample_bytes, nullptr);
	std::printf(
	    "NHL27PANELTRACE: src=draw outfix348-%s-candafter "
	    "outfix348=1 episode=%llu tick=%llu "
	    "pshash=0x%016llx cand_order=%llu order=%llu "
	    "draws_between=%llu rt_addr=0x%llx rt_size=%llu "
	    "before_ok=%u before_hash=0x%016llx "
	    "before_nonzero=%llu after_ok=%u "
	    "after_hash=0x%016llx after_nonzero=%llu "
	    "sample_bytes=%llu changed=%u\n",
	    Out332LaneName(lane),
	    static_cast<unsigned long long>(episode),
	    static_cast<unsigned long long>(tick),
	    static_cast<unsigned long long>(state.pending_pshash),
	    static_cast<unsigned long long>(state.pending_order),
	    static_cast<unsigned long long>(order),
	    static_cast<unsigned long long>(
	        order > state.pending_order
	            ? order - state.pending_order - 1
	            : 0),
	    static_cast<unsigned long long>(state.pending_rt_addr),
	    static_cast<unsigned long long>(state.pending_rt_size),
	    state.pending_before_ok ? 1u : 0u,
	    static_cast<unsigned long long>(
	        state.pending_before_hash),
	    static_cast<unsigned long long>(
	        state.pending_before_nonzero),
	    ok ? 1u : 0u,
	    static_cast<unsigned long long>(hash),
	    static_cast<unsigned long long>(nonzero),
	    static_cast<unsigned long long>(sample_bytes),
	    (ok && state.pending_before_ok &&
	     hash != state.pending_before_hash)
	        ? 1u
	        : 0u);
	std::fflush(stdout);
	state.pending = false;
}
// One exact-extent offer (#327): partition/registry/caps
// in the pure core; first distinct signature per episode
// logs outfix348-scene|mid, repeats never log, distinct
// beyond the caps counts exact overflow_distinct.
// Logo-plausible small writers also get the stratified
// CPU-backing cand witness (zero/stale backing =
// unwitnessed, never innocent). Caller holds the outside
// mutex.
static void Out332OfferDraw(
    uint64_t lane, uint64_t episode, int64_t ms, uint64_t tick,
    int64_t frame, uint64_t order, int64_t order_delta,
    uint64_t partition, uint64_t ps_hash, uint64_t vs_hash,
    const DrawCallInfo& draw, uint64_t rt_count,
    const OutFix332List& rt_list, uint64_t tex_count,
    const OutFix332List& tex_list, uint64_t desc_count,
    const OutFix332List& desc_list, int32_t scissor_left,
    int32_t scissor_top, int32_t scissor_right,
    int32_t scissor_bottom, float vp_x, float vp_y, float vp_w,
    float vp_h, uint64_t rt_addr, uint64_t rt_size,
    uint32_t target_slot, uint32_t guest_format,
    bool blend_enable, uint64_t tex_class, uint64_t desc_class,
    bool known_tex, bool board_tex, bool known_desc,
    uint64_t learned_class) {
	namespace Exp = Common::Experiments;
	const uint32_t lane_width  = lane == 0 ? 1281u : 684u;
	const uint32_t lane_height = lane == 0 ? 720u : 384u;
	const uint64_t viewport_class =
	    Exp::PanelTraceOut332ViewportClass(vp_x, vp_y, vp_w,
	                                       vp_h, lane_width,
	                                       lane_height);
	const uint64_t scissor_class =
	    Exp::PanelTraceOut332ScissorClass(
	        scissor_left, scissor_top, scissor_right,
	        scissor_bottom, lane_width, lane_height);
	const uint64_t sig = Exp::PanelTraceOut332Signature(
	    lane, ps_hash, vs_hash, draw.index_count,
	    draw.instance_count, blend_enable, viewport_class,
	    scissor_class, tex_class, desc_class, learned_class,
	    guest_format, target_slot);
	auto&    state = g_out332_lanes[lane];
	uint64_t occ   = 0;
	const auto result = state.Offer(
	    episode, partition, sig, rt_addr, blend_enable,
	    viewport_class, scissor_class, known_tex, board_tex,
	    known_desc, learned_class, order, ms, order_delta, occ);
	if (result == Exp::PanelTraceOut332Registry<
	                  Exp::kPanelOut332LaneDistinctCap,
	                  Exp::kPanelOut332LaneTableSize>::Offer::Log) {
		std::printf(
		    "NHL27PANELTRACE: src=draw outfix348-%s "
		    "outfix348=1 episode=%llu ms=%lld tick=%llu "
		    "frame=%lld order=%llu order_delta=%lld "
		    "partition=%llu bits=0x%llx pshash=0x%016llx "
		    "vshash=0x%016llx draw=%u,%u,%u rt_count=%llu "
		    "rt=[%s] tex_count=%llu tex=[%s] "
		    "desc_count=%llu desc=[%s] "
		    "scissor=%d,%d,%d,%d "
		    "viewport=%.2f,%.2f,%.2f,%.2f "
		    "vp_class=%llu scissor_class=%llu "
		    "tex_class=%llu desc_class=%llu "
		    "learned_class=%llu blend=%u slot=%u "
		    "sig=0x%016llx occ=%llu logged_ep=%llu "
		    "overflow_distinct_ep=%llu distinct=%llu "
		    "registry_full=%u\n",
		    Out332LaneName(lane),
		    static_cast<unsigned long long>(episode),
		    static_cast<long long>(ms),
		    static_cast<unsigned long long>(tick),
		    static_cast<long long>(frame),
		    static_cast<unsigned long long>(order),
		    static_cast<long long>(order_delta),
		    static_cast<unsigned long long>(partition),
		    static_cast<unsigned long long>(
		        lane == 0 ? Exp::kPanelOut332RelSceneRt
		                  : Exp::kPanelOut332RelMidRt),
		    static_cast<unsigned long long>(ps_hash),
		    static_cast<unsigned long long>(vs_hash),
		    draw.index_count, draw.instance_count,
		    draw.first_instance,
		    static_cast<unsigned long long>(rt_count),
		    rt_list.buf,
		    static_cast<unsigned long long>(tex_count),
		    tex_list.buf,
		    static_cast<unsigned long long>(desc_count),
		    desc_list.buf, scissor_left, scissor_top,
		    scissor_right, scissor_bottom,
		    static_cast<double>(vp_x),
		    static_cast<double>(vp_y),
		    static_cast<double>(vp_w),
		    static_cast<double>(vp_h),
		    static_cast<unsigned long long>(viewport_class),
		    static_cast<unsigned long long>(scissor_class),
		    static_cast<unsigned long long>(tex_class),
		    static_cast<unsigned long long>(desc_class),
		    static_cast<unsigned long long>(learned_class),
		    blend_enable ? 1u : 0u, target_slot,
		    static_cast<unsigned long long>(sig),
		    static_cast<unsigned long long>(occ),
		    static_cast<unsigned long long>(
		        state.registry.logged_ep),
		    static_cast<unsigned long long>(
		        state.registry.overflow_distinct_ep),
		    static_cast<unsigned long long>(
		        state.registry.distinct),
		    state.registry.registry_full ? 1u : 0u);
		std::fflush(stdout);
	}
	const bool plausible = Exp::PanelTraceOut332Plausible(
	    partition, known_tex, board_tex, viewport_class,
	    scissor_class);
	if (!state.WantCand(episode, plausible)) {
		return;
	}
	uint64_t   rt_hash = 0, rt_nonzero = 0, rt_sample = 0;
	OutFix332List rt_chunk_list;
	const bool rt_ok = Out332SampleBackingStratified(
	    rt_addr, rt_size, rt_hash, rt_nonzero, rt_sample,
	    &rt_chunk_list);
	std::printf(
	    "NHL27PANELTRACE: src=draw outfix348-%s-cand "
	    "outfix348=1 episode=%llu ms=%lld tick=%llu "
	    "frame=%lld order=%llu order_delta=%lld "
	    "partition=%llu pshash=0x%016llx "
	    "vshash=0x%016llx draw=%u,%u,%u rt_count=%llu "
	    "rt=[%s] tex_count=%llu tex=[%s] desc_count=%llu "
	    "desc=[%s] scissor=%d,%d,%d,%d "
	    "viewport=%.2f,%.2f,%.2f,%.2f "
	    "rt_before_ok=%u rt_before_hash=0x%016llx "
	    "rt_before_nonzero=%llu rt_sample_bytes=%llu "
	    "rt_chunks=[%s] cand_seen_ep=%llu "
	    "cand_logged_ep=%llu cand_overflow_ep=%llu\n",
	    Out332LaneName(lane),
	    static_cast<unsigned long long>(episode),
	    static_cast<long long>(ms),
	    static_cast<unsigned long long>(tick),
	    static_cast<long long>(frame),
	    static_cast<unsigned long long>(order),
	    static_cast<long long>(order_delta),
	    static_cast<unsigned long long>(partition),
	    static_cast<unsigned long long>(ps_hash),
	    static_cast<unsigned long long>(vs_hash),
	    draw.index_count, draw.instance_count,
	    draw.first_instance,
	    static_cast<unsigned long long>(rt_count), rt_list.buf,
	    static_cast<unsigned long long>(tex_count), tex_list.buf,
	    static_cast<unsigned long long>(desc_count),
	    desc_list.buf, scissor_left, scissor_top, scissor_right,
	    scissor_bottom, static_cast<double>(vp_x),
	    static_cast<double>(vp_y), static_cast<double>(vp_w),
	    static_cast<double>(vp_h), rt_ok ? 1u : 0u,
	    static_cast<unsigned long long>(rt_hash),
	    static_cast<unsigned long long>(rt_nonzero),
	    static_cast<unsigned long long>(rt_sample),
	    rt_chunk_list.buf,
	    static_cast<unsigned long long>(state.cand_seen_ep),
	    static_cast<unsigned long long>(state.cand_logged_ep),
	    static_cast<unsigned long long>(state.cand_overflow_ep));
	std::fflush(stdout);
	state.ArmPending(episode, ps_hash, order, rt_addr, rt_size,
	                 rt_hash, rt_nonzero, rt_ok);
}
static void LogOutFix332Outside(
    const CommandBuffer& buffer, const DrawCallInfo& draw,
    const DrawRenderState& state,
    std::span<const PreparedBindings> vertex_bindings,
    const PreparedBindings* pixel,
    std::span<const RenderColorInfo> colors, uint64_t tick,
    uint64_t ps_hash) {
	namespace Exp = Common::Experiments;
	if (!Exp::Enabled(Exp::PanelTraceProbe)) {
		return;
	}
	static std::mutex                out_mutex;
	static Exp::PanelTraceOut332State out_state;
	static Exp::PanelTraceOut332CandState cand_state;
	// Pending candidate after-sample: taken at the first
	// in-window draw after the candidate (matching or
	// outside), before that draw's own census/witness
	// work, with draws_between named. A pending slot from
	// an earlier episode is dropped (window ended; the
	// before-sample on the cand line still stands).
	const auto take_pending = [&](uint64_t episode,
	                              uint64_t order) {
		if (!cand_state.pending) {
			return;
		}
		if (cand_state.pending_episode != episode) {
			cand_state.pending = false;
			return;
		}
		uint64_t hash = 0, nonzero = 0, sample_bytes = 0;
		const bool ok = Out332SampleBackingStratified(
		    cand_state.pending_rt_addr,
		    cand_state.pending_rt_size, hash, nonzero,
		    sample_bytes, nullptr);
		std::printf(
		    "NHL27PANELTRACE: src=draw outfix348-candafter "
		    "outfix348=1 episode=%llu tick=%llu "
		    "pshash=0x%016llx cand_order=%llu order=%llu "
		    "draws_between=%llu rt_addr=0x%llx rt_size=%llu "
		    "before_ok=%u before_hash=0x%016llx "
		    "before_nonzero=%llu after_ok=%u "
		    "after_hash=0x%016llx after_nonzero=%llu "
		    "sample_bytes=%llu changed=%u\n",
		    static_cast<unsigned long long>(episode),
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(
		        cand_state.pending_pshash),
		    static_cast<unsigned long long>(
		        cand_state.pending_order),
		    static_cast<unsigned long long>(order),
		    static_cast<unsigned long long>(
		        order > cand_state.pending_order
		            ? order - cand_state.pending_order - 1
		            : 0),
		    static_cast<unsigned long long>(
		        cand_state.pending_rt_addr),
		    static_cast<unsigned long long>(
		        cand_state.pending_rt_size),
		    cand_state.pending_before_ok ? 1u : 0u,
		    static_cast<unsigned long long>(
		        cand_state.pending_before_hash),
		    static_cast<unsigned long long>(
		        cand_state.pending_before_nonzero),
		    ok ? 1u : 0u,
		    static_cast<unsigned long long>(hash),
		    static_cast<unsigned long long>(nonzero),
		    static_cast<unsigned long long>(sample_bytes),
		    (ok && cand_state.pending_before_ok &&
		     hash != cand_state.pending_before_hash)
		        ? 1u
		        : 0u);
		std::fflush(stdout);
		cand_state.pending = false;
	};
	bool matching = false;
	if (ps_hash == Exp::kPanelG71G62BoardPshash &&
	    PanelTraceDrawBoardTexBound(pixel)) {
		for (const auto& color: colors) {
			const auto& rt_info = color.desc.info;
			if (!PanelTraceFamily(
			        PanelTraceDrawFormatCode(rt_info.pixel_format),
			        rt_info.extent.width, rt_info.extent.height)) {
				matching = true;
				break;
			}
		}
	}
	uint64_t episode   = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	if (matching) {
		std::lock_guard lock {out_mutex};
		// #327: known-before-teach snapshot for exact-
		// extent offers (cap 16 targets; beyond that the
		// post-teach state is read, named in REPORT).
		bool known_addr327[16]   = {};
		bool known_extent327[16] = {};
		for (size_t i = 0; i < colors.size() && i < 16; i++) {
			const auto& rt_info = colors[i].desc.info;
			known_addr327[i] =
			    out_state.RtAddrKnown(rt_info.data.address);
			known_extent327[i] = out_state.RtExtentKnown(
			    rt_info.extent.width, rt_info.extent.height);
		}
		for (const auto& color: colors) {
			const auto& rt_info = color.desc.info;
			if (!PanelTraceFamily(
			        PanelTraceDrawFormatCode(rt_info.pixel_format),
			        rt_info.extent.width, rt_info.extent.height)) {
				out_state.LearnRt(rt_info.data.address,
				                  rt_info.extent.width,
				                  rt_info.extent.height);
			}
		}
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
		const int64_t frame = static_cast<int64_t>(
		    buffer.GetContext().GetGpu().GetFrameNum());
		const uint64_t order =
		    out_state.NoteMatching(episode, frame);
		take_pending(episode, order);
		Out332TakePending(0, episode, order, tick);
		Out332TakePending(1, episode, order, tick);
		// #327 matching exact-extent offers (partition
		// matching; board tex bound by definition, desc
		// not scanned on this path).
		{
			const auto& svp327 =
			    buffer.GetRegisters().GetScreenViewport();
			const auto& vp327 = svp327.viewports[0];
			const auto& vs_info327 = state.vertex_info[0];
			const uint64_t vs_hash327 =
			    vs_info327.stage
			        ? vs_info327.stage.program->shader_hash
			        : 0;
			OutFix332List rt_list327;
			for (size_t i = 0; i < colors.size() && i < 4;
			     i++) {
				const auto& rt_info = colors[i].desc.info;
				const auto& blend327 =
				    buffer.GetRegisters().GetBlendControl(
				        colors[i].target_slot);
				rt_list327.Add(
				    "%sslot%u:%llx:%llu:%ux%u:g%u:p%u:blend%u",
				    i == 0 ? "" : ",", colors[i].target_slot,
				    static_cast<unsigned long long>(
				        rt_info.data.address),
				    static_cast<unsigned long long>(
				        rt_info.data.size),
				    rt_info.extent.width,
				    rt_info.extent.height,
				    static_cast<uint32_t>(rt_info.guest_format),
				    static_cast<uint32_t>(rt_info.pixel_format),
				    blend327.enable ? 1u : 0u);
			}
			const OutFix332List empty_list327;
			for (size_t i = 0; i < colors.size(); i++) {
				const auto& rt_info = colors[i].desc.info;
				const int64_t lane327 =
				    Exp::PanelTraceOut332LaneOf(
				        rt_info.extent.width,
				        rt_info.extent.height);
				if (lane327 < 0) {
					continue;
				}
				const bool addr_known327 =
				    i < 16 ? known_addr327[i]
				           : out_state.RtAddrKnown(
				                 rt_info.data.address);
				const bool extent_known327 =
				    i < 16 ? known_extent327[i]
				           : out_state.RtExtentKnown(
				                 rt_info.extent.width,
				                 rt_info.extent.height);
				Out332OfferDraw(
				    static_cast<uint64_t>(lane327), episode,
				    ms, tick, frame, order, 0,
				    Exp::kPanelOut332PartMatching, ps_hash,
				    vs_hash327, draw, colors.size(),
				    rt_list327, 0, empty_list327, 0,
				    empty_list327,
				    svp327.screen_scissor_left,
				    svp327.screen_scissor_top,
				    svp327.screen_scissor_right,
				    svp327.screen_scissor_bottom,
				    vp327.xoffset - vp327.xscale,
				    vp327.yoffset - vp327.yscale,
				    vp327.xscale * 2.0f,
				    vp327.yscale * 2.0f,
				    rt_info.data.address, rt_info.data.size,
				    colors[i].target_slot,
				    static_cast<uint32_t>(rt_info.guest_format),
				    buffer.GetRegisters()
				        .GetBlendControl(colors[i].target_slot)
				        .enable,
				    Exp::kPanelOut332TexBoard,
				    Exp::kPanelOut332DescNotScan, true, true,
				    false,
				    Exp::PanelTraceOut332LearnedClass(
				        addr_known327, extent_known327));
			}
		}
		const int64_t eval_index =
		    out_state.WantSummary(episode, ms);
		if (eval_index >= 0) {
			LogOut332Summary(out_state, cand_state, episode,
			                 eval_index, ms, tick, frame);
		}
		return;
	}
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
	const int64_t frame = static_cast<int64_t>(
	    buffer.GetContext().GetGpu().GetFrameNum());
	std::lock_guard lock {out_mutex};
	const uint64_t  order = out_state.NoteOutside(episode);
	take_pending(episode, order);
	Out332TakePending(0, episode, order, tick);
	Out332TakePending(1, episode, order, tick);
	// Late eval3 (#326): final-overflow summary on the
	// first outside draw at/after 9000 ms if no matching
	// draw carried it; snapshot excludes this draw's own
	// relevance bits (lower bound by one draw, named).
	const int64_t late_eval =
	    out_state.WantLateSummary(episode, ms);
	if (late_eval >= 0) {
		LogOut332Summary(out_state, cand_state, episode,
		                 late_eval, ms, tick, frame);
	}
	uint64_t bits       = 0;
	uint32_t rt_width   = 0;
	uint32_t rt_height  = 0;
	uint64_t rt0_addr   = 0;
	uint64_t rt0_size   = 0;
	OutFix332List rt_list;
	for (size_t i = 0; i < colors.size(); i++) {
		const auto& color   = colors[i];
		const auto& rt_info = color.desc.info;
		if (i == 0) {
			rt_width  = rt_info.extent.width;
			rt_height = rt_info.extent.height;
			rt0_addr  = rt_info.data.address;
			rt0_size  = rt_info.data.size;
		}
		bits |= Exp::PanelTraceOut332RtBits(
		    out_state.RtAddrKnown(rt_info.data.address),
		    out_state.RtExtentKnown(rt_info.extent.width,
		                            rt_info.extent.height),
		    rt_info.extent.width, rt_info.extent.height);
		if (i < 4) {
			const auto& blend = buffer.GetRegisters().GetBlendControl(
			    color.target_slot);
			rt_list.Add(
			    "%sslot%u:%llx:%llu:%ux%u:g%u:p%u:blend%u",
			    i == 0 ? "" : ",", color.target_slot,
			    static_cast<unsigned long long>(
			        rt_info.data.address),
			    static_cast<unsigned long long>(rt_info.data.size),
			    rt_info.extent.width, rt_info.extent.height,
			    static_cast<uint32_t>(rt_info.guest_format),
			    static_cast<uint32_t>(rt_info.pixel_format),
			    blend.enable ? 1u : 0u);
		}
	}
	if ((bits & Exp::kPanelOut332RelRtAddr) != 0 &&
	    out_state.AfterComposite(frame, order)) {
		bits |= Exp::kPanelOut332RelAfterComposite;
	}
	const bool cand_pshash =
	    Exp::PanelTraceOut332IsNamedCandidate(ps_hash);
	uint64_t slot_hash  = 0xcbf29ce484222325ull;
	uint64_t tex_count  = 0;
	uint64_t desc_count = 0;
	OutFix332List tex_list;
	OutFix332List desc_list;
	OutFix332List cand_tex_list;
	uint64_t cand_tex_addrs[4] = {};
	uint64_t cand_tex_sizes[4] = {};
	uint64_t cand_tex_sample_count = 0;
	const bool size_scan =
	    PanelTraceSmallQuad(draw.index_count) ||
	    cand_pshash ||
	    (bits & (Exp::kPanelOut332RelRtAddr |
	             Exp::kPanelOut332RelRtLogoExtent)) != 0;
	if (!size_scan) {
		out_state.NoteSizeScanSkipped(episode);
	} else {
		if (pixel != nullptr) {
			const auto consider_tex =
			    [&](const TextureBinding& binding, int64_t slot) {
				    if (!binding.image_id) {
					    return;
				    }
				    ++tex_count;
				    const auto& info = binding.desc.info;
				    cand_tex_list.Add(
				        "%ss%lld:%llx:%llu:%ux%u:g%u",
				        cand_tex_list.off == 0 ? "" : ",",
				        static_cast<long long>(slot),
				        static_cast<unsigned long long>(
				            info.data.address),
				        static_cast<unsigned long long>(
				            info.data.size),
				        info.extent.width, info.extent.height,
				        static_cast<uint32_t>(
				            info.guest_format));
				    bool sampled = false;
				    for (uint64_t i = 0;
				         i < cand_tex_sample_count; i++) {
					    sampled = sampled ||
					              cand_tex_addrs[i] ==
					                  info.data.address;
				    }
				    if (!sampled &&
				        cand_tex_sample_count < 4 &&
				        info.data.address != 0) {
					    cand_tex_addrs
					        [cand_tex_sample_count] =
					        info.data.address;
					    cand_tex_sizes
					        [cand_tex_sample_count] =
					        info.data.size;
					    ++cand_tex_sample_count;
				    }
				    const bool known =
				        Exp::PanelTraceOut332TexExtentKnown(
				            info.extent.width,
				            info.extent.height) ||
				        Exp::PanelTraceOut332TexSizeKnown(
				            info.data.size);
				    if (!known) {
					    return;
				    }
				    bits |= Exp::kPanelOut332RelTexSize;
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash,
				        static_cast<uint64_t>(slot + 2));
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash, info.extent.width);
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash, info.extent.height);
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash, info.data.size);
				    tex_list.Add(
				        "%ss%lld:%llx:%llu:%ux%u:g%u",
				        tex_list.off == 0 ? "" : ",",
				        static_cast<long long>(slot),
				        static_cast<unsigned long long>(
				            info.data.address),
				        static_cast<unsigned long long>(
				            info.data.size),
				        info.extent.width, info.extent.height,
				        static_cast<uint32_t>(
				            info.guest_format));
			    };
			for (size_t i = 0; i < pixel->images.size(); i++) {
				consider_tex(pixel->images[i],
				             static_cast<int64_t>(i));
			}
			for (size_t k = 0; k < pixel->table_images.size();
			     k++) {
				consider_tex(pixel->table_images[k], -1);
			}
		}
		const auto consider_desc =
		    [&](const PreparedBindings& bindings, char stage_kind,
		        uint32_t stage) {
			    for (size_t i = 0;
			         i < bindings.buffer_sources.size(); i++) {
				    ++desc_count;
				    const auto& source =
				        bindings.buffer_sources[i];
				    if (Exp::PanelTraceOut332BufferSizeUbiquitous(
				            source.size)) {
					    bits |=
					        Exp::kPanelOut332RelUbiquitous;
					    continue;
				    }
				    if (!Exp::PanelTraceOut332BufferSizeKnown(
				            source.size)) {
					    continue;
				    }
				    bits |= Exp::kPanelOut332RelBufferSize;
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash, stage_kind);
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash, stage);
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash, i);
				    slot_hash = Exp::PanelTraceOutFix332Hash(
				        slot_hash, source.size);
				    desc_list.Add(
				        "%s%c%u.%llu:%llx:%llu",
				        desc_list.off == 0 ? "" : ",",
				        stage_kind, stage,
				        static_cast<unsigned long long>(i),
				        static_cast<unsigned long long>(
				            source.address),
				        static_cast<unsigned long long>(
				            source.size));
			    }
		    };
		for (size_t stage = 0; stage < vertex_bindings.size();
		     stage++) {
			consider_desc(vertex_bindings[stage], 'v',
			              static_cast<uint32_t>(stage));
		}
		if (pixel != nullptr) {
			consider_desc(*pixel, 'p', 0);
		}
	}
	// #327 exact-extent offers + near-extent histogram.
	// Tex/desc classification reuses the size scan above
	// (small quads already scan; large offers are
	// tex_class=not_scanned_large). Offers regardless of
	// learned status; partition sums to offers.
	{
		bool any_exact327 = false;
		for (const auto& color: colors) {
			any_exact327 = any_exact327 ||
			    Exp::PanelTraceOut332LaneOf(
			        color.desc.info.extent.width,
			        color.desc.info.extent.height) >= 0;
		}
		const bool board_tex327 =
		    any_exact327 && PanelTraceDrawBoardTexBound(pixel);
		const uint64_t tex_class327 =
		    !size_scan ? Exp::kPanelOut332TexNotScan
		    : board_tex327
		        ? Exp::kPanelOut332TexBoard
		        : (bits & Exp::kPanelOut332RelTexSize) != 0
		            ? Exp::kPanelOut332TexKnown
		            : tex_count > 0 ? Exp::kPanelOut332TexOther
		                            : Exp::kPanelOut332TexNone;
		const uint64_t desc_class327 =
		    !size_scan ? Exp::kPanelOut332DescNotScan
		    : (bits & Exp::kPanelOut332RelBufferSize) != 0
		        ? Exp::kPanelOut332DescKnown
		        : (bits & Exp::kPanelOut332RelUbiquitous) != 0
		            ? Exp::kPanelOut332DescUbiq
		            : Exp::kPanelOut332DescNone;
		const auto& svp327 =
		    buffer.GetRegisters().GetScreenViewport();
		const auto& vp327 = svp327.viewports[0];
		const auto& vs_info327 = state.vertex_info[0];
		const uint64_t vs_hash327 =
		    vs_info327.stage
		        ? vs_info327.stage.program->shader_hash
		        : 0;
		const uint64_t partition327 =
		    Exp::PanelTraceOut332Partition(
		        false, draw.index_count,
		        out_state.AfterComposite(frame, order));
		const int64_t delta327 =
		    frame == out_state.last_composite_frame &&
		            out_state.last_composite_order != 0
		        ? static_cast<int64_t>(order) -
		              static_cast<int64_t>(
		                  out_state.last_composite_order)
		        : -1;
		for (const auto& color: colors) {
			const auto& rt_info = color.desc.info;
			const int64_t lane327 =
			    Exp::PanelTraceOut332LaneOf(
			        rt_info.extent.width,
			        rt_info.extent.height);
			const bool addr_known327 =
			    out_state.RtAddrKnown(rt_info.data.address);
			const bool extent_known327 =
			    out_state.RtExtentKnown(rt_info.extent.width,
			                            rt_info.extent.height);
			if (lane327 < 0) {
				if ((addr_known327 || extent_known327) &&
				    !Exp::PanelTraceOut332SmallStripExtent(
				        rt_info.extent.width,
				        rt_info.extent.height) &&
				    !Exp::PanelTraceOut332SceneExtent(
				        rt_info.extent.width,
				        rt_info.extent.height)) {
					g_out332_near.Offer(
					    episode, rt_info.extent.width,
					    rt_info.extent.height);
				}
				continue;
			}
			Out332OfferDraw(
			    static_cast<uint64_t>(lane327), episode, ms,
			    tick, frame, order, delta327, partition327,
			    ps_hash, vs_hash327, draw, colors.size(),
			    rt_list, tex_count, tex_list, desc_count,
			    desc_list, svp327.screen_scissor_left,
			    svp327.screen_scissor_top,
			    svp327.screen_scissor_right,
			    svp327.screen_scissor_bottom,
			    vp327.xoffset - vp327.xscale,
			    vp327.yoffset - vp327.yscale,
			    vp327.xscale * 2.0f, vp327.yscale * 2.0f,
			    rt_info.data.address, rt_info.data.size,
			    color.target_slot,
			    static_cast<uint32_t>(rt_info.guest_format),
			    buffer.GetRegisters()
			        .GetBlendControl(color.target_slot)
			        .enable,
			    tex_class327, desc_class327,
			    tex_class327 == Exp::kPanelOut332TexBoard ||
			        tex_class327 == Exp::kPanelOut332TexKnown,
			    board_tex327,
			    desc_class327 == Exp::kPanelOut332DescKnown,
			    Exp::PanelTraceOut332LearnedClass(
			        addr_known327, extent_known327));
		}
	}
	const uint64_t tier = Exp::PanelTraceOut332Tier(bits);
	const auto&    vs_info = state.vertex_info[0];
	const uint64_t vs_hash =
	    vs_info.stage ? vs_info.stage.program->shader_hash : 0;
	const auto& svp = buffer.GetRegisters().GetScreenViewport();
	const auto& vp  = svp.viewports[0];
	const int64_t order_delta =
	    frame == out_state.last_composite_frame &&
	            out_state.last_composite_order != 0
	        ? static_cast<int64_t>(order) -
	              static_cast<int64_t>(
	                  out_state.last_composite_order)
	        : -1;
	if (tier == 0) {
		if (bits != 0) {
			out_state.NoteCounterOnly(episode, bits);
		}
	} else {
		const uint64_t sig = Exp::PanelTraceOut332Signature(
		    ps_hash, tier, rt_width, rt_height, draw.index_count,
		    slot_hash);
		uint64_t   occ    = 0;
		const auto result =
		    out_state.OfferRelevant(episode, bits, tier, sig, occ);
		if (result == Exp::PanelTraceOut332State::Offer::Log) {
			std::printf(
			    "NHL27PANELTRACE: src=draw outfix348-outdraw "
			    "outfix348=1 episode=%llu ms=%lld tick=%llu "
			    "frame=%lld order=%llu order_delta=%lld "
			    "last_composite_frame=%lld "
			    "last_composite_order=%llu tier=%llu "
			    "bits=0x%llx pshash=0x%016llx "
			    "vshash=0x%016llx draw=%u,%u,%u rt_count=%llu "
			    "rt=[%s] tex_count=%llu tex=[%s] "
			    "desc_count=%llu desc=[%s] scissor=%d,%d,%d,%d "
			    "viewport=%.2f,%.2f,%.2f,%.2f "
			    "sig=0x%016llx occ=%llu logged_ep_tier=%llu "
			    "logged_session=%llu overflow_ep_tier=%llu\n",
			    static_cast<unsigned long long>(episode),
			    static_cast<long long>(ms),
			    static_cast<unsigned long long>(tick),
			    static_cast<long long>(frame),
			    static_cast<unsigned long long>(order),
			    static_cast<long long>(order_delta),
			    static_cast<long long>(
			        out_state.last_composite_frame),
			    static_cast<unsigned long long>(
			        out_state.last_composite_order),
			    static_cast<unsigned long long>(tier),
			    static_cast<unsigned long long>(bits),
			    static_cast<unsigned long long>(ps_hash),
			    static_cast<unsigned long long>(vs_hash),
			    draw.index_count, draw.instance_count,
			    draw.first_instance,
			    static_cast<unsigned long long>(colors.size()),
			    rt_list.buf,
			    static_cast<unsigned long long>(tex_count),
			    tex_list.buf,
			    static_cast<unsigned long long>(desc_count),
			    desc_list.buf, svp.screen_scissor_left,
			    svp.screen_scissor_top, svp.screen_scissor_right,
			    svp.screen_scissor_bottom,
			    static_cast<double>(vp.xoffset - vp.xscale),
			    static_cast<double>(vp.yoffset - vp.yscale),
			    static_cast<double>(vp.xscale * 2.0f),
			    static_cast<double>(vp.yscale * 2.0f),
			    static_cast<unsigned long long>(sig),
			    static_cast<unsigned long long>(occ),
			    static_cast<unsigned long long>(
			        out_state.logged_ep[tier - 1]),
			    static_cast<unsigned long long>(
			        out_state.logged_session),
			    static_cast<unsigned long long>(
			        out_state.overflow_ep[tier - 1]));
			std::fflush(stdout);
		}
	}
	// Candidate witness: independent of the outdraw
	// dedup/cap result (a repeat/overflow/counter-only
	// candidate draw is still witnessed under its own
	// caps), in-window only.
	uint64_t cand_occ = 0;
	if (!cand_state.Want(episode, ps_hash, tier, cand_occ)) {
		return;
	}
	uint64_t rt_hash = 0, rt_nonzero = 0, rt_sample = 0;
	OutFix332List rt_chunk_list;
	const bool rt_ok = Out332SampleBackingStratified(
	    rt0_addr, rt0_size, rt_hash, rt_nonzero, rt_sample,
	    &rt_chunk_list);
	OutFix332List tex_sample_list;
	for (uint64_t i = 0; i < cand_tex_sample_count; i++) {
		uint64_t hash = 0, nonzero = 0, sample = 0;
		const bool ok = Out332SampleBacking(
		    cand_tex_addrs[i], cand_tex_sizes[i], hash, nonzero,
		    sample);
		tex_sample_list.Add(
		    "%s%llx:ok%u:hash%016llx:nz%llu:bytes%llu",
		    tex_sample_list.off == 0 ? "" : ",",
		    static_cast<unsigned long long>(cand_tex_addrs[i]),
		    ok ? 1u : 0u,
		    static_cast<unsigned long long>(hash),
		    static_cast<unsigned long long>(nonzero),
		    static_cast<unsigned long long>(sample));
	}
	std::printf(
	    "NHL27PANELTRACE: src=draw outfix348-cand "
	    "outfix348=1 episode=%llu ms=%lld tick=%llu frame=%lld "
	    "order=%llu order_delta=%lld tier=%llu bits=0x%llx "
	    "pshash=0x%016llx vshash=0x%016llx draw=%u,%u,%u "
	    "rt_count=%llu rt=[%s] tex_count=%llu tex=[%s] "
	    "desc_count=%llu desc=[%s] scissor=%d,%d,%d,%d "
	    "viewport=%.2f,%.2f,%.2f,%.2f "
	    "rt_before_ok=%u rt_before_hash=0x%016llx "
	    "rt_before_nonzero=%llu rt_sample_bytes=%llu "
	    "rt_chunks=[%s] "
	    "tex_sample=[%s] cand_occ=%llu cand_seen_ep=%llu "
	    "cand_logged_ep=%llu cand_overflow_ep=%llu\n",
	    static_cast<unsigned long long>(episode),
	    static_cast<long long>(ms),
	    static_cast<unsigned long long>(tick),
	    static_cast<long long>(frame),
	    static_cast<unsigned long long>(order),
	    static_cast<long long>(order_delta),
	    static_cast<unsigned long long>(tier),
	    static_cast<unsigned long long>(bits),
	    static_cast<unsigned long long>(ps_hash),
	    static_cast<unsigned long long>(vs_hash), draw.index_count,
	    draw.instance_count, draw.first_instance,
	    static_cast<unsigned long long>(colors.size()), rt_list.buf,
	    static_cast<unsigned long long>(tex_count),
	    cand_tex_list.buf,
	    static_cast<unsigned long long>(desc_count), desc_list.buf,
	    svp.screen_scissor_left, svp.screen_scissor_top,
	    svp.screen_scissor_right, svp.screen_scissor_bottom,
	    static_cast<double>(vp.xoffset - vp.xscale),
	    static_cast<double>(vp.yoffset - vp.yscale),
	    static_cast<double>(vp.xscale * 2.0f),
	    static_cast<double>(vp.yscale * 2.0f), rt_ok ? 1u : 0u,
	    static_cast<unsigned long long>(rt_hash),
	    static_cast<unsigned long long>(rt_nonzero),
	    static_cast<unsigned long long>(rt_sample),
	    rt_chunk_list.buf, tex_sample_list.buf,
	    static_cast<unsigned long long>(cand_occ),
	    static_cast<unsigned long long>(cand_state.seen_ep),
	    static_cast<unsigned long long>(cand_state.logged_ep),
	    static_cast<unsigned long long>(cand_state.overflow_ep));
	std::fflush(stdout);
	cand_state.ArmPending(episode, ps_hash, order, rt0_addr,
	                      rt0_size, rt_hash, rt_nonzero, rt_ok);
}

static void LogDrawStateIfNeeded(const CommandBuffer& buffer, const DrawCallInfo& draw,
	                             const DrawRenderState& state, uint32_t index_type_and_size,
                                 const void* index_addr) {
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	if (!draw.IsIndexed() && !Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		return;
	}

	if (state.ps_active) {
		LogDrawTargetState(draw.Name(), state.colors[0], *state.depth, buffer, state.ps_input_info,
		                   draw.index_count, 0);
	}
	LogDrawInputState(buffer, state.colors[0], state.vertex_info[0], index_type_and_size,
	                  draw.index_count, index_addr);
}

static void EmitDrawPrimitives(const HW::UserConfig& ucfg, CommandRecorder vk_buffer,
                               const DrawCallInfo& draw, const DrawEmitInfo& emit) {
	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kPointList:
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip:
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kPolygon:
		case Prospero::PrimitiveType::kRectListLegacy:
		case Prospero::PrimitiveType::kPatch:
			if (draw.IsIndexed()) {
				vk_buffer.drawIndexed(draw.index_count, draw.instance_count, 0, emit.vertex_offset,
				                      emit.first_instance);
			} else {
				vk_buffer.draw(draw.index_count, draw.instance_count,
				               static_cast<uint32_t>(emit.vertex_offset), emit.first_instance);
			}
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			EXIT_NOT_IMPLEMENTED((draw.index_count & 0x3u) != 0);
			for (uint32_t i = 0; i < draw.index_count; i += 4) {
				if (draw.IsIndexed()) {
					vk_buffer.drawIndexed(4, draw.instance_count, i, emit.vertex_offset,
					                      emit.first_instance);
				} else {
					vk_buffer.draw(4, draw.instance_count,
					               i + static_cast<uint32_t>(emit.vertex_offset),
					               emit.first_instance);
				}
			}
			break;
		default: EXIT("unknown primitive type: %u\n", static_cast<uint32_t>(ucfg.GetPrimType()));
	}
}

// Pipeline and recording that the guest draw path last bound (KYTY_PIPELINE_MEMO).
struct GfxBindState {
	const void*       cmd {};
	uint64_t          tick  = 0;
	uint64_t          epoch = 0;
	vk::Pipeline      pipeline {};
};

bool RenderExecutor::CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
                                       const DrawEmitInfo& emit, DrawRenderState& state) {
	if (!buffer.GetRegisters().GetRenderControl().copy_depth_to_color) {
		return false;
	}
	auto& ucfg = buffer.GetUserConfig();
	const auto& hw = buffer.GetRegisters();
	auto& depth = state.depth_info;
	auto& color = state.color_info[0];
	EXIT_NOT_IMPLEMENTED(!m_context.GetGraphics().maintenance8_enabled ||

	                     !Prospero::IsRectList(ucfg.GetPrimType()) ||
	                     draw.IsIndexed() || draw.index_count != 3 || draw.instance_count != 1 ||
	                     emit.vertex_offset != 0 || emit.first_instance != 0 ||
	                     state.color_count != 1 || color.target_slot != 0 || !depth.image_id ||
	                     color.desc.info.samples != 1 ||
	                     depth.desc.info.extent.width != color.Extent().width ||
	                     depth.desc.info.extent.height != color.Extent().height ||
	                     depth.desc.view_info.layer_count != 1 ||
	                     color.desc.view_info.layer_count != 1 ||
	                     hw.GetBlendControl(0).enable || state.ps_input_info.ps_pixel_kill_enable ||
	                     state.ps_input_info.ps_depth_export_enable ||
	                     state.ps_input_info.ps_sample_mask_export_enable);
	vk::ImageAspectFlags feedback;
	const auto rendering = AcquireRenderTargets(buffer, &color, 1, depth, feedback);
	if (depth.load_clear_aspects) {
		m_context.GetCommandScheduler().BeginRendering(rendering);
	}
	auto& cache = m_context.GetTextureCache();
	auto& source = cache.GetImage(depth.image_id);
	auto& destination = cache.GetImage(color.image_id);
	EXIT_NOT_IMPLEMENTED((source.backing.format != vk::Format::eD32Sfloat &&
	                      source.backing.format != vk::Format::eD32SfloatS8Uint) ||
	                     destination.backing.format != vk::Format::eR32Sfloat);
	const auto rect = calc_final_scissor(hw.GetScreenViewport(), hw.GetScanModeControl(),
	                                    {rendering.width, rendering.height}, 0);
	if (rect.right > rect.left && rect.bottom > rect.top) {
		const vk::ImageCopy region {
		    {vk::ImageAspectFlagBits::eDepth, depth.desc.view_info.base_level,
		     depth.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {vk::ImageAspectFlagBits::eColor, color.desc.view_info.base_level,
		     color.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {static_cast<uint32_t>(rect.right - rect.left),
		     static_cast<uint32_t>(rect.bottom - rect.top), 1}};
		m_context.GetCommandScheduler().EndRendering();
		const auto command = buffer.Handle();
		source.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead,
		               {}, command);
		destination.Transit(vk::ImageLayout::eTransferDstOptimal,
		                    vk::AccessFlagBits2::eTransferWrite, {}, command);
		command.copyImage(source.backing.image, vk::ImageLayout::eTransferSrcOptimal,
		                  destination.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                  1, &region);
	}
	return true;
}



// Force-magenta per-draw bisect (#329 outfix348): selector +
// near-miss census at the ExecutePreparedDraw hook. Config from
// env once (variants need no rebuild). Ungated by default
// (KYTY_MAGENTA_GATE=1 restores the #328 episode window); census
// runs even with MODE=0. Returns the mode to apply to this draw
// (0 = normal). Log lines NHL27MAGENTA, bounded: census
// first-sight <=512 keys + summary <=1/60s, fires first 256 +
// summary per 1000, refusals 8/session. Pixel bindings are
// prepared before this hook, so s4/s5 extents are read from
// `pixel` only on a census first sight.
static const Common::Experiments::MagentaConfig& MagentaConfigOnce() {
	namespace Exp = Common::Experiments;
	static const Exp::MagentaConfig cfg = [] {
		const auto parsed = Exp::MagentaParseConfig(
		    std::getenv("KYTY_MAGENTA_MODE"), std::getenv("KYTY_MAGENTA_PS"),
		    std::getenv("KYTY_MAGENTA_RT"), std::getenv("KYTY_MAGENTA_INDEX"),
		    std::getenv("KYTY_MAGENTA_ORDINAL"),
		    std::getenv("KYTY_MAGENTA_GATE"),
		    std::getenv("KYTY_MAGENTA_CENSUS"),
		    std::getenv("KYTY_MAGENTA_WITNESS"),
		    std::getenv("KYTY_MAGENTA_SAMPLE_FORMAT"),
		    std::getenv("KYTY_MAGENTA_SAMPLE_SIZE"),
		    std::getenv("KYTY_MAGENTA_PANELCENSUS"),
	    std::getenv("KYTY_MAGENTA_WRITERCENSUS"),
	    std::getenv("KYTY_MAGENTA_FRAMEWITNESS"),
	    std::getenv("KYTY_MAGENTA_PLATESUB"),
	    std::getenv("KYTY_MAGENTA_TEXSEEN"),
	    std::getenv("KYTY_MAGENTA_FRAMECAP"),
	    std::getenv("KYTY_MAGENTA_PACKETCAP"),
	    std::getenv("KYTY_MAGENTA_UICAP"),
	    std::getenv("KYTY_MAGENTA_UICAP_PS"),
	    std::getenv("KYTY_MAGENTA_DEEPCAP"),
	    std::getenv("KYTY_MAGENTA_TSCAN"),
	    std::getenv("KYTY_MAGENTA_WWATCH"),
	    std::getenv("KYTY_MAGENTA_BCAP"));
		std::printf("NHL27MAGENTA config outfix348=1 mode=%u ps=0x%016llx "
		            "ps_any=%u rt=%ux%u rt_kind=%s index_exact=%lld "
		            "index_min=%lld ordinal=%lld gate=%u census=%u "
		            "witness=%u sample_format=%lld sample_size=%ux%u "
		            "panelcensus=%u writercensus=%u framewitness=%u "
		            "platesub=%u iocensus=%u texseen=%u framecap=%u "
	            "packetcap=%u uicap=%u uicap_ps=0x%016llx "
	            "deepcap=%u tscan=%u wwatch=%u bcap=%u parse_error=%d\n",
		            parsed.mode,
		            static_cast<unsigned long long>(parsed.ps_hash),
		            parsed.ps_any ? 1u : 0u, parsed.rt_width,
		            parsed.rt_height,
		            parsed.rt_kind == 1 ? "strip"
		            : parsed.rt_kind == 2 ? "any" : "exact",
		            static_cast<long long>(parsed.index_exact),
		            static_cast<long long>(parsed.index_min),
		            static_cast<long long>(parsed.ordinal), parsed.gate,
		            parsed.census, parsed.witness,
		            static_cast<long long>(parsed.sample_format),
		            parsed.sample_width, parsed.sample_height,
		            parsed.panel_census, parsed.writer_census,
		            parsed.frame_witness, parsed.plate_sub,
	            Exp::IoCensusOn() ? 1u : 0u, parsed.tex_seen,
	            parsed.frame_cap, parsed.packet_cap, parsed.ui_cap,
	            static_cast<unsigned long long>(parsed.ui_cap_ps),
	            parsed.deep_cap, parsed.tscan, parsed.wwatch,
	            parsed.bcap,
	            parsed.parse_error ? 1 : 0);
		std::fflush(stdout);
		return parsed;
	}();
	return cfg;
}

// #347 writer-watch TU: VEH + VirtualProtect arm/disarm +
// self-test + record drain. Core decisions in experiments.h
// (WWatchState). Windows only; elsewhere arm prints
// unsupported once and the gate cannot met. Records go to a
// fixed ring (no printf in the VEH); the draw hook drains
// NHL27WWATCH lines. Guest VA == host VA (identity map).
#if defined(_WIN32)
namespace {
struct WWatchRecord {
	uint64_t seq       = 0;
	int64_t  t_ms      = 0;
	uint32_t tid       = 0;
	uint64_t fault     = 0;
	uint64_t rip       = 0;
	uint64_t regs[16]  = {};
	uint64_t stack[16] = {};
	uint8_t  snap[32]  = {};
	uint8_t  rip_bytes[16] = {};
	uint32_t snap_ok   = 0;
	uint32_t rip_bytes_ok = 0;
	uint32_t kind      = 0; // classify kind; 9 = selftest
	uint32_t offset    = 0;
	uint64_t base      = 0;
	uint32_t page_idx  = 0;
	uint32_t tracker   = 0;
	uint32_t known_slot = 0;
};
constexpr uint32_t kWWatchRecordCap = 8192;
WWatchRecord       g_ww_records[kWWatchRecordCap];
std::atomic<uint64_t> g_ww_head {0};
uint64_t              g_ww_drained = 0;
std::atomic<uint64_t> g_ww_scratch {0};
std::atomic<bool>     g_ww_veh_installed {false};
int64_t               g_ww_last_summary_ms = 0;
uint64_t              g_ww_faults_at_arm = 0;
thread_local uint64_t g_ww_pending_fault = 0;
thread_local uint32_t g_ww_pending_page  = 0;
thread_local uint64_t g_ww_pending_seq   = 0;
thread_local bool     g_ww_pending       = false;

int64_t WWatchNowMs() {
	return static_cast<int64_t>(GetTickCount64());
}
uint32_t WWatchProtClass(uint64_t addr, bool& committed) {
	MEMORY_BASIC_INFORMATION mbi {};
	committed = false;
	if (VirtualQuery(reinterpret_cast<const void*>(
	                     static_cast<uintptr_t>(addr)),
	                 &mbi, sizeof(mbi)) == 0) {
		return Common::Experiments::kWWatchProtUnknown;
	}
	committed = mbi.State == MEM_COMMIT;
	const DWORD prot = mbi.Protect & 0xffu;
	if (prot == PAGE_READWRITE ||
	    prot == PAGE_EXECUTE_READWRITE) {
		return Common::Experiments::kWWatchProtRw;
	}
	if (prot == PAGE_READONLY || prot == PAGE_EXECUTE_READ) {
		return Common::Experiments::kWWatchProtRo;
	}
	if (prot == PAGE_NOACCESS) {
		return Common::Experiments::kWWatchProtNoAccess;
	}
	return Common::Experiments::kWWatchProtUnknown;
}
bool WWatchReadable(uint64_t addr, uint64_t size) {
	bool committed = false;
	const uint32_t prot = WWatchProtClass(addr, committed);
	if (!committed || (prot != Common::Experiments::kWWatchProtRw &&
	                   prot != Common::Experiments::kWWatchProtRo)) {
		return false;
	}
	// Same page for the whole read (callers keep size small
	// and page-contained or accept a short check).
	return (addr & ~0xfffull) ==
	       ((addr + size - 1) & ~0xfffull);
}
void WWatchFillRecord(WWatchRecord& rec, uint64_t fault,
                      const CONTEXT* ctx) {
	namespace Exp = Common::Experiments;
	rec.t_ms  = WWatchNowMs();
	rec.tid   = GetCurrentThreadId();
	rec.fault = fault;
	rec.rip   = ctx->Rip;
	rec.regs[0] = ctx->Rax;  rec.regs[1] = ctx->Rbx;
	rec.regs[2] = ctx->Rcx;  rec.regs[3] = ctx->Rdx;
	rec.regs[4] = ctx->Rsi;  rec.regs[5] = ctx->Rdi;
	rec.regs[6] = ctx->Rbp;  rec.regs[7] = ctx->Rsp;
	rec.regs[8] = ctx->R8;   rec.regs[9] = ctx->R9;
	rec.regs[10] = ctx->R10; rec.regs[11] = ctx->R11;
	rec.regs[12] = ctx->R12; rec.regs[13] = ctx->R13;
	rec.regs[14] = ctx->R14; rec.regs[15] = ctx->R15;
	if (WWatchReadable(ctx->Rsp, 128)) {
		std::memcpy(rec.stack,
		            reinterpret_cast<const void*>(
		                static_cast<uintptr_t>(ctx->Rsp)),
		            sizeof(rec.stack));
	}
	if (WWatchReadable(ctx->Rip, 16)) {
		std::memcpy(rec.rip_bytes,
		            reinterpret_cast<const void*>(
		                static_cast<uintptr_t>(ctx->Rip)),
		            sizeof(rec.rip_bytes));
		rec.rip_bytes_ok = 1;
	}
	rec.known_slot = Exp::g_wwatch.IsKnownSlot(fault) ? 1u : 0u;
}
LONG WINAPI WWatchVeh(PEXCEPTION_POINTERS ep) {
	namespace Exp = Common::Experiments;
	const auto* er = ep->ExceptionRecord;
	auto*       ctx = ep->ContextRecord;
	if (er->ExceptionCode == EXCEPTION_SINGLE_STEP) {
		if (!g_ww_pending) {
			return EXCEPTION_CONTINUE_SEARCH;
		}
		g_ww_pending = false;
		ctx->EFlags &= ~0x100u; // clear TF
		const uint64_t fault = g_ww_pending_fault;
		const uint64_t snap_addr = fault & ~31ull;
		WWatchRecord& rec =
		    g_ww_records[g_ww_pending_seq % kWWatchRecordCap];
		if (WWatchReadable(snap_addr, 32)) {
			std::memcpy(rec.snap,
			            reinterpret_cast<const void*>(
			                static_cast<uintptr_t>(snap_addr)),
			            32);
			rec.snap_ok = 1;
		}
		const bool scratch =
		    g_ww_scratch.load(std::memory_order_relaxed) != 0 &&
		    (fault & ~0xfffull) ==
		        g_ww_scratch.load(std::memory_order_relaxed);
		if (scratch) {
			rec.kind = 9;
			std::lock_guard lock {Exp::g_wwatch_mutex};
			Exp::g_wwatch.control_selftest = 1;
			return EXCEPTION_CONTINUE_EXECUTION;
		}
		uint32_t dw[8] = {};
		std::memcpy(dw, rec.snap, sizeof(dw));
		// Bases read lock-free (uint64 stores, benign race;
		// score cross-checks against deepcap/TSCAN lines).
		uint32_t offset = 0;
		uint64_t base   = 0;
		rec.kind = Exp::WWatchClassify(
		    dw, Exp::g_tscan.atlas,
		    Exp::g_tscan.board_placeholder,
		    Exp::g_tscan.placeholders,
		    Exp::g_tscan.placeholder_count, offset, base);
		rec.offset = offset;
		rec.base   = base;
		{
			std::lock_guard lock {Exp::g_wwatch_mutex};
			Exp::g_wwatch.NoteClassify(rec.kind);
		}
		// Preserve tracker CPU-dirty semantics for the
		// write we intercepted, then re-protect only if
		// the page is writable again (still ours). If it
		// stays RO the tracker owns it: stop owning.
		(void)LibKernel::Memory::HandleGpuFault(
		    PageFaultAccess::Write, fault);
		bool committed = false;
		const uint32_t prot =
		    WWatchProtClass(fault & ~0xfffull, committed);
		std::lock_guard lock {Exp::g_wwatch_mutex};
		auto& ww = Exp::g_wwatch;
		const uint32_t idx = g_ww_pending_page;
		if (idx < Exp::kWWatchPageCap &&
		    ww.page_state[idx] == Exp::kWWatchPageOwnedRo) {
			if (Exp::WWatchAfterStepAction(prot) == 1) {
				DWORD old = 0;
				if (VirtualProtect(
				        reinterpret_cast<void*>(
				            static_cast<uintptr_t>(
				                ww.page_addr[idx])),
				        Exp::kWWatchPageBytes,
				        PAGE_READONLY, &old) == 0) {
					ww.page_state[idx] =
					    Exp::kWWatchPageTracker;
					++ww.tracker_collision;
				}
			} else {
				ww.page_state[idx] =
				    Exp::kWWatchPageTracker;
				++ww.tracker_collision;
			}
		}
		return EXCEPTION_CONTINUE_EXECUTION;
	}
	if (er->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
	    er->NumberParameters < 2 ||
	    er->ExceptionInformation[0] != 1) { // write only
		return EXCEPTION_CONTINUE_SEARCH;
	}
	const uint64_t fault =
	    static_cast<uint64_t>(er->ExceptionInformation[1]);
	const uint64_t scratch =
	    g_ww_scratch.load(std::memory_order_relaxed);
	const bool is_scratch =
	    scratch != 0 && (fault & ~0xfffull) == scratch;
	std::lock_guard lock {Exp::g_wwatch_mutex};
	auto& ww = Exp::g_wwatch;
	uint32_t page_idx = Exp::kWWatchPageCap;
	if (!is_scratch) {
		if (!ww.armed || fault < ww.arm_start ||
		    fault >= ww.arm_end) {
			return EXCEPTION_CONTINUE_SEARCH;
		}
		page_idx = static_cast<uint32_t>(
		    (fault - ww.arm_start) / Exp::kWWatchPageBytes);
		bool committed = false;
		const uint32_t prot =
		    WWatchProtClass(fault & ~0xfffull, committed);
		if (Exp::WWatchFaultAction(ww.page_state[page_idx],
		                           prot) == 0) {
			// Tracker-owned / not ours: log + count,
			// existing handler resolves it. Never
			// restore RW over a tracker watch.
			++ww.tracker_collision;
			const uint64_t seq =
			    g_ww_head.fetch_add(1,
			                        std::memory_order_relaxed);
			WWatchRecord& rec =
			    g_ww_records[seq % kWWatchRecordCap];
			rec = WWatchRecord {};
			rec.seq = seq;
			rec.page_idx = page_idx;
			rec.tracker = 1;
			WWatchFillRecord(rec, fault, ctx);
			return EXCEPTION_CONTINUE_SEARCH;
		}
	}
	const uint32_t verdict =
	    is_scratch ? 0u : ww.NoteFault(page_idx);
	const uint64_t seq =
	    g_ww_head.fetch_add(1, std::memory_order_relaxed);
	WWatchRecord& rec = g_ww_records[seq % kWWatchRecordCap];
	rec = WWatchRecord {};
	rec.seq = seq;
	rec.page_idx = is_scratch ? Exp::kWWatchPageCap : page_idx;
	WWatchFillRecord(rec, fault, ctx);
	DWORD old = 0;
	if (VirtualProtect(reinterpret_cast<void*>(
	                       static_cast<uintptr_t>(
	                           fault & ~0xfffull)),
	                   Exp::kWWatchPageBytes,
	                   PAGE_READWRITE, &old) == 0) {
		++ww.arm_fail;
		return EXCEPTION_CONTINUE_SEARCH;
	}
	g_ww_pending       = true;
	g_ww_pending_fault = fault;
	g_ww_pending_page  = page_idx;
	g_ww_pending_seq   = seq;
	ctx->EFlags |= 0x100u; // TF: single-step the write
	(void)verdict; // saturation/overflow acted on at drain
	return EXCEPTION_CONTINUE_EXECUTION;
}
bool WWatchInstallVeh() {
	if (g_ww_veh_installed.load(std::memory_order_relaxed)) {
		return true;
	}
	// First handler: ahead of the existing hostException
	// VEH (registered last, AddVectoredExceptionHandler(0)).
	if (AddVectoredExceptionHandler(1, WWatchVeh) == nullptr) {
		return false;
	}
	g_ww_veh_installed.store(true, std::memory_order_relaxed);
	return true;
}
void WWatchSelfTest() {
	namespace Exp = Common::Experiments;
	void* page = VirtualAlloc(nullptr, 4096,
	                          MEM_COMMIT | MEM_RESERVE,
	                          PAGE_READWRITE);
	if (page == nullptr) {
		std::printf("NHL27WWATCH selftest ok=0 reason=alloc\n");
		std::fflush(stdout);
		return;
	}
	g_ww_scratch.store(reinterpret_cast<uint64_t>(page),
	                   std::memory_order_relaxed);
	DWORD old = 0;
	VirtualProtect(page, 4096, PAGE_READONLY, &old);
	// Must fault into our VEH, be logged, single-stepped.
	*reinterpret_cast<volatile uint32_t*>(
	    static_cast<uint8_t*>(page) + 32) = 0x34734734u;
	const uint32_t got = *reinterpret_cast<volatile uint32_t*>(
	    static_cast<uint8_t*>(page) + 32);
	g_ww_scratch.store(0, std::memory_order_relaxed);
	VirtualFree(page, 0, MEM_RELEASE);
	std::printf("NHL27WWATCH selftest ok=%u value=0x%x "
	            "control_selftest=%u\n",
	            got == 0x34734734u ? 1u : 0u, got,
	            Exp::g_wwatch.control_selftest);
	std::fflush(stdout);
}
void WWatchPrintSummary(const char* why) {
	namespace Exp = Common::Experiments;
	const auto& ww = Exp::g_wwatch;
	std::printf(
	    "NHL27WWATCH summary why=%s armed=%u episodes=%u "
	    "rearms=%u clusters=%llu desc_seen=%llu "
	    "arm=0x%llx-0x%llx pages_owned=%u pages_tracker=%u "
	    "pages_skip=%u faults=%llu logged=%llu overflow=%llu "
	    "tracker_collision=%llu saturated_pages=%llu "
	    "arm_fail=%llu rate_abort=%llu expand_overflow=%llu "
	    "control_selftest=%u control_atlas=%u "
	    "placeholder_writer=%u other_writer=%u gate=%u\n",
	    why, ww.armed ? 1u : 0u, ww.episodes, ww.rearms,
	    static_cast<unsigned long long>(ww.clusters),
	    static_cast<unsigned long long>(ww.desc_seen),
	    static_cast<unsigned long long>(ww.arm_start),
	    static_cast<unsigned long long>(ww.arm_end),
	    ww.pages_owned, ww.pages_tracker, ww.pages_skip,
	    static_cast<unsigned long long>(ww.faults),
	    static_cast<unsigned long long>(ww.logged),
	    static_cast<unsigned long long>(ww.overflow),
	    static_cast<unsigned long long>(ww.tracker_collision),
	    static_cast<unsigned long long>(ww.saturated_pages),
	    static_cast<unsigned long long>(ww.arm_fail),
	    static_cast<unsigned long long>(ww.rate_abort),
	    static_cast<unsigned long long>(ww.expand_overflow),
	    ww.control_selftest, ww.control_atlas,
	    ww.placeholder_writer, ww.other_writer,
	    ww.GateMet() ? 1u : 0u);
	std::fflush(stdout);
}
// Caller holds g_wwatch_mutex.
void WWatchDisarmLocked(int64_t now_ms, const char* why) {
	namespace Exp = Common::Experiments;
	auto& ww = Exp::g_wwatch;
	for (uint32_t i = 0; i < Exp::kWWatchPageCap; i++) {
		if (ww.page_state[i] == Exp::kWWatchPageOwnedRo) {
			DWORD old = 0;
			VirtualProtect(reinterpret_cast<void*>(
			                   static_cast<uintptr_t>(
			                       ww.page_addr[i])),
			               Exp::kWWatchPageBytes,
			               PAGE_READWRITE, &old);
		}
		ww.page_state[i] = Exp::kWWatchPageUnowned;
		ww.page_faults[i] = 0;
	}
	ww.NoteDisarm(now_ms);
	WWatchPrintSummary(why);
}
// Caller holds g_wwatch_mutex. Protects want_* pages.
bool WWatchArmLocked(int64_t now_ms, bool new_episode) {
	namespace Exp = Common::Experiments;
	auto& ww = Exp::g_wwatch;
	if (ww.armed) {
		WWatchDisarmLocked(now_ms, "rearm");
	}
	ww.pages_owned = ww.pages_tracker = ww.pages_skip = 0;
	uint32_t owned = 0;
	for (uint32_t i = 0; i < Exp::kWWatchPageCap; i++) {
		const uint64_t addr =
		    ww.want_start + i * Exp::kWWatchPageBytes;
		ww.page_addr[i]   = addr;
		ww.page_faults[i] = 0;
		bool committed = false;
		const uint32_t prot = WWatchProtClass(addr, committed);
		uint32_t state = Exp::WWatchArmPageState(committed, prot);
		if (state == Exp::kWWatchPageOwnedRo) {
			DWORD old = 0;
			if (VirtualProtect(reinterpret_cast<void*>(
			                       static_cast<uintptr_t>(addr)),
			                   Exp::kWWatchPageBytes,
			                   PAGE_READONLY, &old) == 0) {
				state = Exp::kWWatchPageSkipProt;
			} else {
				++owned;
			}
		}
		ww.page_state[i] = state;
		if (state == Exp::kWWatchPageOwnedRo) {
			++ww.pages_owned;
		} else if (state == Exp::kWWatchPageTracker) {
			++ww.pages_tracker;
			++ww.tracker_collision;
		} else {
			++ww.pages_skip;
		}
	}
	const bool ok = owned != 0;
	ww.ConfirmArm(ok, now_ms, new_episode);
	g_ww_faults_at_arm = ww.faults;
	std::printf(
	    "NHL27WWATCH arm ok=%u episode=%u range=0x%llx-0x%llx "
	    "pages=%u owned=%u tracker=%u skip=%u "
	    "cluster=0x%llx-0x%llx clusters=%llu window_ms=%lld\n",
	    ok ? 1u : 0u, ww.episodes,
	    static_cast<unsigned long long>(ww.want_start),
	    static_cast<unsigned long long>(ww.want_end),
	    Exp::kWWatchPageCap, ww.pages_owned, ww.pages_tracker,
	    ww.pages_skip,
	    static_cast<unsigned long long>(ww.cluster_min),
	    static_cast<unsigned long long>(ww.cluster_max),
	    static_cast<unsigned long long>(ww.clusters),
	    static_cast<long long>(Exp::WWatchState::kWindowMs));
	std::fflush(stdout);
	return ok;
}
void WWatchDrain() {
	namespace Exp = Common::Experiments;
	const uint64_t head =
	    g_ww_head.load(std::memory_order_relaxed);
	static const uint64_t host_base =
	    reinterpret_cast<uint64_t>(GetModuleHandleA(nullptr));
	while (g_ww_drained < head) {
		const WWatchRecord& rec =
		    g_ww_records[g_ww_drained % kWWatchRecordCap];
		if (rec.seq != g_ww_drained) {
			// Ring lapped: counted as overflow in state
			// at fault time only if fault cap hit; a lap
			// here means drain fell behind -- say so.
			std::printf("NHL27WWATCH drain-lap at=%llu "
			            "head=%llu\n",
			            static_cast<unsigned long long>(
			                g_ww_drained),
			            static_cast<unsigned long long>(head));
			std::fflush(stdout);
			g_ww_drained = head;
			break;
		}
		char snap_hex[65] = {};
		char rip_hex[33]  = {};
		for (uint32_t i = 0; i < 32; i++) {
			std::snprintf(snap_hex + i * 2, 3, "%02x",
			              rec.snap[i]);
		}
		for (uint32_t i = 0; i < 16; i++) {
			std::snprintf(rip_hex + i * 2, 3, "%02x",
			              rec.rip_bytes[i]);
		}
		const bool host = rec.rip >= host_base &&
		                  rec.rip < host_base + 0x10000000ull;
		std::printf(
		    "NHL27WWATCH write seq=%llu t_ms=%lld tid=%u "
		    "fault=0x%llx rip=0x%llx host=%u host_off=0x%llx "
		    "kind=%u base=0x%llx offset=%u page=%u "
		    "tracker=%u known_slot=%u snap_ok=%u "
		    "snap32=%s ripbytes_ok=%u ripbytes=%s "
		    "regs=%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx,"
		    "%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx "
		    "stack=%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx,"
		    "%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx\n",
		    static_cast<unsigned long long>(rec.seq),
		    static_cast<long long>(rec.t_ms), rec.tid,
		    static_cast<unsigned long long>(rec.fault),
		    static_cast<unsigned long long>(rec.rip),
		    host ? 1u : 0u,
		    static_cast<unsigned long long>(
		        host ? rec.rip - host_base : 0),
		    rec.kind,
		    static_cast<unsigned long long>(rec.base),
		    rec.offset, rec.page_idx, rec.tracker,
		    rec.known_slot, rec.snap_ok, snap_hex,
		    rec.rip_bytes_ok, rip_hex,
		    static_cast<unsigned long long>(rec.regs[0]),
		    static_cast<unsigned long long>(rec.regs[1]),
		    static_cast<unsigned long long>(rec.regs[2]),
		    static_cast<unsigned long long>(rec.regs[3]),
		    static_cast<unsigned long long>(rec.regs[4]),
		    static_cast<unsigned long long>(rec.regs[5]),
		    static_cast<unsigned long long>(rec.regs[6]),
		    static_cast<unsigned long long>(rec.regs[7]),
		    static_cast<unsigned long long>(rec.regs[8]),
		    static_cast<unsigned long long>(rec.regs[9]),
		    static_cast<unsigned long long>(rec.regs[10]),
		    static_cast<unsigned long long>(rec.regs[11]),
		    static_cast<unsigned long long>(rec.regs[12]),
		    static_cast<unsigned long long>(rec.regs[13]),
		    static_cast<unsigned long long>(rec.regs[14]),
		    static_cast<unsigned long long>(rec.regs[15]),
		    static_cast<unsigned long long>(rec.stack[0]),
		    static_cast<unsigned long long>(rec.stack[1]),
		    static_cast<unsigned long long>(rec.stack[2]),
		    static_cast<unsigned long long>(rec.stack[3]),
		    static_cast<unsigned long long>(rec.stack[4]),
		    static_cast<unsigned long long>(rec.stack[5]),
		    static_cast<unsigned long long>(rec.stack[6]),
		    static_cast<unsigned long long>(rec.stack[7]),
		    static_cast<unsigned long long>(rec.stack[8]),
		    static_cast<unsigned long long>(rec.stack[9]),
		    static_cast<unsigned long long>(rec.stack[10]),
		    static_cast<unsigned long long>(rec.stack[11]),
		    static_cast<unsigned long long>(rec.stack[12]),
		    static_cast<unsigned long long>(rec.stack[13]),
		    static_cast<unsigned long long>(rec.stack[14]),
		    static_cast<unsigned long long>(rec.stack[15]));
		++g_ww_drained;
	}
	std::fflush(stdout);
}
} // namespace
#endif // _WIN32

// Draw-hook entry: learn desc table (UI-ps panel/strip
// only, caller filters), arm/re-arm/disarm, drain records,
// periodic summary. Cheap when wwatch=0 (one cfg check by
// caller). Expiry/rate checks run on every call so a watch
// never outlives its window while draws continue.
static void WWatchNoteDraw(uint64_t desc_addr, bool learn) {
	namespace Exp = Common::Experiments;
#if defined(_WIN32)
	const int64_t now_ms = WWatchNowMs();
	bool          first_arm = false;
	{
		std::lock_guard lock {Exp::g_wwatch_mutex};
		auto& ww = Exp::g_wwatch;
		if (ww.Expired(now_ms)) {
			WWatchDisarmLocked(now_ms, "window-expired");
		}
		// Rate abort: >2000 faults in first 10 s of an
		// episode without the control pair = wrong pages
		// or dword-by-dword writer; disarm, counted.
		if (ww.armed && now_ms - ww.arm_start_ms < 10000 &&
		    ww.faults - g_ww_faults_at_arm > 2000 &&
		    !(ww.control_atlas && ww.placeholder_writer)) {
			++ww.rate_abort;
			++ww.overflow;
			WWatchDisarmLocked(now_ms, "rate-abort");
		}
		if (ww.armed &&
		    ww.faults > Exp::WWatchState::kFaultCap) {
			WWatchDisarmLocked(now_ms, "fault-cap");
		}
		if (learn && desc_addr != 0) {
			const uint32_t decision =
			    ww.NoteDesc(desc_addr, now_ms);
			if (decision != 0) {
				if (!WWatchInstallVeh()) {
					++ww.arm_fail;
					std::printf("NHL27WWATCH arm ok=0 "
					            "reason=veh-install\n");
					std::fflush(stdout);
					ww.NoteDisarm(now_ms);
				} else {
					first_arm = ww.episodes == 0 &&
					            decision == 1;
					WWatchArmLocked(now_ms,
					                decision == 1);
				}
			}
		}
		if (ww.armed &&
		    now_ms - g_ww_last_summary_ms >= 5000) {
			g_ww_last_summary_ms = now_ms;
			WWatchPrintSummary("periodic");
		}
	}
	if (first_arm) {
		// Outside the mutex: the self-test write faults
		// into the VEH on this thread.
		WWatchSelfTest();
		std::lock_guard lock {Exp::g_wwatch_mutex};
		WWatchPrintSummary("after-selftest");
	}
	WWatchDrain();
#else
	(void)desc_addr;
	(void)learn;
	static std::atomic<bool> said {false};
	bool expected = false;
	if (said.compare_exchange_strong(expected, true)) {
		std::printf("NHL27WWATCH unsupported platform=non-windows "
		            "control_selftest=0 gate=0\n");
		std::fflush(stdout);
	}
#endif
}

// #348 builder-source capture TU: DR0-DR3 execute
// breakpoints on the 4 guest store RIPs (experiments.h
// BcapState), own VEH registered first, enumerator thread
// arms every process thread incl. new ones (Toolhelp32
// re-enumeration every 100 ms; no guest-thread registry
// is reachable from this TU, so all process threads are
// armed except the enumerator itself, which never runs
// guest code and is counted self_excluded). No code
// patch, no page-protection change. 5 s count-only pass
// first; rate cap disarms all threads + voids. Capture
// records go to the last-write-per-destination table
// (no printf in the VEH); deepcap logo draws join exact
// slot addresses and print NHL27BCAP join lines.
// Windows only; elsewhere prints unsupported once.
#if defined(_WIN32)
namespace {
std::atomic<uint32_t> g_bc_phase {0}; // mirrors BcapState
std::atomic<uint64_t> g_bc_hits[Common::Experiments::kBcapTargetCount];
std::atomic<uint64_t> g_bc_count_hits {0};
std::atomic<uint64_t> g_bc_capture_hits {0};
std::atomic<uint64_t> g_bc_seq {0};
std::atomic<bool>     g_bc_selftest_hit {false};
std::atomic<uint64_t> g_bc_stub_addr {0};
std::atomic<bool>     g_bc_started {false};
int64_t               g_bc_last_summary_ms = 0;
std::atomic<uint64_t> g_bc_deferred {0};
std::mutex            g_bc_print_mutex;
thread_local bool     g_bc_pending = false;
thread_local Common::Experiments::BcapRecord g_bc_rec {};

int64_t BcapNowMs() {
	return static_cast<int64_t>(GetTickCount64());
}
bool BcapReadable(uint64_t addr, uint64_t size) {
	MEMORY_BASIC_INFORMATION mbi {};
	if (VirtualQuery(reinterpret_cast<const void*>(
	                     static_cast<uintptr_t>(addr)),
	                 &mbi, sizeof(mbi)) == 0) {
		return false;
	}
	if (mbi.State != MEM_COMMIT) {
		return false;
	}
	const DWORD prot = mbi.Protect & 0xffu;
	if (prot != PAGE_READWRITE &&
	    prot != PAGE_EXECUTE_READWRITE &&
	    prot != PAGE_READONLY &&
	    prot != PAGE_EXECUTE_READ) {
		return false;
	}
	return (addr & ~0xfffull) ==
	       ((addr + size - 1) & ~0xfffull);
}
bool BcapRead(uint64_t addr, void* dst, uint64_t size) {
	if (!BcapReadable(addr, size)) {
		return false;
	}
	std::memcpy(dst,
	            reinterpret_cast<const void*>(
	                static_cast<uintptr_t>(addr)),
	            static_cast<size_t>(size));
	return true;
}
void BcapPrintSummary(const char* why) {
	namespace Exp = Common::Experiments;
	std::lock_guard print_lock {g_bc_print_mutex};
	std::lock_guard lock {Exp::g_bcap_mutex};
	const auto& bc = Exp::g_bcap;
	std::printf(
	    "NHL27BCAP summary why=%s phase=%u selftest=%u "
	    "target_invalid=%u rate_cap=%u "
	    "hits=%llu,%llu,%llu,%llu count_hits=%llu "
	    "capture_hits=%llu records=%llu evictions=%llu "
	    "joins=%llu join_miss=%llu join_partial=%llu "
	    "control_atlas=%u playing_joined=%u "
	    "threads_armed=%llu threads_unarmed=%llu "
	    "deferred=%llu gate=%u\n",
	    why, bc.phase, bc.selftest, bc.target_invalid,
	    bc.rate_cap,
	    static_cast<unsigned long long>(bc.hits[0]),
	    static_cast<unsigned long long>(bc.hits[1]),
	    static_cast<unsigned long long>(bc.hits[2]),
	    static_cast<unsigned long long>(bc.hits[3]),
	    static_cast<unsigned long long>(bc.count_hits),
	    static_cast<unsigned long long>(bc.capture_hits),
	    static_cast<unsigned long long>(bc.records),
	    static_cast<unsigned long long>(bc.evictions),
	    static_cast<unsigned long long>(bc.joins),
	    static_cast<unsigned long long>(bc.join_miss),
	    static_cast<unsigned long long>(bc.join_partial),
	    bc.control_atlas, bc.playing_joined,
	    static_cast<unsigned long long>(bc.threads_armed),
	    static_cast<unsigned long long>(bc.threads_unarmed),
	    static_cast<unsigned long long>(
	        g_bc_deferred.load(std::memory_order_relaxed)),
	    bc.GateMet() ? 1u : 0u);
	std::fflush(stdout);
}
LONG WINAPI BcapVeh(PEXCEPTION_POINTERS ep) {
	namespace Exp = Common::Experiments;
	const auto* er = ep->ExceptionRecord;
	auto*       ctx = ep->ContextRecord;
	if (er->ExceptionCode != EXCEPTION_SINGLE_STEP) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	const uint32_t phase =
	    g_bc_phase.load(std::memory_order_relaxed);
	// Selftest stub breakpoint (DR0 on the stub thread).
	if (phase == 1 && (ctx->Dr6 & 1ull) != 0 &&
	    ctx->Rip == g_bc_stub_addr.load(
	                    std::memory_order_relaxed)) {
		g_bc_selftest_hit.store(true,
		                        std::memory_order_relaxed);
		ctx->Dr6 = 0;
		ctx->EFlags |= 0x10000u; // RF: resume past BP
		return EXCEPTION_CONTINUE_EXECUTION;
	}
	const int32_t target =
	    Exp::BcapTargetIndex(ctx->Dr6, ctx->Rip);
	if (target >= 0) {
		g_bc_hits[target].fetch_add(
		    1, std::memory_order_relaxed);
		ctx->Dr6 = 0;
		ctx->EFlags |= 0x10000u; // RF
		if (phase == 2) { // count-only: no TF, no record
			g_bc_count_hits.fetch_add(
			    1, std::memory_order_relaxed);
			return EXCEPTION_CONTINUE_EXECUTION;
		}
		if (phase != 3) { // aborted/idle: resume only
			return EXCEPTION_CONTINUE_EXECUTION;
		}
		g_bc_capture_hits.fetch_add(
		    1, std::memory_order_relaxed);
		Exp::BcapRecord& rec = g_bc_rec;
		rec        = Exp::BcapRecord {};
		rec.seq    = g_bc_seq.fetch_add(
		    1, std::memory_order_relaxed);
		rec.t_ms   = BcapNowMs();
		rec.tid    = GetCurrentThreadId();
		rec.target = static_cast<uint32_t>(target);
		rec.rip    = ctx->Rip;
		rec.len    = Exp::kBcapTargetLen[target];
		// Dest/source regs exact at the store RIP:
		// t0 vmovups [r13],zmm0; t1 mov [rdi],rdx with
		// rsi = source cursor; t2/t3 vmovdqu [rdi],ymm0.
		rec.dest = target == 0 ? ctx->R13 : ctx->Rdi;
		if (target == 1) {
			rec.src_addr = ctx->Rsi;
			rec.src_kind = 1;
			rec.src_ok   = BcapRead(ctx->Rsi, rec.src32,
			                        32)
			                   ? 1u
			                   : 0u;
		}
		rec.regs[0] = ctx->Rax;  rec.regs[1] = ctx->Rbx;
		rec.regs[2] = ctx->Rcx;  rec.regs[3] = ctx->Rdx;
		rec.regs[4] = ctx->Rsi;  rec.regs[5] = ctx->Rdi;
		rec.regs[6] = ctx->Rbp;  rec.regs[7] = ctx->Rsp;
		rec.regs[8] = ctx->R8;   rec.regs[9] = ctx->R9;
		rec.regs[10] = ctx->R10; rec.regs[11] = ctx->R11;
		rec.regs[12] = ctx->R12; rec.regs[13] = ctx->R13;
		rec.regs[14] = ctx->R14; rec.regs[15] = ctx->R15;
		(void)BcapRead(ctx->Rsp, rec.stack,
		               sizeof(rec.stack));
		g_bc_pending = true;
		ctx->EFlags |= 0x100u; // TF: snapshot after store
		return EXCEPTION_CONTINUE_EXECUTION;
	}
	// TF single-step after a breakpointed store.
	if (g_bc_pending && (ctx->Dr6 & 0x4000ull) != 0) {
		g_bc_pending = false;
		ctx->Dr6 = 0;
		ctx->EFlags &= ~0x100u; // clear TF
		Exp::BcapRecord& rec = g_bc_rec;
		rec.snap_ok = BcapRead(rec.dest, rec.snap, 64)
		                  ? 1u
		                  : 0u;
		if (rec.src_kind == 0) {
			// Register source: post-store bytes are
			// the source value.
			std::memcpy(rec.src32, rec.snap, 32);
			rec.src_ok = rec.snap_ok;
		}
		// try_lock: never deadlock if this thread was
		// interrupted while holding the mutex (summary/
		// join); a deferred record is counted, not silent.
		if (Exp::g_bcap_mutex.try_lock()) {
			Exp::g_bcap.Insert(rec);
			Exp::g_bcap_mutex.unlock();
		} else {
			g_bc_deferred.fetch_add(
			    1, std::memory_order_relaxed);
		}
		return EXCEPTION_CONTINUE_EXECUTION;
	}
	return EXCEPTION_CONTINUE_SEARCH;
}
// Selftest stub: breakpointed on a helper thread before
// any guest thread is armed. Never called in capture.
volatile uint32_t g_bc_stub_calls = 0;
void BcapSelfTestStub() {
	g_bc_stub_calls = g_bc_stub_calls + 1;
}
HANDLE g_bc_stub_done = nullptr;
DWORD WINAPI BcapStubThread(LPVOID) {
	BcapSelfTestStub();
	if (g_bc_stub_done != nullptr) {
		WaitForSingleObject(g_bc_stub_done, 5000);
	}
	return 0;
}
// Arm (or clear, when mask=0) DR breakpoints on one
// thread. Returns 1 armed/already, 0 failed, -1 conflict
// (foreign DR enables present; never clobbered).
int BcapArmThread(DWORD tid, uint32_t mask,
                  uint64_t dr0_override) {
	namespace Exp = Common::Experiments;
	HANDLE th = OpenThread(
	    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
	        THREAD_SET_CONTEXT | THREAD_QUERY_INFORMATION,
	    FALSE, tid);
	if (th == nullptr) {
		return 0;
	}
	int result = 0;
	if (SuspendThread(th) != static_cast<DWORD>(-1)) {
		CONTEXT ctx {};
		ctx.ContextFlags = CONTEXT_DEBUG_REGISTERS;
		if (GetThreadContext(th, &ctx) != 0) {
			const uint64_t want_dr7 = Exp::BcapDr7(mask);
			const bool ours =
			    ctx.Dr7 == want_dr7 &&
			    (mask == 0 ||
			     (ctx.Dr0 ==
			          (dr0_override != 0
			               ? dr0_override
			               : Exp::kBcapTargetRip[0]) &&
			      ctx.Dr1 == Exp::kBcapTargetRip[1] &&
			      ctx.Dr2 == Exp::kBcapTargetRip[2] &&
			      ctx.Dr3 == Exp::kBcapTargetRip[3]));
			if (ours) {
				result = 1;
			} else if (mask != 0 && ctx.Dr7 != 0 &&
			           ctx.Dr7 != want_dr7) {
				result = -1; // foreign DR user
			} else {
				ctx.Dr0 = dr0_override != 0
				              ? dr0_override
				              : Exp::kBcapTargetRip[0];
				ctx.Dr1 = Exp::kBcapTargetRip[1];
				ctx.Dr2 = Exp::kBcapTargetRip[2];
				ctx.Dr3 = Exp::kBcapTargetRip[3];
				ctx.Dr6 = 0;
				ctx.Dr7 = want_dr7;
				result =
				    SetThreadContext(th, &ctx) != 0
				        ? 1
				        : 0;
			}
		}
		ResumeThread(th);
	}
	CloseHandle(th);
	return result;
}
void BcapSetPhase(uint32_t phase) {
	namespace Exp = Common::Experiments;
	g_bc_phase.store(phase, std::memory_order_relaxed);
	std::lock_guard lock {Exp::g_bcap_mutex};
	Exp::g_bcap.phase    = phase;
	Exp::g_bcap.phase_ms = BcapNowMs();
}
// Enumerate process threads; arm new ones (mask=0xf) or
// clear all (mask=0). Updates armed/unarmed counters.
// Returns threads seen (excluding the enumerator).
uint64_t BcapSweepThreads(uint32_t mask, bool verify) {
	namespace Exp = Common::Experiments;
	static std::unordered_map<DWORD, uint32_t> fails;
	static std::unordered_map<DWORD, bool>     armed;
	const DWORD self_tid = GetCurrentThreadId();
	const DWORD pid      = GetCurrentProcessId();
	HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD,
	                                       0);
	if (snap == INVALID_HANDLE_VALUE) {
		return 0;
	}
	uint64_t seen = 0, ok = 0, unarmed = 0;
	THREADENTRY32 te {};
	te.dwSize = sizeof(te);
	if (Thread32First(snap, &te) != 0) {
		do {
			if (te.th32OwnerProcessID != pid ||
			    te.th32ThreadID == self_tid) {
				continue;
			}
			++seen;
			const DWORD tid = te.th32ThreadID;
			if (mask != 0 && armed[tid] && !verify) {
				++ok;
				continue;
			}
			const int r = BcapArmThread(tid, mask, 0);
			if (r == 1) {
				armed[tid] = mask != 0;
				fails[tid] = 0;
				++ok;
			} else {
				armed[tid] = false;
				// Persistent failure (>=3 s of
				// sweeps) or DR conflict counts
				// unarmed; transient exiting
				// threads do not void alone.
				if (r < 0 || ++fails[tid] >= 30) {
					++unarmed;
				}
			}
		} while (Thread32Next(snap, &te) != 0);
	}
	CloseHandle(snap);
	std::lock_guard lock {Exp::g_bcap_mutex};
	Exp::g_bcap.threads_armed   = ok;
	Exp::g_bcap.threads_unarmed = mask != 0 ? unarmed : 0;
	return seen;
}
void BcapEnumerator() {
	namespace Exp = Common::Experiments;
	// First handler: ahead of the existing hostException
	// VEH (registered last, AddVectoredExceptionHandler(0)).
	if (AddVectoredExceptionHandler(1, BcapVeh) == nullptr) {
		std::printf("NHL27BCAP arm ok=0 reason=veh-install\n");
		std::fflush(stdout);
		BcapSetPhase(4);
		return;
	}
	// Verify target bytes live (guest modules mapped by
	// first draw; retry up to 10 s, then invalid = VOID,
	// never breakpoint unverified code).
	bool targets_ok = false;
	for (int attempt = 0; attempt < 100 && !targets_ok;
	     attempt++) {
		targets_ok = true;
		for (uint32_t i = 0; i < Exp::kBcapTargetCount;
		     i++) {
			uint8_t bytes[5] = {};
			if (!BcapRead(Exp::kBcapTargetRip[i], bytes,
			              5) ||
			    !Exp::BcapBytesMatch(i, bytes)) {
				targets_ok = false;
			}
		}
		if (!targets_ok) {
			Sleep(100);
		}
	}
	if (!targets_ok) {
		{
			std::lock_guard lock {Exp::g_bcap_mutex};
			Exp::g_bcap.target_invalid = 1;
		}
		std::printf("NHL27BCAP arm ok=0 "
		            "reason=target-bytes target_invalid=1\n");
		std::fflush(stdout);
		BcapSetPhase(4);
		BcapPrintSummary("target-invalid");
		return;
	}
	// Breakpoint selftest on a helper thread (DR0 on the
	// stub) before arming any guest thread.
	BcapSetPhase(1);
	g_bc_stub_addr.store(
	    reinterpret_cast<uint64_t>(&BcapSelfTestStub),
	    std::memory_order_relaxed);
	g_bc_stub_done = CreateEventA(nullptr, TRUE, FALSE,
	                              nullptr);
	DWORD stub_tid = 0;
	HANDLE stub_th = CreateThread(
	    nullptr, 0, BcapStubThread, nullptr,
	    CREATE_SUSPENDED, &stub_tid);
	bool selftest_ok = false;
	if (stub_th != nullptr) {
		if (BcapArmThread(stub_tid, 1,
		                  g_bc_stub_addr.load(
		                      std::memory_order_relaxed)) ==
		    1) {
			ResumeThread(stub_th);
			for (int i = 0; i < 200; i++) {
				if (g_bc_selftest_hit.load(
				        std::memory_order_relaxed)) {
					selftest_ok = true;
					break;
				}
				Sleep(10);
			}
		} else {
			ResumeThread(stub_th);
		}
		if (g_bc_stub_done != nullptr) {
			SetEvent(g_bc_stub_done);
		}
		WaitForSingleObject(stub_th, 5000);
		CloseHandle(stub_th);
	}
	if (g_bc_stub_done != nullptr) {
		CloseHandle(g_bc_stub_done);
		g_bc_stub_done = nullptr;
	}
	{
		std::lock_guard lock {Exp::g_bcap_mutex};
		Exp::g_bcap.selftest = selftest_ok ? 1u : 0u;
	}
	std::printf("NHL27BCAP selftest ok=%u stub_calls=%u\n",
	            selftest_ok ? 1u : 0u, g_bc_stub_calls);
	std::fflush(stdout);
	if (!selftest_ok) {
		BcapSetPhase(4);
		BcapPrintSummary("selftest-fail");
		return;
	}
	// Arm every thread; count-only for kCountMs, then
	// capture. Sweep every 100 ms for new threads;
	// verify DR state every 5 s (re-arm if cleared).
	BcapSetPhase(2);
	{
		std::lock_guard lock {Exp::g_bcap_mutex};
		Exp::g_bcap.arm_ms = BcapNowMs();
	}
	const uint64_t seen = BcapSweepThreads(0xfu, true);
	std::printf(
	    "NHL27BCAP arm ok=1 targets=0x%llx,0x%llx,0x%llx,"
	    "0x%llx selftest=1 threads_seen=%llu phase=count "
	    "count_ms=%lld count_cap=%llu rate_cap=%llu\n",
	    static_cast<unsigned long long>(
	        Exp::kBcapTargetRip[0]),
	    static_cast<unsigned long long>(
	        Exp::kBcapTargetRip[1]),
	    static_cast<unsigned long long>(
	        Exp::kBcapTargetRip[2]),
	    static_cast<unsigned long long>(
	        Exp::kBcapTargetRip[3]),
	    static_cast<unsigned long long>(seen),
	    static_cast<long long>(Exp::BcapState::kCountMs),
	    static_cast<unsigned long long>(
	        Exp::BcapState::kCountCap),
	    static_cast<unsigned long long>(
	        Exp::BcapState::kRateCap));
	std::fflush(stdout);
	uint64_t last_capture = 0;
	int64_t  last_rate_ms = BcapNowMs();
	for (uint64_t sweep = 0;; sweep++) {
		Sleep(100);
		const int64_t now = BcapNowMs();
		// Mirror VEH counters into state.
		{
			std::lock_guard lock {Exp::g_bcap_mutex};
			auto& bc = Exp::g_bcap;
			for (uint32_t i = 0;
			     i < Exp::kBcapTargetCount; i++) {
				bc.hits[i] = g_bc_hits[i].load(
				    std::memory_order_relaxed);
			}
			bc.count_hits = g_bc_count_hits.load(
			    std::memory_order_relaxed);
			bc.capture_hits = g_bc_capture_hits.load(
			    std::memory_order_relaxed);
		}
		const uint32_t phase =
		    g_bc_phase.load(std::memory_order_relaxed);
		bool abort = false;
		if (phase == 2) {
			uint32_t verdict = 0;
			{
				std::lock_guard lock {
				    Exp::g_bcap_mutex};
				verdict =
				    Exp::g_bcap.CountVerdict(now);
			}
			if (verdict == 2) {
				abort = true;
			} else if (verdict == 1) {
				BcapSetPhase(3);
				last_capture =
				    g_bc_capture_hits.load(
				        std::memory_order_relaxed);
				last_rate_ms = now;
				BcapPrintSummary("capture-start");
			}
		} else if (phase == 3 && now - last_rate_ms >= 1000) {
			const uint64_t cur =
			    g_bc_capture_hits.load(
			        std::memory_order_relaxed);
			bool trip = false;
			{
				std::lock_guard lock {
				    Exp::g_bcap_mutex};
				trip = Exp::g_bcap.NoteCaptureHits(
				    cur - last_capture, now);
			}
			last_capture = cur;
			last_rate_ms = now;
			abort        = trip;
		}
		if (abort) {
			{
				std::lock_guard lock {
				    Exp::g_bcap_mutex};
				Exp::g_bcap.rate_cap = 1;
			}
			BcapSetPhase(4);
			BcapSweepThreads(0, true); // disarm all
			BcapPrintSummary("rate-cap");
			return;
		}
		BcapSweepThreads(0xfu, sweep % 50 == 49);
	}
}
} // namespace
#endif // _WIN32

// Draw-hook entry: start the enumerator once, periodic
// summary. Cheap when bcap=0 (one cfg check by caller).
static void BcapNoteDraw() {
#if defined(_WIN32)
	bool expected = false;
	if (g_bc_started.compare_exchange_strong(expected, true)) {
		std::thread(BcapEnumerator).detach();
	}
	const int64_t now = BcapNowMs();
	if (now - g_bc_last_summary_ms >= 5000) {
		g_bc_last_summary_ms = now;
		BcapPrintSummary("periodic");
	}
#else
	static std::atomic<bool> said {false};
	bool expected = false;
	if (said.compare_exchange_strong(expected, true)) {
		std::printf("NHL27BCAP unsupported "
		            "platform=non-windows selftest=0 "
		            "gate=0\n");
		std::fflush(stdout);
	}
#endif
}

// Deepcap join: exact slot addresses dc_desc_p_addr +
// sel*32 (sel 0/1/2) looked up in the last-write table;
// joined records only, named T# slots only (atlas /
// board placeholder / other placeholder). Bounded by
// deepcap draws (<=512/capture, <=3 slots each).
static void BcapJoinSlots(uint64_t desc_p_addr,
                          uint32_t rt_w, uint32_t rt_h,
                          uint32_t index_count) {
	namespace Exp = Common::Experiments;
#if defined(_WIN32)
	if (desc_p_addr == 0 ||
	    g_bc_phase.load(std::memory_order_relaxed) != 3) {
		return;
	}
	for (uint32_t sel = 0; sel < 3; sel++) {
		const uint64_t slot = desc_p_addr + sel * 32ull;
		uint8_t slot_bytes[32] = {};
		if (!BcapRead(slot, slot_bytes, 32)) {
			continue;
		}
		uint32_t dw[8] = {};
		std::memcpy(dw, slot_bytes, sizeof(dw));
		uint32_t offset = 0;
		uint64_t base   = 0;
		const uint32_t kind = Exp::WWatchClassify(
		    dw, Exp::g_tscan.atlas,
		    Exp::g_tscan.board_placeholder,
		    Exp::g_tscan.placeholders,
		    Exp::g_tscan.placeholder_count, offset, base);
		if (kind == 0 || kind == 4 || offset != 0) {
			continue; // named slot T# at slot start only
		}
		bool partial = false;
		Exp::BcapRecord rec {};
		bool joined = false;
		{
			std::lock_guard lock {Exp::g_bcap_mutex};
			auto& bc = Exp::g_bcap;
			const int32_t idx = bc.Lookup(slot, partial);
			if (idx >= 0) {
				rec    = bc.table[idx];
				joined = true;
				++bc.joins;
			} else if (partial) {
				++bc.join_partial;
			} else {
				++bc.join_miss;
			}
		}
		if (!joined) {
			std::printf(
			    "NHL27BCAP join rt=%ux%u index=%u sel=%u "
			    "slot=0x%llx kind=%u base=0x%llx "
			    "joined=0 partial=%u\n",
			    rt_w, rt_h, index_count, sel,
			    static_cast<unsigned long long>(slot),
			    kind,
			    static_cast<unsigned long long>(base),
			    partial ? 1u : 0u);
			std::fflush(stdout);
			continue;
		}
		// Joined value = snapshot bytes at slot offset.
		const uint64_t at = slot - rec.dest;
		uint32_t jdw[8] = {};
		if (at + 32 <= 64) {
			std::memcpy(jdw, rec.snap + at, 32);
		}
		uint32_t joffset = 0;
		uint64_t jbase   = 0;
		const uint32_t jkind = Exp::WWatchClassify(
		    jdw, Exp::g_tscan.atlas,
		    Exp::g_tscan.board_placeholder,
		    Exp::g_tscan.placeholders,
		    Exp::g_tscan.placeholder_count, joffset,
		    jbase);
		const bool agree = jbase == base && joffset == 0;
		{
			std::lock_guard lock {Exp::g_bcap_mutex};
			auto& bc = Exp::g_bcap;
			if (kind == 1 && agree) {
				bc.control_atlas = 1;
			}
			if (kind == 2) {
				bc.playing_joined = 1;
			}
		}
		char src_hex[65] = {};
		for (uint32_t i = 0; i < 32; i++) {
			std::snprintf(src_hex + i * 2, 3, "%02x",
			              rec.src32[i]);
		}
		std::printf(
		    "NHL27BCAP join rt=%ux%u index=%u sel=%u "
		    "slot=0x%llx kind=%u base=0x%llx joined=1 "
		    "partial=%u agree=%u joined_kind=%u "
		    "joined_base=0x%llx seq=%llu t_ms=%lld "
		    "tid=%u target=%u rip=0x%llx dest=0x%llx "
		    "len=%u src_addr=0x%llx src_kind=%u "
		    "src_ok=%u snap_ok=%u src32=%s "
		    "regs_rsi=0x%llx regs_rdi=0x%llx "
		    "regs_r13=0x%llx stack=0x%llx,0x%llx,0x%llx,"
		    "0x%llx\n",
		    rt_w, rt_h, index_count, sel,
		    static_cast<unsigned long long>(slot), kind,
		    static_cast<unsigned long long>(base),
		    partial ? 1u : 0u, agree ? 1u : 0u, jkind,
		    static_cast<unsigned long long>(jbase),
		    static_cast<unsigned long long>(rec.seq),
		    static_cast<long long>(rec.t_ms), rec.tid,
		    rec.target,
		    static_cast<unsigned long long>(rec.rip),
		    static_cast<unsigned long long>(rec.dest),
		    rec.len,
		    static_cast<unsigned long long>(rec.src_addr),
		    rec.src_kind, rec.src_ok, rec.snap_ok, src_hex,
		    static_cast<unsigned long long>(rec.regs[4]),
		    static_cast<unsigned long long>(rec.regs[5]),
		    static_cast<unsigned long long>(rec.regs[13]),
		    static_cast<unsigned long long>(rec.stack[0]),
		    static_cast<unsigned long long>(rec.stack[1]),
		    static_cast<unsigned long long>(rec.stack[2]),
		    static_cast<unsigned long long>(rec.stack[3]));
		std::fflush(stdout);
	}
#else
	(void)desc_p_addr;
	(void)rt_w;
	(void)rt_h;
	(void)index_count;
#endif
}

// #346 reverse T# scan hook, #347 rider fixes: candidate
// registration at the pixel-bind site + controls (all
// distinct 4x4 bases + board placeholder from panel/strip
// binds + atlas) + scan thread at capture end. Passive;
// scan side thread, 120 s abort, unreadable split
// reserved vs committed with 4 KiB retry, hit logging
// uncapped, known-slot flag from the writer-watch ring,
// per-base counts + candidate rank lines at scan end.
// Cand line only for NEW candidates (#346 printed one per
// overflow offer: 1.9M lines / 401 MB).
static void TScanNoteBinds(
    const Common::Experiments::MagentaConfig& cfg,
    uint32_t rt_w, uint32_t rt_h,
    const PreparedBindings* pixel) {
	namespace Exp = Common::Experiments;
	if (cfg.tscan == 0 || pixel == nullptr) {
		return;
	}
	const bool board_rt = (rt_w == 1440 && rt_h == 1232) ||
	                      (rt_w == 832 && rt_h == 112);
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	for (const auto& binding : pixel->images) {
		if (!binding.image_id) {
			continue;
		}
		const auto& info = binding.desc.info;
		const uint32_t fmt =
		    static_cast<uint32_t>(info.guest_format);
		const uint32_t w = info.extent.width;
		const uint32_t h = info.extent.height;
		std::lock_guard lock {Exp::g_tscan_mutex};
		auto& ts = Exp::g_tscan;
		if (fmt == 173 && w == 4 && h == 4) {
			const uint32_t r = ts.NotePlaceholder(
			    info.data.address, board_rt);
			if (r == 1) {
				std::printf(
				    "NHL27TSCAN control placeholder=0x%llx "
				    "board=%u board_placeholder=0x%llx "
				    "placeholders=%u "
				    "placeholder_overflow=%llu\n",
				    static_cast<unsigned long long>(
				        info.data.address),
				    board_rt ? 1u : 0u,
				    static_cast<unsigned long long>(
				        ts.board_placeholder),
				    ts.placeholder_count,
				    static_cast<unsigned long long>(
				        ts.placeholder_overflow));
				std::fflush(stdout);
			}
		}
		if (fmt == 56 && w == 2048 && h == 2048 &&
		    ts.atlas == 0) {
			ts.atlas = info.data.address;
			std::printf("NHL27TSCAN control atlas=0x%llx\n",
			            static_cast<unsigned long long>(
			                ts.atlas));
			std::fflush(stdout);
		}
		if (!Exp::TScanCandidate(fmt, w, h, rt_w, rt_h)) {
			continue;
		}
		const uint32_t r = ts.Offer(info.data.address, fmt,
		                            w, info.data.size,
		                            now_ms, rt_w, rt_h);
		if (r == 0) {
			continue;
		}
		if (r == 3) {
			// Overflow: count only, periodic summary.
			if ((ts.overflow & 0xffffu) == 0) {
				std::printf(
				    "NHL27TSCAN cand-overflow "
				    "overflow=%llu candidates=%u\n",
				    static_cast<unsigned long long>(
				        ts.overflow),
				    ts.count);
				std::fflush(stdout);
			}
			continue;
		}
		const uint64_t base = info.data.address;
		std::printf(
		    "NHL27TSCAN cand idx=%u addr=0x%llx fmt=g%u "
		    "extent=%ux%u sz=%llu tsharp=%08x,%08x,%08x,%08x "
		    "offer=%u overflow=%llu pixel_bytes=%llu "
		    "pixel_overflow=%llu skipped512=%llu "
		    "first_ms=%lld first_rt=%ux%u\n",
		    ts.count - 1,
		    static_cast<unsigned long long>(base), fmt, w, h,
		    static_cast<unsigned long long>(info.data.size),
		    static_cast<uint32_t>(base >> 8u),
		    static_cast<uint32_t>(base >> 40u) & 0xffu, 0u,
		    0x90000000u, r,
		    static_cast<unsigned long long>(ts.overflow),
		    static_cast<unsigned long long>(ts.pixel_bytes),
		    static_cast<unsigned long long>(
		        ts.pixel_overflow),
		    static_cast<unsigned long long>(ts.skipped512),
		    static_cast<long long>(now_ms), rt_w, rt_h);
		std::fflush(stdout);
		if (r == 1 && w <= 256) {
			const uint64_t want =
			    info.data.size <
			            Exp::TScanState::kPixelPer
			        ? info.data.size
			        : Exp::TScanState::kPixelPer;
			std::vector<uint8_t> bytes(
			    static_cast<size_t>(want));
			const bool ok =
			    LibKernel::Memory::TryReadBacking(
			        base, bytes.data(), want);
			std::printf("NHL27TSCAN pixels idx=%u ok=%u "
			            "bytes=%llu hex=",
			            ts.count - 1, ok ? 1u : 0u,
			            static_cast<unsigned long long>(
			                ok ? want : 0));
			if (ok) {
				for (uint64_t i = 0; i < want; i++) {
					std::printf("%02x", bytes[i]);
				}
			}
			std::printf("\n");
			std::fflush(stdout);
		}
	}
}
static void TScanRun(uint32_t capture_id) {
	namespace Exp = Common::Experiments;
	struct Target { uint64_t base; int32_t idx; };
	std::vector<Target> targets;
	uint64_t placeholder = 0, atlas = 0, board_ph = 0;
	uint64_t placeholders[Exp::TScanState::kPlaceholderCap];
	uint32_t placeholder_count = 0;
	{
		std::lock_guard lock {Exp::g_tscan_mutex};
		auto& ts = Exp::g_tscan;
		for (uint32_t i = 0; i < ts.count; i++) {
			targets.push_back(
			    {ts.addr[i], static_cast<int32_t>(i)});
			ts.hits[i] = 0;
		}
		placeholder = ts.placeholder;
		board_ph    = ts.board_placeholder;
		atlas       = ts.atlas;
		placeholder_count = ts.placeholder_count;
		for (uint32_t i = 0; i < placeholder_count; i++) {
			placeholders[i] = ts.placeholders[i];
			ts.placeholder_hits_each[i] = 0;
		}
		ts.placeholder_hits = ts.atlas_hits =
		    ts.fake_hits = 0;
		ts.hit_overflow = 0;
	}
	// Targets: candidates idx>=0; -1 first placeholder,
	// -2 atlas, -3 fake, -4 board placeholder,
	// -10-i each distinct 4x4 base.
	if (placeholder != 0) {
		targets.push_back({placeholder, -1});
	}
	if (atlas != 0) {
		targets.push_back({atlas, -2});
	}
	targets.push_back({Exp::kTScanFakeBase, -3});
	if (board_ph != 0) {
		targets.push_back({board_ph, -4});
	}
	for (uint32_t i = 0; i < placeholder_count; i++) {
		targets.push_back(
		    {placeholders[i], -10 - static_cast<int32_t>(i)});
	}
	std::unordered_map<uint32_t, std::vector<uint32_t>> by_dw0;
	for (uint32_t i = 0; i < targets.size(); i++) {
		by_dw0[static_cast<uint32_t>(targets[i].base >> 8u)]
		    .push_back(i);
	}
	const auto t0 = std::chrono::steady_clock::now();
	uint64_t mapped = 0, scanned = 0, unreadable = 0;
	uint64_t unreadable_reserved = 0;
	uint64_t unreadable_committed = 0;
	uint64_t mappings = 0, hits_logged = 0;
	uint64_t known_slot_hits = 0;
	bool aborted = false;
	std::vector<uint8_t> chunk(1u << 20);
	uint64_t addr = 0;
	for (;;) {
		LibKernel::Memory::VirtualQueryInfo info {};
		if (LibKernel::Memory::KernelVirtualQuery(
		        reinterpret_cast<const void*>(
		            static_cast<uintptr_t>(addr)),
		        1, &info, sizeof(info)) != 0) {
			break;
		}
		const uint64_t start =
		    static_cast<uint64_t>(info.start);
		const uint64_t end = static_cast<uint64_t>(info.end);
		if (end <= addr || end <= start) {
			break;
		}
		++mappings;
		mapped += end - start;
		for (uint64_t p = start; p < end;) {
			const uint64_t n =
			    std::min<uint64_t>(chunk.size(), end - p);
			// Read in 4 KiB subchunks when the 1 MiB
			// read fails, so one bad page does not
			// void the whole chunk; unreadable split
			// reserved (not committed) vs committed.
			uint64_t sub_done = 0;
			bool     chunk_ok =
			    LibKernel::Memory::TryReadBacking(
			        p, chunk.data(), n);
			if (!chunk_ok) {
				for (uint64_t s = 0; s < n; s += 4096) {
					const uint64_t sn =
					    std::min<uint64_t>(4096, n - s);
					if (LibKernel::Memory::TryReadBacking(
					        p + s, chunk.data() + s, sn)) {
						sub_done += sn;
					} else {
						unreadable += sn;
						if (info.is_committed) {
							unreadable_committed += sn;
						} else {
							unreadable_reserved += sn;
						}
						std::memset(chunk.data() + s, 0,
						            static_cast<size_t>(sn));
					}
				}
				chunk_ok = sub_done != 0;
				scanned += sub_done;
			} else {
				scanned += n;
			}
			if (chunk_ok) {
				for (uint64_t off = 0; off + 16 <= n;
				     off += 4) {
					uint32_t dw[4];
					std::memcpy(dw, chunk.data() + off,
					            sizeof(dw));
					auto it = by_dw0.find(dw[0]);
					if (it == by_dw0.end()) {
						continue;
					}
					for (uint32_t ti : it->second) {
						const auto& t = targets[ti];
						if (!Exp::TScanMatch(t.base, dw[0],
						                     dw[1], dw[3])) {
							continue;
						}
						// Uncapped logging (#347).
						{
							std::lock_guard lock {
							    Exp::g_tscan_mutex};
							auto& ts = Exp::g_tscan;
							if (t.idx >= 0) {
								ts.NoteHit(
								    static_cast<uint32_t>(
								        t.idx));
							} else if (t.idx == -1) {
								++ts.placeholder_hits;
							} else if (t.idx == -2) {
								++ts.atlas_hits;
							} else if (t.idx == -3) {
								++ts.fake_hits;
							} else if (t.idx <= -10) {
								++ts.placeholder_hits_each[
								    static_cast<uint32_t>(
								        -10 - t.idx)];
							}
						}
						++hits_logged;
						const uint64_t hit_addr = p + off;
						uint32_t known_slot = 0;
						{
							std::lock_guard lock {
							    Exp::g_wwatch_mutex};
							known_slot =
							    Exp::g_wwatch.IsKnownSlot(
							        hit_addr)
							        ? 1u
							        : 0u;
						}
						known_slot_hits += known_slot;
						char hex[65] = {};
						uint8_t raw[32] = {};
						const uint64_t hn =
						    std::min<uint64_t>(32, n - off);
						std::memcpy(raw, chunk.data() + off,
						            static_cast<size_t>(hn));
						for (uint32_t i = 0; i < 32; i++) {
							std::snprintf(hex + i * 2, 3,
							              "%02x", raw[i]);
						}
						std::printf(
						    "NHL27TSCAN hit capture=%u "
						    "target=%d base=0x%llx "
						    "addr=0x%llx map=0x%llx-0x%llx "
						    "name=%s prot=%d flex=%u "
						    "direct=%u committed=%u "
						    "known_slot=%u hex32=%s\n",
						    capture_id, t.idx,
						    static_cast<unsigned long long>(
						        t.base),
						    static_cast<unsigned long long>(
						        hit_addr),
						    static_cast<unsigned long long>(
						        start),
						    static_cast<unsigned long long>(
						        end),
						    info.name, info.protection,
						    info.is_flexible,
						    info.is_direct,
						    info.is_committed ? 1u : 0u,
						    known_slot, hex);
						std::fflush(stdout);
					}
				}
			}
			p += n;
			if (std::chrono::duration_cast<
			        std::chrono::seconds>(
			        std::chrono::steady_clock::now() - t0)
			        .count() > 120) {
				aborted = true;
				break;
			}
		}
		if (aborted) {
			break;
		}
		addr = end;
	}
	const auto elapsed_ms =
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now() - t0)
	        .count();
	uint64_t overflow = 0, pixel_overflow = 0;
	uint64_t hit_overflow = 0, ph_overflow = 0;
	uint32_t cand = 0, ph = 0, ah = 0, fh = 0;
	{
		std::lock_guard lock {Exp::g_tscan_mutex};
		auto& ts = Exp::g_tscan;
		cand = ts.count;
		overflow = ts.overflow;
		pixel_overflow = ts.pixel_overflow;
		hit_overflow = ts.hit_overflow;
		ph_overflow = ts.placeholder_overflow;
		ph = ts.placeholder_hits;
		ah = ts.atlas_hits;
		fh = ts.fake_hits;
		// Per-base counts + candidate rank (not filter).
		for (uint32_t i = 0; i < ts.placeholder_count; i++) {
			std::printf(
			    "NHL27TSCAN basecount capture=%u target=%d "
			    "base=0x%llx hits=%u board=%u\n",
			    capture_id, -10 - static_cast<int32_t>(i),
			    static_cast<unsigned long long>(
			        ts.placeholders[i]),
			    ts.placeholder_hits_each[i],
			    ts.placeholders[i] == ts.board_placeholder
			        ? 1u
			        : 0u);
		}
		for (uint32_t i = 0; i < ts.count; i++) {
			std::printf(
			    "NHL27TSCAN candrank capture=%u idx=%u "
			    "addr=0x%llx fmt=g%u extent=%u binds=%u "
			    "hits=%u first_ms=%lld last_ms=%lld "
			    "first_rt=%ux%u\n",
			    capture_id, i,
			    static_cast<unsigned long long>(ts.addr[i]),
			    ts.fmt[i], ts.extent[i], ts.binds[i],
			    ts.hits[i],
			    static_cast<long long>(ts.first_ms[i]),
			    static_cast<long long>(ts.last_ms[i]),
			    ts.first_rt_w[i], ts.first_rt_h[i]);
		}
		std::fflush(stdout);
	}
	std::printf(
	    "NHL27TSCAN summary capture=%u candidates=%u "
	    "overflow=%llu pixel_overflow=%llu placeholder=0x%llx "
	    "placeholder_hits=%u board_placeholder=0x%llx "
	    "placeholders=%u placeholder_overflow=%llu "
	    "atlas=0x%llx atlas_hits=%u "
	    "fake_hits=%u hit_overflow=%llu hits_logged=%llu "
	    "known_slot_hits=%llu "
	    "mappings=%llu mapped=%llu scanned=%llu "
	    "unreadable=%llu unreadable_reserved=%llu "
	    "unreadable_committed=%llu "
	    "elapsed_ms=%lld aborted=%u\n",
	    capture_id, cand,
	    static_cast<unsigned long long>(overflow),
	    static_cast<unsigned long long>(pixel_overflow),
	    static_cast<unsigned long long>(placeholder), ph,
	    static_cast<unsigned long long>(board_ph),
	    placeholder_count,
	    static_cast<unsigned long long>(ph_overflow),
	    static_cast<unsigned long long>(atlas), ah, fh,
	    static_cast<unsigned long long>(hit_overflow),
	    static_cast<unsigned long long>(hits_logged),
	    static_cast<unsigned long long>(known_slot_hits),
	    static_cast<unsigned long long>(mappings),
	    static_cast<unsigned long long>(mapped),
	    static_cast<unsigned long long>(scanned),
	    static_cast<unsigned long long>(unreadable),
	    static_cast<unsigned long long>(unreadable_reserved),
	    static_cast<unsigned long long>(unreadable_committed),
	    static_cast<long long>(elapsed_ms), aborted ? 1u : 0u);
	std::fflush(stdout);
	{
		std::lock_guard lock {Exp::g_io_census_mutex};
		auto& ring = Exp::g_io_read_ring;
		for (uint32_t i = 0; i < ring.count; i++) {
			const auto& r = ring.recs[i];
			std::printf(
			    "NHL27TSCAN kread t_ms=%lld kind=%u "
			    "offset=%lld size=%llu result=%lld "
			    "path=%s\n",
			    static_cast<long long>(r.t_ms), r.kind,
			    static_cast<long long>(r.offset),
			    static_cast<unsigned long long>(r.size),
			    static_cast<long long>(r.result),
			    r.path_id < ring.path_count
			        ? ring.paths[r.path_id]
			        : "<overflow>");
		}
		std::printf(
		    "NHL27TSCAN kread-summary total=%llu kept=%u "
		    "suppressed=%llu path_overflow=%llu\n",
		    static_cast<unsigned long long>(ring.total),
		    ring.count,
		    static_cast<unsigned long long>(ring.suppressed),
		    static_cast<unsigned long long>(
		        ring.path_overflow));
		auto& stub = Exp::g_stub_census;
		for (uint32_t i = 0; i < stub.count; i++) {
			std::printf(
			    "NHL27TSCAN stub name=%s count=%llu "
			    "first_ms=%lld last_ms=%lld\n",
			    stub.names[i],
			    static_cast<unsigned long long>(
			        stub.counts[i]),
			    static_cast<long long>(stub.first_ms[i]),
			    static_cast<long long>(stub.last_ms[i]));
		}
		std::printf(
		    "NHL27TSCAN stub-summary total=%llu names=%u "
		    "overflow=%llu\n",
		    static_cast<unsigned long long>(stub.total),
		    stub.count,
		    static_cast<unsigned long long>(stub.overflow));
		std::fflush(stdout);
	}
}
static void TScanLaunch(uint32_t capture_id) {
	static std::atomic<bool> running {false};
	bool expected = false;
	if (!running.compare_exchange_strong(expected, true)) {
		std::printf("NHL27TSCAN launch-skipped capture=%u "
		            "reason=scan-running\n",
		            capture_id);
		std::fflush(stdout);
		return;
	}
	std::thread([capture_id] {
		TScanRun(capture_id);
		running.store(false);
	}).detach();
}
static uint32_t MagentaSelectDraw(uint64_t ps_hash, uint32_t rt_width,
                                  uint32_t rt_height, uint32_t index_count,
                                  uint32_t color_count, uint64_t tick,
                                  const PreparedBindings* pixel,
                                  const Common::Experiments::MagentaDrawState& draw_state,
                                  uint64_t& ordinal_out,
                                  uint64_t desc_addr = 0) {
	namespace Exp = Common::Experiments;
	const Exp::MagentaConfig& cfg = MagentaConfigOnce();
	ordinal_out = 0;
	if (cfg.parse_error) {
		return 0;
	}
	static Exp::MagentaCensusState  census;
	static Exp::MagentaFireLogState fire_log;
	static std::atomic<uint64_t>    refusals {0};
	TScanNoteBinds(cfg, rt_width, rt_height, pixel);
	// #347 writer watch: learn the descriptor ring only
	// from UI-ps panel/strip draws (desc table addr from PS
	// user_data, same source deepcap reads); expiry/drain
	// checks run on every draw while armed.
	if (cfg.wwatch != 0) {
		const bool learn =
		    ps_hash == cfg.ui_cap_ps &&
		    ((rt_width == 1440 && rt_height == 1232) ||
		     (rt_width == 832 && rt_height == 112));
		WWatchNoteDraw(desc_addr, learn);
	}
	// #348 builder-source capture: start enumerator
	// once + periodic summary (WWATCH off this run).
	if (cfg.bcap != 0) {
		BcapNoteDraw();
	}
	const bool census_wanted =
	    cfg.census != 0 &&
	    Exp::MagentaCensusWanted(ps_hash, rt_width, rt_height);
	// #331 g182 crest paint: scan ps_img[k] (pixel->images; the
	// table_images lane is not scanned) only when a sample
	// selector is set, the mode is on, and the RT already
	// matches, so the carried selector path pays no scan. First
	// matching slot is logged; matches counts every match.
	const bool sample_active = Exp::MagentaSampleActive(cfg);
	uint32_t   sample_slot = 0, sample_matches = 0;
	uint64_t   sample_addr = 0, sample_size = 0;
	uint32_t   sample_w = 0, sample_h = 0, sample_fmt = 0;
	uint32_t   sample_layer = 0, sample_level = 0;
	if (sample_active && cfg.mode != 0 && pixel != nullptr &&
	    Exp::MagentaRtMatches(cfg, rt_width, rt_height)) {
		for (size_t i = 0; i < pixel->images.size(); i++) {
			const auto& binding = pixel->images[i];
			if (!binding.image_id) {
				continue;
			}
			const auto& info = binding.desc.info;
			if (!Exp::MagentaSampleTexMatches(
			        cfg, static_cast<uint32_t>(info.guest_format),
			        info.extent.width, info.extent.height)) {
				continue;
			}
			if (sample_matches == 0) {
				sample_slot  = static_cast<uint32_t>(i);
				sample_addr  = info.data.address;
				sample_size  = info.data.size;
				sample_w     = info.extent.width;
				sample_h     = info.extent.height;
				sample_fmt   = static_cast<uint32_t>(info.guest_format);
				sample_layer = binding.desc.view_info.base_layer;
				sample_level = binding.desc.view_info.base_level;
			}
			++sample_matches;
		}
	}
	const auto match =
	    cfg.mode == 0 ? Exp::MagentaNo
	    : sample_active
	        ? Exp::MagentaMatchWithSample(cfg, ps_hash, rt_width,
	                                      rt_height, index_count,
	                                      color_count, sample_matches != 0)
	        : Exp::MagentaMatch(cfg, ps_hash, rt_width, rt_height,
	                            index_count, color_count);
	if (!census_wanted && match == Exp::MagentaNo) {
		return 0;
	}
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	if (census_wanted) {
		uint64_t   count  = 0;
		const int  result = census.Offer(
		    {ps_hash, rt_width, rt_height, index_count, color_count},
		    Exp::MagentaCensusPs(ps_hash), count);
		if (result == 1) {
			uint32_t s4_w = 0, s4_h = 0, s4_fmt = 0;
			uint32_t s5_w = 0, s5_h = 0, s5_fmt = 0;
			if (pixel != nullptr) {
				const auto tex = [&](size_t slot, uint32_t& w,
				                     uint32_t& h, uint32_t& fmt) {
					if (slot < pixel->images.size() &&
					    pixel->images[slot].image_id) {
						const auto& info =
						    pixel->images[slot].desc.info;
						w   = info.extent.width;
						h   = info.extent.height;
						fmt = static_cast<uint32_t>(
						    info.guest_format);
					}
				};
				tex(4, s4_w, s4_h, s4_fmt);
				tex(5, s5_w, s5_h, s5_fmt);
			}
			std::printf("NHL27MAGENTA census ps=0x%016llx rt=%ux%u "
			            "index=%u colors=%u tick=%llu s4=%ux%u/g%u "
			            "s5=%ux%u/g%u\n",
			            static_cast<unsigned long long>(ps_hash),
			            rt_width, rt_height, index_count, color_count,
			            static_cast<unsigned long long>(tick), s4_w,
			            s4_h, s4_fmt, s5_w, s5_h, s5_fmt);
			std::fflush(stdout);
		}
		if (census.SummaryDue(now_ms)) {
			std::printf("NHL27MAGENTA census-summary keys=%u "
			            "ps_keys=%u strip_keys=%u overflow=%llu "
			            "total=%llu fires=%llu refusals=%llu "
			            "tick=%llu\n",
			            census.key_count, census.ps_keys,
			            census.strip_keys,
			            static_cast<unsigned long long>(census.overflow),
			            static_cast<unsigned long long>(census.total),
			            static_cast<unsigned long long>(fire_log.total),
			            static_cast<unsigned long long>(
			                refusals.load(std::memory_order_relaxed)),
			            static_cast<unsigned long long>(tick));
			std::fflush(stdout);
		}
	}
	if (match == Exp::MagentaNo) {
		return 0;
	}
	uint64_t episode = 0;
	if (cfg.gate != 0 &&
	    !Exp::PanelTraceEpisodeWindow(now_ms, episode)) {
		return 0;
	}
	// Episode id for log lines only; ungated it is a snapshot,
	// never a condition. Ordinal keys on 0 when ungated.
	const auto log_episode = [&]() {
		uint64_t ep = episode;
		if (cfg.gate == 0) {
			int64_t accept_ms = -1;
			Exp::PanelTraceEpisodeSnapshot(ep, accept_ms);
		}
		return ep;
	};
	if (match == Exp::MagentaRefuseMrt) {
		const uint64_t n =
		    refusals.fetch_add(1, std::memory_order_relaxed) + 1;
		if (n <= 8) {
			std::printf("NHL27MAGENTA refuse=mrt episode=%llu "
			            "gate=%u tick=%llu ps=0x%016llx rt=%ux%u "
			            "index=%u colors=%u\n",
			            static_cast<unsigned long long>(log_episode()),
			            cfg.gate,
			            static_cast<unsigned long long>(tick),
			            static_cast<unsigned long long>(ps_hash),
			            rt_width, rt_height, index_count, color_count);
			std::fflush(stdout);
		}
		return 0;
	}
	static Exp::MagentaOrdinalTracker tracker;
	bool                              fire = false;
	ordinal_out = tracker.Offer(cfg.gate != 0 ? episode : 0, tick,
	                            cfg.ordinal, fire);
	if (!fire) {
		return 0;
	}
	const int log_kind = fire_log.Offer();
	if (sample_active) {
		// g182-fire detail replaces the generic fire line (caps
		// never stack). Content hash over guest backing, logged
		// fires only, bounded by kHashCapBytes; a refused read
		// is hash_ok=0, never an acquittal.
		static Exp::MagentaSampleFireLogState sample_log;
		const int sample_kind = sample_log.Offer();
		if (sample_kind == 1) {
			static thread_local uint8_t hash_buf
			    [Exp::MagentaSampleFireLogState::kHashCapBytes];
			const uint64_t hash_bytes =
			    sample_size < Exp::MagentaSampleFireLogState::kHashCapBytes
			        ? sample_size
			        : Exp::MagentaSampleFireLogState::kHashCapBytes;
			const bool hash_ok =
			    sample_addr != 0 && hash_bytes != 0 &&
			    LibKernel::Memory::TryReadBacking(sample_addr, hash_buf,
			                                      hash_bytes);
			const uint64_t sample_hash =
			    hash_ok ? Exp::MagentaBytesHash(hash_buf, hash_bytes) : 0;
			std::printf(
			    "NHL27MAGENTA g182-fire episode=%llu ordinal=%llu "
			    "mode=%u gate=%u tick=%llu ps=0x%016llx "
			    "rt=0x%llx:%ux%u:g%u rt_size=%llu index=%u slot=%u "
			    "matches=%u sampled=0x%llx sampled_fmt=g%u "
			    "sampled_size=%ux%u sampled_bytes=%llu layer=%u "
			    "level=%u hash=0x%016llx hash_ok=%u hash_bytes=%llu "
			    "hash_trunc=%u viewport=%.2f,%.2f,%.2f,%.2f "
			    "scissor=%d,%d,%d,%d blend=%u src=%u dst=%u comb=%u "
			    "cull_front=%u cull_back=%u fires_total=%llu "
			    "sample_fires_total=%llu\n",
			    static_cast<unsigned long long>(log_episode()),
			    static_cast<unsigned long long>(ordinal_out), cfg.mode,
			    cfg.gate, static_cast<unsigned long long>(tick),
			    static_cast<unsigned long long>(ps_hash),
			    static_cast<unsigned long long>(draw_state.rt_addr),
			    rt_width, rt_height, draw_state.rt_format,
			    static_cast<unsigned long long>(draw_state.rt_size),
			    index_count, sample_slot, sample_matches,
			    static_cast<unsigned long long>(sample_addr), sample_fmt,
			    sample_w, sample_h,
			    static_cast<unsigned long long>(sample_size),
			    sample_layer, sample_level,
			    static_cast<unsigned long long>(sample_hash),
			    hash_ok ? 1u : 0u,
			    static_cast<unsigned long long>(hash_bytes),
			    sample_size > hash_bytes ? 1u : 0u,
			    draw_state.viewport_x, draw_state.viewport_y,
			    draw_state.viewport_w, draw_state.viewport_h,
			    draw_state.scissor_left, draw_state.scissor_top,
			    draw_state.scissor_right, draw_state.scissor_bottom,
			    draw_state.blend_enable ? 1u : 0u, draw_state.blend_src,
			    draw_state.blend_dst, draw_state.blend_comb,
			    draw_state.cull_front ? 1u : 0u,
			    draw_state.cull_back ? 1u : 0u,
			    static_cast<unsigned long long>(fire_log.total),
			    static_cast<unsigned long long>(sample_log.total));
			std::fflush(stdout);
		} else if (sample_kind == 2) {
			std::printf("NHL27MAGENTA g182-fire-summary fires=%llu "
			            "episode=%llu tick=%llu ps=0x%016llx rt=%ux%u "
			            "index=%u slot=%u sampled=0x%llx\n",
			            static_cast<unsigned long long>(sample_log.total),
			            static_cast<unsigned long long>(log_episode()),
			            static_cast<unsigned long long>(tick),
			            static_cast<unsigned long long>(ps_hash), rt_width,
			            rt_height, index_count, sample_slot,
			            static_cast<unsigned long long>(sample_addr));
			std::fflush(stdout);
		}
		return cfg.mode;
	}
	if (log_kind == 1) {
		std::printf("NHL27MAGENTA fire episode=%llu ordinal=%llu "
		            "mode=%u gate=%u tick=%llu ps=0x%016llx rt=%ux%u "
		            "index=%u fires_total=%llu\n",
		            static_cast<unsigned long long>(log_episode()),
		            static_cast<unsigned long long>(ordinal_out),
		            cfg.mode, cfg.gate,
		            static_cast<unsigned long long>(tick),
		            static_cast<unsigned long long>(ps_hash), rt_width,
		            rt_height, index_count,
		            static_cast<unsigned long long>(fire_log.total));
		std::fflush(stdout);
	} else if (log_kind == 2) {
		std::printf("NHL27MAGENTA fire-summary fires=%llu "
		            "episode=%llu tick=%llu ps=0x%016llx rt=%ux%u "
		            "index=%u\n",
		            static_cast<unsigned long long>(fire_log.total),
		            static_cast<unsigned long long>(log_episode()),
		            static_cast<unsigned long long>(tick),
		            static_cast<unsigned long long>(ps_hash), rt_width,
		            rt_height, index_count);
		std::fflush(stdout);
	}
	return cfg.mode;
}

// #337 plate substitution + g173 origin ledger (#338: also
// BufferCache::InvalidateMemory before the texture invalidate
// -- #337 only invalidated the texture cache, so the upload
// source ObtainBufferForImage could serve stale cached Buffer
// bytes and already= proved guest memory only; Claude chat
// 470cdf42). Called at the
// ExecutePreparedDraw hook after MagentaSelectDraw, from boot
// (no episode gate: a cached panel may be built before any
// board burst). PrepareBindings for THIS draw already uploaded
// the host image, so the guest write + InvalidateMemory lands
// on the NEXT panel draw's refresh -- panel draws repeat every
// frame, so only the session's first panel draw can miss.
// Writing the shared placeholder backing also colours any
// other draw sampling the same 4x4; that is part of the
// reading (pattern elsewhere = other placeholder uses), while
// pattern in the logo slots is the plate-path proof. Log:
// first 64 substitution details + 60 s summary, counters
// always (NHL27MAGENTA platesub / platesub-summary).
static Common::Experiments::PlateSubState g_plate_sub;
static void PlateSubDraw(uint64_t ps_hash, uint32_t rt_width,
                         uint32_t rt_height, uint64_t tick,
                         const PreparedBindings* pixel,
                         TextureCache& cache, BufferCache& buffers) {
	namespace Exp = Common::Experiments;
	const Exp::MagentaConfig& cfg = MagentaConfigOnce();
	if (pixel == nullptr ||
	    !Exp::PlateSubWanted(cfg, ps_hash, rt_width, rt_height)) {
		return;
	}
	for (size_t i = 0; i < pixel->images.size(); i++) {
		const auto& binding = pixel->images[i];
		if (!binding.image_id) {
			continue;
		}
		const auto& info = binding.desc.info;
		if (static_cast<uint32_t>(info.guest_format) !=
		        Exp::kPlateSubFormat ||
		    info.extent.width != 4 || info.extent.height != 4) {
			continue;
		}
		++g_plate_sub.seen;
		const uint64_t addr = info.data.address;
		if (addr == 0 ||
		    !Exp::PlateSubTexMatches(
		        static_cast<uint32_t>(info.guest_format),
		        info.extent.width, info.extent.height,
		        info.data.size)) {
			++g_plate_sub.refused;
			continue;
		}
		const bool known = g_plate_sub.KnownAddr(addr);
		uint8_t    old_bytes[Exp::kPlateSubBytes] {};
		if (!LibKernel::Memory::TryReadBacking(
		        addr, old_bytes, Exp::kPlateSubBytes)) {
			++g_plate_sub.read_fail;
			continue;
		}
		if (Exp::PlateSubPatternMatches(old_bytes)) {
			++g_plate_sub.already;
			(void)g_plate_sub.RegisterAddr(addr);
			continue;
		}
		const uint64_t old_hash =
		    Exp::MagentaBytesHash(old_bytes, Exp::kPlateSubBytes);
		LibKernel::Memory::WriteBacking(addr, Exp::kPlateSubPattern,
		                                Exp::kPlateSubBytes);
		uint8_t verify[Exp::kPlateSubBytes] {};
		if (!LibKernel::Memory::TryReadBacking(
		        addr, verify, Exp::kPlateSubBytes) ||
		    !Exp::PlateSubPatternMatches(verify)) {
			++g_plate_sub.write_fail;
			continue;
		}
		buffers.InvalidateMemory(addr, Exp::kPlateSubBytes);
		cache.InvalidateMemory(addr, Exp::kPlateSubBytes);
		g_plate_sub.NoteSubstituted(known);
		(void)g_plate_sub.RegisterAddr(addr);
		if (g_plate_sub.OfferDetail()) {
			std::printf(
			    "NHL27MAGENTA platesub addr=0x%llx slot=%zu "
			    "tick=%llu old_hash=0x%016llx rewritten=%u "
			    "seen=%llu substituted=%llu rewritten_total=%llu "
			    "addrs=%u\n",
			    static_cast<unsigned long long>(addr), i,
			    static_cast<unsigned long long>(tick),
			    static_cast<unsigned long long>(old_hash),
			    known ? 1u : 0u,
			    static_cast<unsigned long long>(g_plate_sub.seen),
			    static_cast<unsigned long long>(
			        g_plate_sub.substituted),
			    static_cast<unsigned long long>(
			        g_plate_sub.rewritten),
			    g_plate_sub.addr_count);
			std::fflush(stdout);
		}
	}
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	if (g_plate_sub.SummaryDue(now_ms)) {
		std::printf(
		    "NHL27MAGENTA platesub-summary seen=%llu "
		    "substituted=%llu rewritten=%llu already=%llu "
		    "read_fail=%llu write_fail=%llu refused=%llu "
		    "addrs=%u addr_overflow=%llu tick=%llu\n",
		    static_cast<unsigned long long>(g_plate_sub.seen),
		    static_cast<unsigned long long>(g_plate_sub.substituted),
		    static_cast<unsigned long long>(g_plate_sub.rewritten),
		    static_cast<unsigned long long>(g_plate_sub.already),
		    static_cast<unsigned long long>(g_plate_sub.read_fail),
		    static_cast<unsigned long long>(g_plate_sub.write_fail),
		    static_cast<unsigned long long>(g_plate_sub.refused),
		    g_plate_sub.addr_count,
		    static_cast<unsigned long long>(
		        g_plate_sub.addr_overflow),
		    static_cast<unsigned long long>(tick));
		std::fflush(stdout);
	}
}


// #339 passive slot census: plate-selector draws only (panel
// PS + 1440x1232 RT, the #336/#337 selector), no painting, no
// guest writes. First g173 4x4 binding is the plate candidate;
// extra plate bindings at a different base are reported too
// (slot_seen counts the draw plus each such extra). No plate
// binding at all is the missing lane (sub-capped in the core).
// GPU-dirty T# state is not read at this hook in the staged
// source, so no dirty claim is made (slot_dirty=na).
static void IoCensusSlotDraw(uint64_t ps_hash, uint32_t rt_width,
                             uint32_t rt_height, uint64_t tick,
                             const PreparedBindings* pixel) {
	namespace Exp = Common::Experiments;
	if (!Exp::IoCensusOn() ||
	    !Exp::IoCensusPlateDraw(ps_hash, rt_width, rt_height)) {
		return;
	}
	bool     has_plate  = false;
	uint64_t first_addr = 0;
	if (pixel != nullptr) {
		for (size_t i = 0; i < pixel->images.size(); i++) {
			const auto& binding = pixel->images[i];
			if (!binding.image_id) {
				continue;
			}
			const auto& info = binding.desc.info;
			if (static_cast<uint32_t>(info.guest_format) !=
			        Exp::kPlateSubFormat ||
			    info.extent.width != 4 ||
			    info.extent.height != 4) {
				continue;
			}
			if (has_plate && info.data.address == first_addr) {
				continue;
			}
			if (!has_plate) {
				has_plate  = true;
				first_addr = info.data.address;
			}
			Exp::IoCensusSlot(
			    true, info.data.address,
			    static_cast<uint64_t>(i),
			    static_cast<uint32_t>(info.guest_format),
			    info.extent.width, info.extent.height, tick);
		}
	}
	if (!has_plate) {
		Exp::IoCensusSlot(false, 0, 0, 0, 0, 0, tick);
	}
}


// Widened panel census (#332 outfix348): every draw whose RT
// extent is exactly 1440x1232, any PS/VS (ps_active=0 draws
// included, bindings then none -- a stale pixel binding set is
// never attributed to a PS-less draw). Distinct-signature
// first-sight + per-episode detail window + 60 s summary, caps
// in PanelCensusState. Binding content hash (<=16 KiB guest
// backing prefix) and all-zero / RT-overlap flags are computed
// only on logged lines. Called at the ExecutePreparedDraw hook
// after bindings are prepared, before the witness; draws
// refused before this hook are named in REPORT.md (zero-count
// and depth-copy/mesh-zero/debug-skip lanes log below).
static Common::Experiments::PanelCensusState g_panel_census;
static void PanelCensusSkipLog(const char* kind, uint64_t ps_hash,
                               uint64_t vs_hash, uint32_t index_count,
                               uint64_t tick, uint32_t rt_width,
                               uint32_t rt_height, uint64_t rt_addr) {
	namespace Exp = Common::Experiments;
	const Exp::MagentaConfig& cfg = MagentaConfigOnce();
	if (cfg.panel_census == 0 || cfg.parse_error) {
		return;
	}
	// Zero-count drops reach here with extent 0x0: the RT address
	// must be a panel buffer the census has already seen.
	if (!Exp::PanelCensusRtMatches(rt_width, rt_height) &&
	    !g_panel_census.RtKnown(rt_addr)) {
		return;
	}
	if (!g_panel_census.NoteSkip()) {
		return;
	}
	std::printf("NHL27PANELCENSUS skip kind=%s tick=%llu ps=0x%016llx "
	            "vs=0x%016llx index=%u rt=0x%llx:%ux%u "
	            "skipped_total=%llu\n",
	            kind, static_cast<unsigned long long>(tick),
	            static_cast<unsigned long long>(ps_hash),
	            static_cast<unsigned long long>(vs_hash), index_count,
	            static_cast<unsigned long long>(rt_addr), rt_width,
	            rt_height,
	            static_cast<unsigned long long>(g_panel_census.skipped_total));
	std::fflush(stdout);
}
static void PanelCensusDraw(uint64_t ps_hash, uint64_t vs_hash,
                            bool ps_active, uint32_t rt_width,
                            uint32_t rt_height, uint32_t index_count,
                            uint32_t instance_count, uint32_t color_count,
                            uint64_t tick, const PreparedBindings* pixel,
                            const Common::Experiments::MagentaDrawState& draw_state) {
	namespace Exp = Common::Experiments;
	const Exp::MagentaConfig& cfg = MagentaConfigOnce();
	if (cfg.panel_census == 0 || cfg.parse_error ||
	    !Exp::PanelCensusRtMatches(rt_width, rt_height)) {
		return;
	}
	Exp::PanelCensusKey key;
	key.ps_hash        = ps_hash;
	key.vs_hash        = vs_hash;
	key.index_count    = index_count;
	key.instance_count = instance_count;
	key.color_count    = color_count;
	key.ps_active      = ps_active;
	key.vp_x = static_cast<int32_t>(draw_state.viewport_x);
	key.vp_y = static_cast<int32_t>(draw_state.viewport_y);
	key.vp_w = static_cast<int32_t>(draw_state.viewport_w);
	key.vp_h = static_cast<int32_t>(draw_state.viewport_h);
	key.sc_l = draw_state.scissor_left;
	key.sc_t = draw_state.scissor_top;
	key.sc_r = draw_state.scissor_right;
	key.sc_b = draw_state.scissor_bottom;
	key.blend_enable = draw_state.blend_enable;
	key.blend_src    = draw_state.blend_src;
	key.blend_dst    = draw_state.blend_dst;
	key.blend_comb   = draw_state.blend_comb;
	key.cull_front   = draw_state.cull_front;
	key.cull_back    = draw_state.cull_back;
	uint32_t bindings_total = 0;
	const auto add_binding = [&](uint32_t lane, uint32_t slot, int64_t root,
	                             const TextureBinding* binding) {
		Exp::PanelCensusBinding b;
		b.lane = lane;
		b.slot = slot;
		b.root = root;
		if (binding != nullptr && binding->image_id) {
			const auto& info = binding->desc.info;
			b.bound  = true;
			b.addr   = info.data.address;
			b.size   = info.data.size;
			b.fmt    = static_cast<uint32_t>(info.guest_format);
			b.width  = info.extent.width;
			b.height = info.extent.height;
			b.layer  = binding->desc.view_info.base_layer;
			b.level  = binding->desc.view_info.base_level;
		}
		key.bindings_hash = Exp::PanelCensusHashBinding(key.bindings_hash, b);
		if (key.binding_count < Exp::PanelCensusKey::kMaxBindings) {
			key.bindings[key.binding_count++] = b;
		} else {
			key.bindings_trunc = true;
		}
		++bindings_total;
	};
	if (pixel != nullptr) {
		for (size_t i = 0; i < pixel->images.size(); i++) {
			add_binding(0, static_cast<uint32_t>(i), -1, &pixel->images[i]);
		}
		for (size_t k = 0; k < pixel->table_images.size(); k++) {
			add_binding(1, static_cast<uint32_t>(k),
			            k < pixel->table_roots.size()
			                ? static_cast<int64_t>(pixel->table_roots[k])
			                : -1,
			            &pixel->table_images[k]);
		}
	}
	g_panel_census.RegisterRt(draw_state.rt_addr);
	uint64_t episode = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	uint64_t count = 0;
	bool     detail = false;
	const int result = g_panel_census.Offer(key, episode, count, detail);
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	if (result == 1 || detail) {
		std::string binds;
		char        buf[320];
		for (uint32_t i = 0; i < key.binding_count; i++) {
			const auto& b = key.bindings[i];
			if (!b.bound) {
				std::snprintf(buf, sizeof(buf), "%s%c%u:null",
				              binds.empty() ? "" : " ",
				              b.lane == 0 ? 'i' : 't', b.slot);
				binds += buf;
				continue;
			}
			static thread_local uint8_t hash_buf
			    [Exp::PanelCensusState::kHashCapBytes];
			const uint64_t hash_bytes =
			    b.size < Exp::PanelCensusState::kHashCapBytes
			        ? b.size
			        : Exp::PanelCensusState::kHashCapBytes;
			const bool hash_ok =
			    b.addr != 0 && hash_bytes != 0 &&
			    LibKernel::Memory::TryReadBacking(b.addr, hash_buf,
			                                      hash_bytes);
			bool           all_zero = false;
			const uint64_t hash =
			    hash_ok ? Exp::PanelCensusBytesHashZero(hash_buf, hash_bytes,
			                                           all_zero)
			            : 0;
			// z: 0 = nonzero, 1 = all zero over the full binding,
			// 2 = zero over the hashed prefix only (truncated).
			const uint32_t z = !hash_ok || !all_zero ? 0u
			                   : b.size > hash_bytes ? 2u
			                                         : 1u;
			const bool rt_overlap =
			    g_panel_census.RtKnown(b.addr) ||
			    Exp::MagentaStripKnown(b.addr);
			if (b.lane == 0) {
				std::snprintf(
				    buf, sizeof(buf),
				    "%si%u:0x%llx:g%u:%ux%u:L%u/l%u:sz%llu:h%016llx:"
				    "hok%u:z%u:rt%u%s",
				    binds.empty() ? "" : " ", b.slot,
				    static_cast<unsigned long long>(b.addr), b.fmt,
				    b.width, b.height, b.layer, b.level,
				    static_cast<unsigned long long>(b.size),
				    static_cast<unsigned long long>(hash),
				    hash_ok ? 1u : 0u, z, rt_overlap ? 1u : 0u,
				    b.addr == 0 ? ":nulladdr" : "");
			} else {
				std::snprintf(
				    buf, sizeof(buf),
				    "%st%ur%lld:0x%llx:g%u:%ux%u:L%u/l%u:sz%llu:"
				    "h%016llx:hok%u:z%u:rt%u%s",
				    binds.empty() ? "" : " ", b.slot,
				    static_cast<long long>(b.root),
				    static_cast<unsigned long long>(b.addr), b.fmt,
				    b.width, b.height, b.layer, b.level,
				    static_cast<unsigned long long>(b.size),
				    static_cast<unsigned long long>(hash),
				    hash_ok ? 1u : 0u, z, rt_overlap ? 1u : 0u,
				    b.addr == 0 ? ":nulladdr" : "");
			}
			binds += buf;
		}
		std::printf(
		    "NHL27PANELCENSUS %s episode=%llu panel_seq=%llu tick=%llu "
		    "ps=0x%016llx vs=0x%016llx ps_active=%u "
		    "rt=0x%llx:%ux%u:g%u rt_size=%llu index=%u instances=%u "
		    "colors=%u sig_count=%llu distinct=%u overflow=%llu "
		    "viewport=%.2f,%.2f,%.2f,%.2f scissor=%d,%d,%d,%d "
		    "blend=%u src=%u dst=%u comb=%u cull_front=%u "
		    "cull_back=%u bindings=%u stored=%u trunc=%u binds=[%s]\n",
		    result == 1 ? "first" : "detail",
		    static_cast<unsigned long long>(episode),
		    static_cast<unsigned long long>(g_panel_census.total),
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(ps_hash),
		    static_cast<unsigned long long>(vs_hash),
		    ps_active ? 1u : 0u,
		    static_cast<unsigned long long>(draw_state.rt_addr), rt_width,
		    rt_height, draw_state.rt_format,
		    static_cast<unsigned long long>(draw_state.rt_size),
		    index_count, instance_count, color_count,
		    static_cast<unsigned long long>(count),
		    g_panel_census.key_count,
		    static_cast<unsigned long long>(g_panel_census.overflow),
		    draw_state.viewport_x, draw_state.viewport_y,
		    draw_state.viewport_w, draw_state.viewport_h,
		    draw_state.scissor_left, draw_state.scissor_top,
		    draw_state.scissor_right, draw_state.scissor_bottom,
		    draw_state.blend_enable ? 1u : 0u, draw_state.blend_src,
		    draw_state.blend_dst, draw_state.blend_comb,
		    draw_state.cull_front ? 1u : 0u,
		    draw_state.cull_back ? 1u : 0u, bindings_total,
		    key.binding_count, key.bindings_trunc ? 1u : 0u,
		    binds.c_str());
		std::fflush(stdout);
	}
	if (g_panel_census.SummaryDue(now_ms)) {
		std::printf("NHL27PANELCENSUS summary total=%llu distinct=%u "
		            "overflow=%llu detail_logged=%u skipped=%llu "
		            "rt_addrs=%u rt_overflow=%llu episode=%llu "
		            "tick=%llu ps=0x%016llx index=%u\n",
		            static_cast<unsigned long long>(g_panel_census.total),
		            g_panel_census.key_count,
		            static_cast<unsigned long long>(g_panel_census.overflow),
		            g_panel_census.detail_logged,
		            static_cast<unsigned long long>(
		                g_panel_census.skipped_total),
		            g_panel_census.rt_count,
		            static_cast<unsigned long long>(
		                g_panel_census.rt_overflow),
		            static_cast<unsigned long long>(episode),
		            static_cast<unsigned long long>(tick),
		            static_cast<unsigned long long>(ps_hash), index_count);
		std::fflush(stdout);
	}
}

// Widened writer census (#333 outfix348): every writer to
// 1440x1232/832x112/1440x112/196x100 from session start. Draws
// hook ExecutePreparedDraw (bindings prepared, PS-less included,
// bindings then none); depth-copy/resolve/refused lanes hook
// their return points; cache-TU writers feed the same state via
// WriterCensusCacheEvent in textureCache.cpp. Shared state +
// mutex in experiments.h; Offer + printing under the lock.
// Binding content hash (<=16 KiB prefix) only on printed lines.
static std::string WriterCensusBinds(
    const Common::Experiments::WriterCensusKey& key) {
	namespace Exp = Common::Experiments;
	std::string binds;
	char        buf[320];
	for (uint32_t i = 0; i < key.binding_count; i++) {
		const auto& b = key.bindings[i];
		if (!b.bound) {
			std::snprintf(buf, sizeof(buf), "%s%c%u:null",
			              binds.empty() ? "" : " ",
			              b.lane == 0 ? 'i' : 't', b.slot);
			binds += buf;
			continue;
		}
		static thread_local uint8_t hash_buf
		    [Exp::WriterCensusState::kHashCapBytes];
		const uint64_t hash_bytes =
		    b.size < Exp::WriterCensusState::kHashCapBytes
		        ? b.size
		        : Exp::WriterCensusState::kHashCapBytes;
		const bool hash_ok =
		    b.addr != 0 && hash_bytes != 0 &&
		    LibKernel::Memory::TryReadBacking(b.addr, hash_buf,
		                                      hash_bytes);
		bool           all_zero = false;
		const uint64_t hash =
		    hash_ok ? Exp::PanelCensusBytesHashZero(hash_buf, hash_bytes,
		                                           all_zero)
		            : 0;
		const uint32_t z = !hash_ok || !all_zero ? 0u
		                   : b.size > hash_bytes ? 2u
		                                         : 1u;
		const bool rt_overlap =
		    Exp::g_writer_census.RtLane(b.addr) >= 0 ||
		    Exp::MagentaStripKnown(b.addr);
		if (b.lane == 0) {
			std::snprintf(
			    buf, sizeof(buf),
			    "%si%u:0x%llx:g%u:%ux%u:L%u/l%u:sz%llu:h%016llx:"
			    "hok%u:z%u:rt%u%s",
			    binds.empty() ? "" : " ", b.slot,
			    static_cast<unsigned long long>(b.addr), b.fmt,
			    b.width, b.height, b.layer, b.level,
			    static_cast<unsigned long long>(b.size),
			    static_cast<unsigned long long>(hash),
			    hash_ok ? 1u : 0u, z, rt_overlap ? 1u : 0u,
			    b.addr == 0 ? ":nulladdr" : "");
		} else {
			std::snprintf(
			    buf, sizeof(buf),
			    "%st%ur%lld:0x%llx:g%u:%ux%u:L%u/l%u:sz%llu:"
			    "h%016llx:hok%u:z%u:rt%u%s",
			    binds.empty() ? "" : " ", b.slot,
			    static_cast<long long>(b.root),
			    static_cast<unsigned long long>(b.addr), b.fmt,
			    b.width, b.height, b.layer, b.level,
			    static_cast<unsigned long long>(b.size),
			    static_cast<unsigned long long>(hash),
			    hash_ok ? 1u : 0u, z, rt_overlap ? 1u : 0u,
			    b.addr == 0 ? ":nulladdr" : "");
		}
		binds += buf;
	}
	return binds;
}
static void WriterCensusPrintLine(
    const char* tag,
    const Common::Experiments::WriterCensusKey& key, uint64_t episode,
    uint64_t seq, uint64_t tick, uint64_t sig_count) {
	namespace Exp = Common::Experiments;
	const std::string binds = WriterCensusBinds(key);
	std::printf(
	    "NHL27WRITERCENSUS %s kind=%s sub=%s subkind=%u lane=%d "
	    "episode=%llu seq=%llu tick=%llu ps=0x%016llx vs=0x%016llx "
	    "ps_active=%u dst=0x%llx:%ux%u:g%u dst_size=%llu "
	    "src=0x%llx:%ux%u:g%u src_size=%llu mip=%u layer=%u "
	    "clear=%llu path=%llu index=%u instances=%u "
	    "first_instance=%u vertex_offset=%d first_vertex=%u "
	    "indexed=%u indirect=%u indirect_args=0x%llx "
	    "indirect_count=0x%llx indirect_stride=%u "
	    "indirect_max=%u indirect_indexed=%u colors=%u "
	    "sig_count=%llu distinct=%u overflow=%llu "
	    "viewport=%d,%d,%d,%d scissor=%d,%d,%d,%d blend=%u "
	    "src_blend=%u dst_blend=%u comb=%u cull_front=%u "
	    "cull_back=%u bindings=%u trunc=%u binds=[%s]\n",
	    tag, Exp::WriterKindName(key.kind),
	    key.kind == Exp::WriterRefused
	        ? Exp::WriterRefusedName(key.subkind)
	        : "-",
	    key.subkind, key.lane,
	    static_cast<unsigned long long>(episode),
	    static_cast<unsigned long long>(seq),
	    static_cast<unsigned long long>(tick),
	    static_cast<unsigned long long>(key.ps_hash),
	    static_cast<unsigned long long>(key.vs_hash),
	    key.ps_active ? 1u : 0u,
	    static_cast<unsigned long long>(key.dst_addr), key.dst_w,
	    key.dst_h, key.dst_fmt,
	    static_cast<unsigned long long>(key.dst_size),
	    static_cast<unsigned long long>(key.src_addr), key.src_w,
	    key.src_h, key.src_fmt,
	    static_cast<unsigned long long>(key.src_size), key.mip,
	    key.layer, static_cast<unsigned long long>(key.clear_class),
	    static_cast<unsigned long long>(key.path), key.index_count,
	    key.instance_count, key.first_instance, key.vertex_offset,
	    key.first_vertex, key.indexed ? 1u : 0u,
	    key.indirect ? 1u : 0u,
	    static_cast<unsigned long long>(key.indirect_args),
	    static_cast<unsigned long long>(key.indirect_count_addr),
	    key.indirect_stride, key.indirect_max_count,
	    key.indirect_indexed ? 1u : 0u, key.color_count,
	    static_cast<unsigned long long>(sig_count),
	    Exp::g_writer_census.key_count,
	    static_cast<unsigned long long>(
	        Exp::g_writer_census.OverflowTotal()),
	    key.vp_x, key.vp_y, key.vp_w, key.vp_h, key.sc_l, key.sc_t,
	    key.sc_r, key.sc_b, key.blend_enable ? 1u : 0u, key.blend_src,
	    key.blend_dst, key.blend_comb, key.cull_front ? 1u : 0u,
	    key.cull_back ? 1u : 0u, key.binding_count,
	    key.bindings_trunc ? 1u : 0u, binds.c_str());
	std::fflush(stdout);
}
// Offer + dump + summary, caller holds g_writer_census_mutex.
static void WriterCensusOfferLocked(
    Common::Experiments::WriterCensusKey key, uint64_t episode,
    uint64_t tick) {
	namespace Exp = Common::Experiments;
	auto& state   = Exp::g_writer_census;
	if (key.lane < 0 && key.dst_addr != 0) {
		key.lane = state.RtLane(key.dst_addr);
	}
	if (key.lane >= 0) {
		state.RegisterRt(key.dst_addr, key.lane);
	}
	if (state.BeginDump(episode)) {
		Exp::WriterRingEntry entry;
		while (state.NextDump(entry)) {
			WriterCensusPrintLine("ring", entry.key, entry.episode,
			                      entry.seq, entry.tick,
			                      entry.sig_count);
		}
	}
	uint64_t count = 0;
	uint64_t seq   = 0;
	bool     log   = false;
	bool     detail = false;
	state.Offer(key, episode, tick, count, log, detail, seq);
	if (log || detail) {
		WriterCensusPrintLine(log ? "first" : "detail", key, episode,
		                      seq, tick, count);
	}
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	if (state.SummaryDue(now_ms)) {
		std::printf(
		    "NHL27WRITERCENSUS summary total=%llu distinct=%u "
		    "overflow=%llu first_logged=%u pre_first_logged=%u "
		    "detail_logged=%u refused=%llu refused_unknown=%llu "
		    "lane_total=%llu,%llu,%llu,%llu "
		    "kind_total=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
		    "%llu,%llu,%llu,%llu,%llu part_overflow=%llu,%llu,"
		    "%llu,%llu,%llu ring_first=%llu/%llu ring_event=%llu/%llu "
		    "evicted_undumped=%llu dumped=%llu dump_trunc=%llu "
		    "rt_addrs=%u rt_overflow=%llu episode=%llu tick=%llu\n",
		    static_cast<unsigned long long>(state.total),
		    state.key_count,
		    static_cast<unsigned long long>(state.OverflowTotal()),
		    state.first_logged, state.pre_first_logged,
		    state.detail_logged,
		    static_cast<unsigned long long>(state.refused_total),
		    static_cast<unsigned long long>(state.refused_unknown),
		    static_cast<unsigned long long>(state.lane_total[0]),
		    static_cast<unsigned long long>(state.lane_total[1]),
		    static_cast<unsigned long long>(state.lane_total[2]),
		    static_cast<unsigned long long>(state.lane_total[3]),
		    static_cast<unsigned long long>(state.kind_total[0]),
		    static_cast<unsigned long long>(state.kind_total[1]),
		    static_cast<unsigned long long>(state.kind_total[2]),
		    static_cast<unsigned long long>(state.kind_total[3]),
		    static_cast<unsigned long long>(state.kind_total[4]),
		    static_cast<unsigned long long>(state.kind_total[5]),
		    static_cast<unsigned long long>(state.kind_total[6]),
		    static_cast<unsigned long long>(state.kind_total[7]),
		    static_cast<unsigned long long>(state.kind_total[8]),
		    static_cast<unsigned long long>(state.kind_total[9]),
		    static_cast<unsigned long long>(state.kind_total[10]),
		    static_cast<unsigned long long>(state.kind_total[11]),
		    static_cast<unsigned long long>(state.kind_total[12]),
		    static_cast<unsigned long long>(state.part_overflow[0]),
		    static_cast<unsigned long long>(state.part_overflow[1]),
		    static_cast<unsigned long long>(state.part_overflow[2]),
		    static_cast<unsigned long long>(state.part_overflow[3]),
		    static_cast<unsigned long long>(state.part_overflow[4]),
		    static_cast<unsigned long long>(state.first_ring.pushed),
		    static_cast<unsigned long long>(state.first_ring.wrapped),
		    static_cast<unsigned long long>(state.event_ring.pushed),
		    static_cast<unsigned long long>(state.event_ring.wrapped),
		    static_cast<unsigned long long>(
		        state.first_ring.evicted_undumped +
		        state.event_ring.evicted_undumped),
		    static_cast<unsigned long long>(state.first_ring.dumped +
		                                   state.event_ring.dumped),
		    static_cast<unsigned long long>(state.dump_trunc),
		    state.rt_count,
		    static_cast<unsigned long long>(state.rt_overflow),
		    static_cast<unsigned long long>(episode),
		    static_cast<unsigned long long>(tick));
		std::fflush(stdout);
	}
}
static bool WriterCensusEnabled() {
	const auto& cfg = MagentaConfigOnce();
	return cfg.writer_census != 0 && !cfg.parse_error;
}
// Packet disposition census (#343 outfix348): fed by
// FrameCapDraw (prepared), WriterCensusRefused (refused
// subkinds) and WriterCensusSimple (depth-copy/resolve).
// Requires FRAMECAP=1 for the window; PACKETCAP alone is
// inert. Non-prepared in-window packets in board/unknown
// lanes get one line in KYTY_MAGENTA_PACKETCAP_FILE
// (default nhl27-packetcap348.txt in cwd); prepared packets
// are counted only. Stdout: per-capture end line + 60 s
// summary. Lock order framecap -> packetcap.
static bool PacketCapEnabled() {
	const auto& cfg = MagentaConfigOnce();
	return cfg.packet_cap != 0 && cfg.frame_cap != 0 && !cfg.parse_error;
}
static std::FILE* PacketCapFile() {
	static std::FILE* dump_file  = nullptr;
	static bool       dump_tried = false;
	if (!dump_tried) {
		dump_tried       = true;
		const char* path = std::getenv("KYTY_MAGENTA_PACKETCAP_FILE");
		dump_file        = std::fopen(
            path != nullptr && path[0] != '\0' ? path
                                               : "nhl27-packetcap348.txt",
            "a");
		if (dump_file == nullptr) {
			++Common::Experiments::g_packetcap.file_fail;
		}
	}
	return dump_file;
}
static void PacketCapNote(uint32_t disp, uint64_t ps_hash, uint64_t vs_hash,
                          uint32_t index_count, uint32_t instance_count,
                          uint64_t tick, int64_t frame, uint64_t dst_addr,
                          uint32_t dst_w, uint32_t dst_h, uint64_t path) {
	namespace Exp = Common::Experiments;
	if (!PacketCapEnabled()) {
		return;
	}
	std::lock_guard lock {Exp::g_packetcap_mutex};
	auto&           pc   = Exp::g_packetcap;
	int32_t         lane = 6;
	const int       action =
	    pc.Offer(disp, frame, dst_addr, dst_w, dst_h, lane);
	if (action == 1) {
		if (std::FILE* dump_file = PacketCapFile()) {
			std::fprintf(
			    dump_file,
			    "NHL27PACKETCAP packet capture=%u frame=%lld "
			    "disp=%s disp_id=%u lane=%d ps=0x%016llx "
			    "vs=0x%016llx index=%u instances=%u "
			    "dst=0x%llx:%ux%u path=%llu tick=%llu\n",
			    pc.capture_id, static_cast<long long>(frame),
			    Exp::PacketDispName(disp), disp, lane,
			    static_cast<unsigned long long>(ps_hash),
			    static_cast<unsigned long long>(vs_hash), index_count,
			    instance_count,
			    static_cast<unsigned long long>(dst_addr), dst_w,
			    dst_h, static_cast<unsigned long long>(path),
			    static_cast<unsigned long long>(tick));
			std::fflush(dump_file);
		}
	}
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	if (pc.SummaryDue(now_ms)) {
		uint64_t refused = 0, prepared = 0, unknown = 0;
		for (uint32_t d = 0; d < Exp::PacketDispCount; d++) {
			for (int32_t l = 0; l <= 5; l++) {
				if (d == Exp::PacketPrepared) {
					prepared += pc.session[d][l];
				} else if (d < Exp::PacketDepthCopy) {
					refused += pc.session[d][l];
				}
				if (l == 5) {
					unknown += pc.session[d][l];
				}
			}
		}
		std::printf(
		    "NHL27PACKETCAP summary prepared_window=%llu "
		    "refused_board_unknown=%llu unknown_lane=%llu "
		    "outside=%llu late=%llu lines=%llu "
		    "line_overflow=%llu rt_addrs=%u rt_overflow=%llu "
		    "file_fail=%llu predicated_hooked=0 "
		    "compute_hooked=0 tick=%llu frame=%lld\n",
		    static_cast<unsigned long long>(prepared),
		    static_cast<unsigned long long>(refused),
		    static_cast<unsigned long long>(unknown),
		    static_cast<unsigned long long>(pc.outside),
		    static_cast<unsigned long long>(pc.late),
		    static_cast<unsigned long long>(pc.lines),
		    static_cast<unsigned long long>(pc.line_overflow),
		    pc.rt_count,
		    static_cast<unsigned long long>(pc.rt_overflow),
		    static_cast<unsigned long long>(pc.file_fail),
		    static_cast<unsigned long long>(tick),
		    static_cast<long long>(frame));
		std::fflush(stdout);
	}
}
static void PacketCapWindow(bool pending, bool capturing,
                            int64_t pending_frame, int64_t start_frame,
                            uint32_t capture_id) {
	if (!PacketCapEnabled()) {
		return;
	}
	std::lock_guard lock {Common::Experiments::g_packetcap_mutex};
	Common::Experiments::g_packetcap.NoteWindow(
	    pending, capturing, pending_frame, start_frame, capture_id);
}
static void PacketCapCaptureEnd(uint32_t capture_id) {
	namespace Exp = Common::Experiments;
	if (!PacketCapEnabled()) {
		return;
	}
	std::lock_guard lock {Exp::g_packetcap_mutex};
	auto&           pc = Exp::g_packetcap;
	char            refused_sub[512];
	int             off = 0;
	for (uint32_t sub = 0; sub < 12; sub++) {
		off += std::snprintf(
		    refused_sub + off, sizeof(refused_sub) - off, "%s%llu",
		    sub == 0 ? "" : ",",
		    static_cast<unsigned long long>(pc.CaptureSum(
		        Exp::PacketRefusedBase + sub,
		        Exp::PacketRefusedBase + sub, 5)));
	}
	char line[1024];
	std::snprintf(
	    line, sizeof(line),
	    "NHL27PACKETCAP end capture=%u start_frame=%lld "
	    "prepared_lane=%llu,%llu,%llu,%llu,%llu "
	    "refused_sub=%s depthcopy=%llu resolve=%llu "
	    "unknown=%llu other=%llu lines=%llu "
	    "line_overflow=%llu late=%llu file_fail=%llu "
	    "predicated_hooked=0 compute_hooked=0\n",
	    capture_id, static_cast<long long>(pc.start_frame),
	    static_cast<unsigned long long>(pc.capture[0][0]),
	    static_cast<unsigned long long>(pc.capture[0][1]),
	    static_cast<unsigned long long>(pc.capture[0][2]),
	    static_cast<unsigned long long>(pc.capture[0][3]),
	    static_cast<unsigned long long>(pc.capture[0][4]),
	    refused_sub,
	    static_cast<unsigned long long>(
	        pc.CaptureSum(Exp::PacketDepthCopy, Exp::PacketDepthCopy, 5)),
	    static_cast<unsigned long long>(pc.CaptureSum(
	        Exp::PacketResolve, Exp::PacketResolveSame, 5)),
	    static_cast<unsigned long long>(
	        pc.CaptureSum(0, Exp::PacketDispCount - 1, 5) -
	        pc.CaptureSum(0, Exp::PacketDispCount - 1, 4)),
	    static_cast<unsigned long long>(
	        pc.CaptureSum(0, Exp::PacketDispCount - 1, 6) -
	        pc.CaptureSum(0, Exp::PacketDispCount - 1, 5)),
	    static_cast<unsigned long long>(pc.lines_this),
	    static_cast<unsigned long long>(pc.line_overflow_this),
	    static_cast<unsigned long long>(pc.late),
	    static_cast<unsigned long long>(pc.file_fail));
	std::printf("%s", line);
	std::fflush(stdout);
	if (std::FILE* dump_file = PacketCapFile()) {
		std::fprintf(dump_file, "%s", line);
		std::fflush(dump_file);
	}
}
// Non-draw / refused event with scalar fields (draw TU lanes).
static void WriterCensusSimple(uint32_t kind, uint32_t subkind,
                               uint64_t ps_hash, uint64_t vs_hash,
                               uint32_t index_count,
                               uint32_t instance_count, uint64_t tick,
                               uint64_t dst_addr, uint32_t dst_w,
                               uint32_t dst_h, uint32_t dst_fmt,
                               uint64_t dst_size, uint64_t src_addr,
                               uint32_t src_w, uint32_t src_h,
                               uint32_t src_fmt, uint64_t src_size,
                               uint64_t path, int64_t frame_num) {
	// #343: depth-copy/resolve successes are packet
	// dispositions (refused feeds PacketCapNote directly in
	// WriterCensusRefused, never double-counted here).
	if (kind == Common::Experiments::WriterDepthCopy ||
	    kind == Common::Experiments::WriterResolve) {
		PacketCapNote(
		    kind == Common::Experiments::WriterDepthCopy
		        ? Common::Experiments::PacketDepthCopy
		        : subkind != 0
		              ? Common::Experiments::PacketResolveSame
		              : Common::Experiments::PacketResolve,
		    ps_hash, vs_hash, index_count, instance_count, tick,
		    frame_num, dst_addr, dst_w, dst_h, path);
	}
	namespace Exp = Common::Experiments;
	if (!WriterCensusEnabled()) {
		return;
	}
	Exp::WriterCensusKey key;
	key.kind           = kind;
	key.subkind        = subkind;
	key.lane           = Exp::WriterExtentLane(dst_w, dst_h);
	key.dst_addr       = dst_addr;
	key.dst_size       = dst_size;
	key.dst_fmt        = dst_fmt;
	key.dst_w          = dst_w;
	key.dst_h          = dst_h;
	key.src_addr       = src_addr;
	key.src_size       = src_size;
	key.src_fmt        = src_fmt;
	key.src_w          = src_w;
	key.src_h          = src_h;
	key.path           = path;
	key.ps_hash        = ps_hash;
	key.vs_hash        = vs_hash;
	key.index_count    = index_count;
	key.instance_count = instance_count;
	uint64_t episode   = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	std::lock_guard lock {Exp::g_writer_census_mutex};
	WriterCensusOfferLocked(key, episode, tick);
}
static bool FrameWitnessEnabled();
static void FrameWitnessNoteRefused(uint32_t subkind, uint32_t dst_w,
                                    uint32_t dst_h) {
	namespace Exp = Common::Experiments;
	if (!FrameWitnessEnabled()) {
		return;
	}
	uint64_t episode   = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	if (episode == 0) {
		return;
	}
	std::lock_guard lock {Exp::g_frame_witness_mutex};
	Exp::g_frame_witness.NoteRefused(
	    Exp::FrameWitnessLane(dst_w, dst_h),
	    subkind == Exp::WriterRefusedPrepareFail);
}
static void WriterCensusRefused(uint32_t subkind, uint64_t ps_hash,
                                uint64_t vs_hash, uint32_t index_count,
                                uint32_t instance_count, uint64_t tick,
                                uint64_t dst_addr, uint32_t dst_w,
                                uint32_t dst_h, uint64_t path,
                                int64_t frame_num) {
	// #343 packet disposition: every refused packet, board
	// lane or not; the census filters/counts by lane+window.
	PacketCapNote(Common::Experiments::PacketRefusedBase + subkind,
	              ps_hash, vs_hash, index_count, instance_count, tick,
	              frame_num, dst_addr, dst_w, dst_h, path);
	FrameWitnessNoteRefused(subkind, dst_w, dst_h);
	WriterCensusSimple(Common::Experiments::WriterRefused, subkind,
	                   ps_hash, vs_hash, index_count, instance_count,
	                   tick, dst_addr, dst_w, dst_h, 0, 0, 0, 0, 0, 0,
	                   0, path, frame_num);
}
static void WriterCensusDraw(
    uint64_t ps_hash, uint64_t vs_hash, bool ps_active,
    uint32_t rt_width, uint32_t rt_height, uint32_t index_count,
    uint32_t instance_count, uint32_t first_instance,
    int32_t vertex_offset, uint32_t first_vertex, bool indexed,
    bool indirect, uint64_t indirect_args,
    uint64_t indirect_count_addr, uint32_t indirect_stride,
    uint32_t indirect_max_count, bool indirect_indexed,
    uint32_t color_count, uint64_t tick,
    const PreparedBindings* pixel,
    const Common::Experiments::MagentaDrawState& draw_state) {
	namespace Exp = Common::Experiments;
	if (!WriterCensusEnabled()) {
		return;
	}
	const int32_t lane = Exp::WriterExtentLane(rt_width, rt_height);
	if (lane < 0) {
		return;
	}
	Exp::WriterCensusKey key;
	key.kind           = Exp::WriterDraw;
	key.lane           = lane;
	key.dst_addr       = draw_state.rt_addr;
	key.dst_size       = draw_state.rt_size;
	key.dst_fmt        = draw_state.rt_format;
	key.dst_w          = rt_width;
	key.dst_h          = rt_height;
	key.ps_hash        = ps_hash;
	key.vs_hash        = vs_hash;
	key.index_count    = index_count;
	key.instance_count = instance_count;
	key.first_instance = first_instance;
	key.vertex_offset  = vertex_offset;
	key.first_vertex   = first_vertex;
	key.indexed        = indexed;
	key.indirect       = indirect;
	key.indirect_args  = indirect_args;
	key.indirect_count_addr = indirect_count_addr;
	key.indirect_stride     = indirect_stride;
	key.indirect_max_count  = indirect_max_count;
	key.indirect_indexed    = indirect_indexed;
	key.color_count    = color_count;
	key.ps_active      = ps_active;
	key.vp_x = static_cast<int32_t>(draw_state.viewport_x);
	key.vp_y = static_cast<int32_t>(draw_state.viewport_y);
	key.vp_w = static_cast<int32_t>(draw_state.viewport_w);
	key.vp_h = static_cast<int32_t>(draw_state.viewport_h);
	key.sc_l = draw_state.scissor_left;
	key.sc_t = draw_state.scissor_top;
	key.sc_r = draw_state.scissor_right;
	key.sc_b = draw_state.scissor_bottom;
	key.blend_enable = draw_state.blend_enable;
	key.blend_src    = draw_state.blend_src;
	key.blend_dst    = draw_state.blend_dst;
	key.blend_comb   = draw_state.blend_comb;
	key.cull_front   = draw_state.cull_front;
	key.cull_back    = draw_state.cull_back;
	const auto add_binding = [&](uint32_t lane_id, uint32_t slot,
	                             int64_t root,
	                             const TextureBinding* binding) {
		Exp::PanelCensusBinding b;
		b.lane = lane_id;
		b.slot = slot;
		b.root = root;
		if (binding != nullptr && binding->image_id) {
			const auto& info = binding->desc.info;
			b.bound  = true;
			b.addr   = info.data.address;
			b.size   = info.data.size;
			b.fmt    = static_cast<uint32_t>(info.guest_format);
			b.width  = info.extent.width;
			b.height = info.extent.height;
			b.layer  = binding->desc.view_info.base_layer;
			b.level  = binding->desc.view_info.base_level;
		}
		key.bindings_hash = Exp::PanelCensusHashBinding(key.bindings_hash, b);
		if (key.binding_count < Exp::WriterCensusKey::kMaxBindings) {
			key.bindings[key.binding_count++] = b;
		} else {
			key.bindings_trunc = true;
		}
	};
	if (pixel != nullptr) {
		for (size_t i = 0; i < pixel->images.size(); i++) {
			add_binding(0, static_cast<uint32_t>(i), -1, &pixel->images[i]);
		}
		for (size_t k = 0; k < pixel->table_images.size(); k++) {
			add_binding(1, static_cast<uint32_t>(k),
			            k < pixel->table_roots.size()
			                ? static_cast<int64_t>(pixel->table_roots[k])
			                : -1,
			            &pixel->table_images[k]);
		}
	}
	uint64_t episode   = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	std::lock_guard lock {Exp::g_writer_census_mutex};
	WriterCensusOfferLocked(key, episode, tick);
}

// Icon-quad witness (#330 outfix348): called for every draw at
// the ExecutePreparedDraw hook (after PrepareBindings +
// PrepareGraphicsBindings + vertex/index acquire, before pipeline
// creation). Predicate-first: exact icon draw (ps ed2e822d,
// 832x112, index=6) and text-strip sibling (same ps/RT,
// index>=54) register their RT guest address and log full
// pipeline/dynamic/vertex state (first-N + per-episode); any
// later draw into a registered strip address and any draw
// sampling one logs a bounded sequence line on one timeline, so
// icon -> later strip draws -> composite ordering, overwrite by
// draw, and sampled address/layer vs written address/layer are
// all in the record. Guest index/vertex bytes via TryReadBacking
// only; refused reads count read_fail, never acquit. Caps in
// MagentaWitnessState; summary <=1/60 s. Compute dispatch has
// no hook in the staged files: silence never acquits compute.
static void MagentaWitnessDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
                               const DrawEmitInfo& emit,
                               const DrawIndexBufferSource& index_source,
                               DrawRenderState& state,
                               const PreparedBindings* pixel, uint64_t tick,
                               uint32_t magenta_mode) {
	namespace Exp = Common::Experiments;
	const Exp::MagentaConfig& cfg = MagentaConfigOnce();
	if (cfg.witness == 0 || cfg.parse_error || state.color_count == 0 ||
	    !state.ps_active || !state.ps_input_info.stage) {
		return;
	}
	const uint64_t ps_hash = state.ps_input_info.stage.program->shader_hash;
	const auto&    rt0     = state.colors[0];
	const auto     ext     = rt0.Extent();
	const uint64_t rt_addr = rt0.desc.info.data.address;
	const bool     strip_rt_shape = ext.width == 832 && ext.height == 112;
	const bool     icon = ps_hash == cfg.ps_hash && strip_rt_shape &&
	                  draw.index_count == 6;
	const bool     text = ps_hash == cfg.ps_hash && strip_rt_shape &&
	                  draw.index_count >= 54;
	uint32_t       sampled_slot = 0;
	uint64_t       sampled_addr = 0;
	uint32_t       sampled_layer = 0;
	uint32_t       sampled_level = 0;
	// #331 (Claude Dec25): report BOTH composite inputs ps_img[4]
	// and ps_img[5] explicitly. The old first-known-strip scan
	// could name the text strip and hide that ps_img[4] (the icon
	// strip slot) bound a different/unknown address.
	uint64_t ps4_addr = 0, ps5_addr = 0;
	uint32_t ps4_layer = 0, ps4_level = 0, ps5_layer = 0, ps5_level = 0;
	bool     ps4_known = false, ps5_known = false;
	if (!icon && !text && pixel != nullptr &&
	    Exp::MagentaStripCount() != 0) {
		const auto ps_slot = [&](size_t slot, uint64_t& addr,
		                         uint32_t& layer, uint32_t& level,
		                         bool& known) {
			if (slot < pixel->images.size() &&
			    pixel->images[slot].image_id) {
				const auto& binding = pixel->images[slot];
				addr  = binding.desc.info.data.address;
				layer = binding.desc.view_info.base_layer;
				level = binding.desc.view_info.base_level;
				known = Exp::MagentaStripKnown(addr);
			}
		};
		ps_slot(4, ps4_addr, ps4_layer, ps4_level, ps4_known);
		ps_slot(5, ps5_addr, ps5_layer, ps5_level, ps5_known);
		for (size_t i = 0; i < pixel->images.size(); i++) {
			const auto& binding = pixel->images[i];
			if (binding.image_id &&
			    Exp::MagentaStripKnown(binding.desc.info.data.address)) {
				sampled_slot  = static_cast<uint32_t>(i);
				sampled_addr  = binding.desc.info.data.address;
				sampled_layer = binding.desc.view_info.base_layer;
				sampled_level = binding.desc.view_info.base_level;
				break;
			}
		}
	}
	const bool composite = sampled_addr != 0;
	const bool strip_rt  = !icon && !text && !composite &&
	                      Exp::MagentaStripKnown(rt_addr);
	if (!icon && !text && !composite && !strip_rt) {
		return;
	}
	static Exp::MagentaWitnessState wit;
	const uint32_t kind = icon ? 0 : text ? 1 : strip_rt ? 2 : 3;
	const uint64_t seq  = wit.NoteDraw(kind);
	int            reg  = 0;
	if (icon || text) {
		reg = Exp::MagentaRegisterStrip(rt_addr);
	}
	uint64_t episode   = 0;
	int64_t  accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	const char* kind_name = icon ? "icon" : text ? "text" : strip_rt ? "strip" : "composite";
	if (wit.OfferSeq(kind)) {
		std::printf("NHL27MAGENTA witness-seq seq=%llu kind=%s episode=%llu "
		            "tick=%llu mode=%u magenta=%u ps=0x%016llx index=%u "
		            "instances=%u rt=0x%llx:%ux%u:g%u slot=%u "
		            "guest_mip=%u guest_layer=%u view_level=%u "
		            "view_layer=%u sampled=0x%llx sampled_slot=%u "
		            "sampled_level=%u sampled_layer=%u "
		            "ps4=0x%llx ps4_known=%u ps4_level=%u ps4_layer=%u "
		            "ps5=0x%llx ps5_known=%u ps5_level=%u ps5_layer=%u "
		            "reg=%d since_icon=%llu\n",
		            static_cast<unsigned long long>(seq), kind_name,
		            static_cast<unsigned long long>(episode),
		            static_cast<unsigned long long>(tick), cfg.mode,
		            magenta_mode,
		            static_cast<unsigned long long>(ps_hash),
		            draw.index_count, draw.instance_count,
		            static_cast<unsigned long long>(rt_addr), ext.width,
		            ext.height,
		            static_cast<uint32_t>(rt0.desc.info.guest_format),
		            rt0.target_slot, rt0.guest_mip_level,
		            rt0.guest_array_layer, rt0.desc.view_info.base_level,
		            rt0.desc.view_info.base_layer,
		            static_cast<unsigned long long>(sampled_addr),
		            sampled_slot, sampled_level, sampled_layer,
		            static_cast<unsigned long long>(ps4_addr),
		            ps4_known ? 1u : 0u, ps4_level, ps4_layer,
		            static_cast<unsigned long long>(ps5_addr),
		            ps5_known ? 1u : 0u, ps5_level, ps5_layer, reg,
		            static_cast<unsigned long long>(
		                wit.last_icon_seq != 0 && seq >= wit.last_icon_seq
		                    ? seq - wit.last_icon_seq
		                    : 0));
		std::fflush(stdout);
	}
	if ((icon || text) && wit.OfferState(episode)) {
		const auto& regs = buffer.GetRegisters();
		const auto& mc   = regs.GetModeControl();
		const auto& cc   = regs.GetColorControl();
		const auto& dc   = regs.GetDepthControl();
		const auto& bc   = regs.GetBlendControl(rt0.target_slot);
		const auto& svp  = regs.GetScreenViewport();
		const auto& vp   = svp.viewports[0];
		const auto  sc   = calc_final_scissor(svp, regs.GetScanModeControl(),
		                                      ext, 0);
		const auto& depth = *state.depth;
		uint32_t s4_w = 0, s4_h = 0, s4_fmt = 0, s4_layer = 0;
		uint32_t s5_w = 0, s5_h = 0, s5_fmt = 0, s5_layer = 0;
		uint64_t s4_addr = 0, s5_addr = 0;
		if (pixel != nullptr) {
			const auto tex = [&](size_t slot, uint64_t& addr, uint32_t& w,
			                     uint32_t& h, uint32_t& fmt,
			                     uint32_t& layer) {
				if (slot < pixel->images.size() &&
				    pixel->images[slot].image_id) {
					const auto& info = pixel->images[slot].desc.info;
					addr  = info.data.address;
					w     = info.extent.width;
					h     = info.extent.height;
					fmt   = static_cast<uint32_t>(info.guest_format);
					layer = pixel->images[slot].desc.view_info.base_layer;
				}
			};
			tex(4, s4_addr, s4_w, s4_h, s4_fmt, s4_layer);
			tex(5, s5_addr, s5_w, s5_h, s5_fmt, s5_layer);
		}
		std::printf(
		    "NHL27MAGENTA witness-state seq=%llu kind=%s episode=%llu "
		    "tick=%llu mode=%u prim=%u index=%u instances=%u "
		    "first_instance=%u vertex_offset=%d first_vertex=%u "
		    "indexed=%u indirect=%u rt=0x%llx size=%llu %ux%u g%u p%u "
		    "samples=%u slot=%u guest_mip=%u guest_layer=%u "
		    "view_level=%u view_layer=%u view_levels=%u "
		    "view_layers=%u image=%u:%u rt_mask=0x%x shader_mask=0x%x "
		    "cc_mode=%u cc_op=%u out_mode=%u blend=%u src=%u dst=%u "
		    "comb=%u sep_alpha=%u viewport=%.2f,%.2f,%.2f,%.2f "
		    "zoff=%.4f zscale=%.4f screen_scissor=%d,%d,%d,%d "
		    "scissor=%d,%d,%d,%d clip_disable=%u dx_clip=%u "
		    "cull_front=%u cull_back=%u face=%u polymode=%u/%u "
		    "provoking_last=%u z_enable=%u z_write=%u zfunc=%u "
		    "stencil_enable=%u stencil_func=%u/%u depth_test=%u "
		    "depth_write=%u depth_compare=%u stencil_test=%u "
		    "depth_clear=%u stencil_clear=%u depth_rt=0x%llx:%ux%u "
		    "s4=0x%llx:%ux%u/g%u/layer%u s5=0x%llx:%ux%u/g%u/layer%u\n",
		    static_cast<unsigned long long>(seq), kind_name,
		    static_cast<unsigned long long>(episode),
		    static_cast<unsigned long long>(tick), cfg.mode,
		    static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType()),
		    draw.index_count, draw.instance_count, draw.first_instance,
		    emit.vertex_offset, emit.first_vertex,
		    draw.IsIndexed() ? 1u : 0u,
		    emit.indirect_stage != nullptr ? 1u : 0u,
		    static_cast<unsigned long long>(rt_addr),
		    static_cast<unsigned long long>(rt0.desc.info.data.size),
		    ext.width, ext.height,
		    static_cast<uint32_t>(rt0.desc.info.guest_format),
		    static_cast<uint32_t>(rt0.desc.info.pixel_format),
		    rt0.desc.info.samples, rt0.target_slot, rt0.guest_mip_level,
		    rt0.guest_array_layer, rt0.desc.view_info.base_level,
		    rt0.desc.view_info.base_layer, rt0.desc.view_info.level_count,
		    rt0.desc.view_info.layer_count, rt0.image_id.index,
		    rt0.image_id.generation, regs.GetRenderTargetMask(),
		    regs.GetShaderRegisters().m_cbShaderMask, cc.mode, cc.op,
		    state.ps_input_info.target_output_mode[rt0.target_slot],
		    bc.enable ? 1u : 0u, bc.color_srcblend, bc.color_destblend,
		    bc.color_comb_fcn, bc.separate_alpha_blend ? 1u : 0u,
		    vp.xoffset - vp.xscale, vp.yoffset - vp.yscale,
		    vp.xscale * 2.0f, vp.yscale * 2.0f, vp.zoffset, vp.zscale,
		    svp.screen_scissor_left, svp.screen_scissor_top,
		    svp.screen_scissor_right, svp.screen_scissor_bottom, sc.left,
		    sc.top, sc.right, sc.bottom,
		    regs.GetClipControl().clip_disable ? 1u : 0u,
		    regs.GetClipControl().dx_clip_space ? 1u : 0u,
		    mc.cull_front ? 1u : 0u, mc.cull_back ? 1u : 0u,
		    static_cast<uint32_t>(mc.face),
		    static_cast<uint32_t>(mc.polymode_front_ptype),
		    static_cast<uint32_t>(mc.polymode_back_ptype),
		    mc.provoking_vtx_last ? 1u : 0u, dc.z_enable ? 1u : 0u,
		    dc.z_write_enable ? 1u : 0u, static_cast<uint32_t>(dc.zfunc),
		    dc.stencil_enable ? 1u : 0u,
		    static_cast<uint32_t>(dc.stencilfunc),
		    static_cast<uint32_t>(dc.stencilfunc_bf),
		    depth.depth_test_enable ? 1u : 0u,
		    depth.depth_write_enable ? 1u : 0u,
		    static_cast<uint32_t>(depth.depth_compare_op),
		    depth.stencil_test_enable ? 1u : 0u,
		    depth.depth_clear_enable ? 1u : 0u,
		    depth.stencil_clear_enable ? 1u : 0u,
		    static_cast<unsigned long long>(
		        depth.desc.info.data.address),
		    depth.desc.info.extent.width, depth.desc.info.extent.height,
		    static_cast<unsigned long long>(s4_addr), s4_w, s4_h, s4_fmt,
		    s4_layer, static_cast<unsigned long long>(s5_addr), s5_w,
		    s5_h, s5_fmt, s5_layer);
		std::fflush(stdout);
		// Vertex/index witness: guest bytes only, bounded.
		const auto& vs_info = state.vertex_info[0];
		const uint64_t vs_hash =
		    vs_info.stage ? vs_info.stage.program->shader_hash : 0;
		uint32_t idx_values[16] = {};
		uint32_t idx_shown      = 0;
		bool     idx_ok         = false;
		if (index_source.address != 0 &&
		    index_source.guest_element_size != 0) {
			uint8_t bytes[64] = {};
			const uint64_t want = std::min<uint64_t>(
			    static_cast<uint64_t>(draw.index_count) *
			        index_source.guest_element_size,
			    sizeof(bytes));
			idx_ok = LibKernel::Memory::TryReadBacking(
			    index_source.address, bytes, want);
			if (idx_ok) {
				const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(
				    draw.index_count, 16));
				for (uint32_t i = 0; i < n; i++) {
					uint32_t v = 0;
					for (uint32_t b = 0;
					     b < index_source.guest_element_size && b < 4;
					     b++) {
						v |= static_cast<uint32_t>(
						         bytes[i * index_source.guest_element_size + b])
						     << (8u * b);
					}
					idx_values[idx_shown++] = v;
				}
			}
		}
		if (!idx_ok) {
			++wit.read_fail;
		}
		uint64_t vb_hash = 0;
		bool     vb_ok   = false;
		// #331 (Claude Dec25): hash the vertices this draw actually
		// fetches -- vertex_offset records into buffer 0 -- not
		// always offset 0 (rows sharing one buffer hashed alike).
		uint64_t vb_offset = 0;
		if (vs_info.buffers_num > 0 && vs_info.buffers[0].addr != 0) {
			if (emit.vertex_offset > 0) {
				vb_offset = static_cast<uint64_t>(emit.vertex_offset) *
			            vs_info.buffers[0].stride;
			}
			uint8_t bytes[256] = {};
			vb_ok = LibKernel::Memory::TryReadBacking(
			    vs_info.buffers[0].addr + vb_offset, bytes, sizeof(bytes));
			if (vb_ok) {
				vb_hash = Exp::MagentaBytesHash(bytes, sizeof(bytes));
			}
		}
		if (!vb_ok) {
			++wit.read_fail;
		}
		char vb_list[256] = {};
		size_t vb_len     = 0;
		for (int i = 0; i < vs_info.buffers_num && i < 4; i++) {
			const auto& b = vs_info.buffers[i];
			const int   n = std::snprintf(
			    vb_list + vb_len, sizeof(vb_list) - vb_len,
			    "%s%llx:stride%u:rec%u:fetch%u", i == 0 ? "" : ",",
			    static_cast<unsigned long long>(b.addr), b.stride,
			    b.num_records, b.fetch_index);
			if (n <= 0) {
				break;
			}
			vb_len += static_cast<size_t>(n);
			if (vb_len >= sizeof(vb_list)) {
				break;
			}
		}
		std::printf(
		    "NHL27MAGENTA witness-vertex seq=%llu kind=%s vs=0x%016llx "
		    "buffers=%d resources=%d vb=%s vb_offset=%llu vb_hash=0x%016llx vb_ok=%u "
		    "index_addr=0x%llx index_size=%llu elem=%u idx_ok=%u "
		    "idx_distinct=%u idx=%u,%u,%u,%u,%u,%u read_fail=%llu\n",
		    static_cast<unsigned long long>(seq), kind_name,
		    static_cast<unsigned long long>(vs_hash), vs_info.buffers_num,
		    vs_info.resources_num, vb_list,
		    static_cast<unsigned long long>(vb_offset),
		    static_cast<unsigned long long>(vb_hash), vb_ok ? 1u : 0u,
		    static_cast<unsigned long long>(index_source.address),
		    static_cast<unsigned long long>(index_source.size),
		    index_source.guest_element_size, idx_ok ? 1u : 0u,
		    Exp::MagentaDistinctCount(idx_values, idx_shown),
		    idx_values[0], idx_values[1], idx_values[2], idx_values[3],
		    idx_values[4], idx_values[5],
		    static_cast<unsigned long long>(wit.read_fail));
		std::fflush(stdout);
	}
	if (wit.SummaryDue(now_ms)) {
		std::printf("NHL27MAGENTA witness-summary seq=%llu icon=%llu "
		            "text=%llu strip=%llu composite=%llu read_fail=%llu "
		            "suppressed=%llu strips=%u strip_overflow=%llu "
		            "strip_evict=%llu tick=%llu\n",
		            static_cast<unsigned long long>(wit.seq),
		            static_cast<unsigned long long>(wit.icon_total),
		            static_cast<unsigned long long>(wit.text_total),
		            static_cast<unsigned long long>(wit.strip_total),
		            static_cast<unsigned long long>(wit.composite_total),
		            static_cast<unsigned long long>(wit.read_fail),
		            static_cast<unsigned long long>(wit.suppressed),
		            Exp::MagentaStripCount(),
		            static_cast<unsigned long long>(
		                Exp::g_magenta_strip_overflow.load(
		                    std::memory_order_relaxed)),
		            static_cast<unsigned long long>(
		                Exp::g_magenta_strip_evict.load(
		                    std::memory_order_relaxed)),
		            static_cast<unsigned long long>(tick));
		std::fflush(stdout);
	}
}

// Geometry-selected frame witness (#334 outfix348): one full
// frame per board episode (GetFrameNum boundary, core state in
// experiments.h), EVERY draw into 832x112 / 1440x112 /
// 1440x1232 / 196x100 / screen RT, no dedup, cap 8000/frame.
// Compact records go to the own file partition
// KYTY_MAGENTA_FRAMEWITNESS_FILE (default
// nhl27-framewitness334.txt in cwd); stdout gets begin/end/
// summary only. Per draw: ordinal, lane, RT extent/addr/format,
// ps/vs, prim, index/instance/first/offset, viewport/scissor/
// blend/cull/write-mask (rt_mask & shader_mask), ALL ps_img +
// table_images bindings (addr/format/extent/layer/level + guest
// backing hash/z, <=16 KiB prefix as #333), vertex buffer
// descriptors + attribute sharps, raw index + vertex + constant
// (buffer_sources) bytes hex cap 4 KiB/buffer, VS/PS user SGPRs
// (user_data) + shader_data + push dwords hex. #336: board
// lanes also dump the raw guest PS descriptor table
// (ps_desc_hex[384] at ps user_data[0..1], desc_fail=1 on
// read failure); screen-lane draws were header+binds only
// (no raw idx/vb/cb hex -- they flooded the #335 byte cap).
// #340: screen lane (3) keeps raw idx/vb/cb hex + ps_desc
// exactly like board lanes (FrameWitnessWantBytes /
// FrameWitnessDescDump include lane 3; the vb/cb/idx/desc
// emission below is lane-agnostic once want_bytes is set);
// buffers <=16 KiB dump whole, larger keep a 4 KiB prefix,
// identical buffer sources dedup per draw (dup_of). A
// 384 MiB/capture byte cap bounds the file (bytes_skipped
// counted). NOT reachable in staged lineage, stated:
// guest compute dispatch, CP-predicated discards (counters stay
// hooked=0), indirect executed count (args addr logged), host
// image readback at draw time (cache-TU bind_tex readback is
// the strip/panel witness), Bc4 g175 host readback (block
// format; guest backing + hash dumped instead), flip-buffer
// registry (screen lane is extent-selected).
static bool FrameWitnessEnabled() {
	const auto& cfg = MagentaConfigOnce();
	return cfg.frame_witness != 0 && !cfg.parse_error;
}
static std::string FrameWitnessHex(const uint8_t* data, uint64_t size) {
	static constexpr char kHex[] = "0123456789abcdef";
	std::string           out;
	out.resize(static_cast<size_t>(size) * 2);
	for (uint64_t i = 0; i < size; i++) {
		out[static_cast<size_t>(i) * 2]     = kHex[data[i] >> 4u];
		out[static_cast<size_t>(i) * 2 + 1] = kHex[data[i] & 0xfu];
	}
	return out;
}
static std::string FrameWitnessGuestHex(uint64_t addr, uint64_t want,
                                        uint64_t cap_limit,
                                        uint64_t& got, bool& ok) {
	got = 0;
	ok  = false;
	if (addr == 0 || want == 0 || cap_limit == 0) {
		return {};
	}
	const uint64_t cap = want < cap_limit ? want : cap_limit;
	static thread_local uint8_t buf[16384];
	ok = LibKernel::Memory::TryReadBacking(addr, buf, cap);
	if (!ok) {
		return {};
	}
	got = cap;
	return FrameWitnessHex(buf, cap);
}
static std::string FrameWitnessDwords(const uint32_t* data, size_t count,
                                      size_t cap) {
	std::string out;
	char        tmp[16];
	const size_t n = count < cap ? count : cap;
	for (size_t i = 0; i < n; i++) {
		std::snprintf(tmp, sizeof(tmp), "%s%08x", i == 0 ? "" : ",",
		              data[i]);
		out += tmp;
	}
	return out;
}
static void FrameWitnessDraw(CommandBuffer& buffer,
                             const DrawCallInfo& draw,
                             const DrawEmitInfo& emit,
                             const DrawIndexBufferSource& index_source,
                             DrawRenderState& state,
                             const PreparedBindings* vertex0,
                             const PreparedBindings* pixel,
                             uint64_t tick,
                             const Common::Experiments::MagentaDrawState&
                                 draw_state) {
	namespace Exp = Common::Experiments;
	if (!FrameWitnessEnabled() || state.color_count == 0) {
		return;
	}
	const auto&    rt0  = state.colors[0];
	const auto     ext  = rt0.Extent();
	const int32_t  lane = Exp::FrameWitnessLane(ext.width, ext.height);
	uint64_t       episode   = 0;
	int64_t        accept_ms = -1;
	Exp::PanelTraceEpisodeSnapshot(episode, accept_ms);
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	const int64_t frame_num =
	    static_cast<int64_t>(buffer.GetContext().GetGpu().GetFrameNum());
	// Present marker: screen-lane draw sampling a panel/strip/
	// board-tex extent (the board composite reaching the screen;
	// 1024x512 is the panel:board surface board_composite
	// samples, #334 present_markers=0 without it).
	bool present_marker = false;
	if (lane == 3 && pixel != nullptr) {
		for (const auto& binding: pixel->images) {
			if (!binding.image_id) {
				continue;
			}
			const auto& info = binding.desc.info;
			if ((info.extent.width == 1440 &&
			     info.extent.height == 1232) ||
			    (info.extent.width == 832 &&
			     info.extent.height == 112) ||
			    (info.extent.width == 1024 &&
			     info.extent.height == 512)) {
				present_marker = true;
				break;
			}
		}
	}
	std::lock_guard lock {Exp::g_frame_witness_mutex};
	auto&           fw = Exp::g_frame_witness;
	bool            begin = false, record = false, end = false;
	bool            complete = false;
	uint32_t        ordinal  = 0;
	fw.Offer(episode, now_ms, frame_num, lane, present_marker, begin,
	         record, end, complete, ordinal);
	static std::FILE* dump_file = nullptr;
	static bool       dump_tried = false;
	if (begin) {
		if (!dump_tried) {
			dump_tried       = true;
			const char* path = std::getenv(
			    "KYTY_MAGENTA_FRAMEWITNESS_FILE");
			dump_file = std::fopen(
			    path != nullptr && path[0] != '\0'
			        ? path
			        : "nhl27-framewitness348.txt",
			    "a");
			if (dump_file == nullptr) {
				++fw.file_fail;
			}
		}
		std::printf(
		    "NHL27FRAMEWITNESS begin episode=%llu frame=%lld "
		    "tick=%llu attempt=%u captures_done=%u file_ok=%u\n",
		    static_cast<unsigned long long>(fw.episode),
		    static_cast<long long>(fw.capture_frame),
		    static_cast<unsigned long long>(tick),
		    fw.attempts, fw.captures_done,
		    dump_file != nullptr ? 1u : 0u);
		std::fflush(stdout);
		if (dump_file != nullptr) {
			std::fprintf(
			    dump_file,
			    "NHL27FRAMEWITNESS begin episode=%llu frame=%lld "
			    "tick=%llu attempt=%u captures_done=%u\n",
			    static_cast<unsigned long long>(fw.episode),
			    static_cast<long long>(fw.capture_frame),
			    static_cast<unsigned long long>(tick),
			    fw.attempts, fw.captures_done);
		}
	}
	if (record && dump_file != nullptr) {
		const uint64_t ps_hash =
		    state.ps_active && state.ps_input_info.stage
		        ? state.ps_input_info.stage.program->shader_hash
		        : 0;
		const auto&    vs_info = state.vertex_info[0];
		const uint64_t vs_hash =
		    vs_info.stage ? vs_info.stage.program->shader_hash : 0;
		const bool want_bytes = Exp::FrameWitnessWantBytes(lane);
		std::string binds;
		char        bbuf[320];
		const auto add_binding = [&](char kind, uint32_t slot,
		                             int64_t root,
		                             const TextureBinding* binding) {
			if (binding == nullptr || !binding->image_id) {
				std::snprintf(bbuf, sizeof(bbuf), "%s%c%u:null",
				              binds.empty() ? "" : " ", kind, slot);
				binds += bbuf;
				return;
			}
			const auto& info = binding->desc.info;
			static thread_local uint8_t hash_buf[16384];
			const uint64_t hash_bytes =
			    info.data.size < sizeof(hash_buf)
			        ? info.data.size
			        : sizeof(hash_buf);
			const bool hash_ok =
			    info.data.address != 0 && hash_bytes != 0 &&
			    LibKernel::Memory::TryReadBacking(
			        info.data.address, hash_buf, hash_bytes);
			bool           all_zero = false;
			const uint64_t hash =
			    hash_ok ? Exp::PanelCensusBytesHashZero(
			                  hash_buf, hash_bytes, all_zero)
			            : 0;
			const uint32_t z = !hash_ok || !all_zero ? 0u
			                   : info.data.size > hash_bytes ? 2u
			                                                 : 1u;
			std::snprintf(
			    bbuf, sizeof(bbuf),
			    "%s%c%ur%lld:0x%llx:g%u:%ux%u:L%u/l%u:sz%llu:"
			    "h%016llx:hok%u:z%u",
			    binds.empty() ? "" : " ", kind, slot,
			    static_cast<long long>(root),
			    static_cast<unsigned long long>(
			        info.data.address),
			    static_cast<uint32_t>(info.guest_format),
			    info.extent.width, info.extent.height,
			    binding->desc.view_info.base_layer,
			    binding->desc.view_info.base_level,
			    static_cast<unsigned long long>(info.data.size),
			    static_cast<unsigned long long>(hash),
			    hash_ok ? 1u : 0u, z);
			binds += bbuf;
		};
		if (pixel != nullptr) {
			for (size_t i = 0; i < pixel->images.size(); i++) {
				add_binding('i', static_cast<uint32_t>(i), -1,
				            &pixel->images[i]);
			}
			for (size_t k = 0; k < pixel->table_images.size();
			     k++) {
				add_binding(
				    't', static_cast<uint32_t>(k),
				    k < pixel->table_roots.size()
				        ? static_cast<int64_t>(
				              pixel->table_roots[k])
				        : -1,
				    &pixel->table_images[k]);
			}
		}
		std::string vb_desc;
		std::string vb_hex;
		const int   vb_num = std::clamp(
		    vs_info.buffers_num, 0,
		    ShaderVertexInputInfo::RES_MAX);
		for (int i = 0; i < vb_num; i++) {
			const auto& vb = vs_info.buffers[i];
			std::snprintf(bbuf, sizeof(bbuf),
			              "%svb%d=0x%llx:stride%u:rec%u:fetch%u",
			              vb_desc.empty() ? "" : " ", i,
			              static_cast<unsigned long long>(vb.addr),
			              vb.stride, vb.num_records, vb.fetch_index);
			vb_desc += bbuf;
			if (want_bytes && vb.addr != 0 && vb.stride != 0) {
				uint64_t got = 0;
				bool     ok  = false;
				const uint64_t want =
				    static_cast<uint64_t>(vb.stride) *
				    (vb.num_records != 0 ? vb.num_records : 1u);
				std::string hex = FrameWitnessGuestHex(
				    vb.addr, want,
				    Exp::FrameWitnessBufferHexCap(want), got, ok);
				if (!ok) {
					++fw.read_fail;
				}
				std::snprintf(bbuf, sizeof(bbuf),
				              " vb%d_hex[%llu]=%s", i,
				              static_cast<unsigned long long>(got),
				              hex.c_str());
				vb_hex += bbuf;
			}
		}
		std::string attr_desc;
		const int   attr_num = std::clamp(
		    vs_info.resources_num, 0,
		    ShaderVertexInputInfo::RES_MAX);
		for (int i = 0; i < attr_num && i < 16; i++) {
			const auto& r  = vs_info.resources[i];
			const auto& rd = vs_info.resources_dst[i];
			std::snprintf(
			    bbuf, sizeof(bbuf),
			    "%sattr%d=buf%d:base0x%llx:fmt%u:reg%d:nreg%d:"
			    "fetch%u:sharp%08x,%08x,%08x,%08x",
			    attr_desc.empty() ? "" : " ", i, rd.buffer_index,
			    static_cast<unsigned long long>(r.Base48()),
			    r.RawFormat(), rd.register_start,
			    rd.registers_num, rd.fetch_index, r.fields[0],
			    r.fields[1], r.fields[2], r.fields[3]);
			attr_desc += bbuf;
		}
		std::string cb_hex;
		// #336 per-draw dedup: identical buffer source (same
		// addr+size, e.g. cbp1 == cbv1) dumps hex once; repeats
		// emit a dup_of header only.
		uint64_t cb_seen_addr[16] {};
		uint64_t cb_seen_size[16] {};
		char     cb_seen_kind[16] {};
		uint32_t cb_seen_idx[16] {};
		int      cb_seen_num = 0;
		const auto  add_cb = [&](char kind,
		                         const PreparedBindings* stage) {
			if (stage == nullptr || !want_bytes) {
				return;
			}
			for (size_t i = 0;
			     i < stage->buffer_sources.size() && i < 8; i++) {
				const auto& src = stage->buffer_sources[i];
				if (src.address == 0 || src.size == 0) {
					continue;
				}
				bool dup = false;
				for (int s = 0; s < cb_seen_num; s++) {
					if (cb_seen_addr[s] == src.address &&
					    cb_seen_size[s] == src.size) {
						char dbuf[96];
						std::snprintf(
						    dbuf, sizeof(dbuf),
						    " cb%c%zu=0x%llx:sz%llu:dup_of=cb%c%u",
						    kind, i,
						    static_cast<unsigned long long>(
						        src.address),
						    static_cast<unsigned long long>(
						        src.size),
						    cb_seen_kind[s], cb_seen_idx[s]);
						cb_hex += dbuf;
						dup = true;
						break;
					}
				}
				if (dup) {
					continue;
				}
				if (cb_seen_num < 16) {
					cb_seen_addr[cb_seen_num] = src.address;
					cb_seen_size[cb_seen_num] = src.size;
					cb_seen_kind[cb_seen_num] = kind;
					cb_seen_idx[cb_seen_num] =
					    static_cast<uint32_t>(i);
					++cb_seen_num;
				}
				uint64_t    got = 0;
				bool        ok  = false;
				std::string hex = FrameWitnessGuestHex(
				    src.address, src.size,
				    Exp::FrameWitnessBufferHexCap(src.size), got,
				    ok);
				if (!ok) {
					++fw.read_fail;
				}
				char cbuf[64];
				std::snprintf(
				    cbuf, sizeof(cbuf),
				    " cb%c%zu=0x%llx:sz%llu:hex[%llu]=",
				    kind, i,
				    static_cast<unsigned long long>(
				        src.address),
				    static_cast<unsigned long long>(src.size),
				    static_cast<unsigned long long>(got));
				cb_hex += cbuf;
				cb_hex += hex;
			}
		};
		add_cb('v', vertex0);
		add_cb('p', pixel);
		std::string idx_hex;
		uint64_t    idx_got = 0;
		if (want_bytes && index_source.address != 0 &&
		    index_source.guest_element_size != 0) {
			bool ok = false;
			const uint64_t idx_want =
			    static_cast<uint64_t>(draw.index_count) *
			    index_source.guest_element_size;
			idx_hex = FrameWitnessGuestHex(
			    index_source.address, idx_want,
			    Exp::FrameWitnessBufferHexCap(idx_want), idx_got,
			    ok);
			if (!ok) {
				++fw.read_fail;
			}
		}
		std::string user_data, ps_user_data, shader_data,
		    ps_shader_data, push_data;
		if (vs_info.stage && vs_info.stage.resources) {
			const auto& ud = vs_info.stage.resources->user_data;
			user_data = FrameWitnessDwords(ud.data(), ud.size(),
			                               256);
		}
		uint32_t ps_ud_lo = 0, ps_ud_hi = 0;
		uint64_t ps_ud_count = 0;
		if (state.ps_input_info.stage &&
		    state.ps_input_info.stage.resources) {
			const auto& ud =
			    state.ps_input_info.stage.resources->user_data;
			ps_user_data =
			    FrameWitnessDwords(ud.data(), ud.size(), 256);
			ps_ud_count = ud.size();
			if (ud.size() >= 1) {
				ps_ud_lo = ud[0];
			}
			if (ud.size() >= 2) {
				ps_ud_hi = ud[1];
			}
		}
		// #336 raw guest PS descriptor table, #340 board +
		// screen lanes: user_data[0..1] is the s0/s1 table
		// pointer the PS S_LOADs T0..T5/buffer/samplers/const
		// from (ed2e layout; other PSes dumped raw).
		std::string ps_desc_field;
		if (Exp::FrameWitnessDescDump(lane)) {
			const uint64_t desc_addr = Exp::FrameWitnessDescAddr(
			    ps_ud_lo, ps_ud_hi, ps_ud_count);
			uint64_t    desc_got = 0;
			bool        desc_ok  = false;
			std::string desc_hex = FrameWitnessGuestHex(
			    desc_addr, Exp::kFrameWitnessDescBytes,
			    Exp::kFrameWitnessDescBytes, desc_got, desc_ok);
			const bool desc_good =
			    desc_ok && desc_got == Exp::kFrameWitnessDescBytes;
			fw.NoteDesc(desc_good);
			char dbuf[96];
			std::snprintf(
			    dbuf, sizeof(dbuf),
			    " ps_desc_addr=0x%llx ps_desc_hex[%llu]=",
			    static_cast<unsigned long long>(desc_addr),
			    static_cast<unsigned long long>(
			        desc_good ? desc_got : 0));
			ps_desc_field = dbuf;
			if (desc_good) {
				ps_desc_field += desc_hex;
			}
			std::snprintf(dbuf, sizeof(dbuf), " desc_fail=%u",
			              desc_good ? 0u : 1u);
			ps_desc_field += dbuf;
		}
		if (vertex0 != nullptr) {
			shader_data = FrameWitnessDwords(
			    vertex0->shader_data.data(),
			    vertex0->shader_data.size(), 256);
		}
		if (pixel != nullptr) {
			ps_shader_data = FrameWitnessDwords(
			    pixel->shader_data.data(),
			    pixel->shader_data.size(), 256);
			if (pixel->push_dwords_valid) {
				push_data = FrameWitnessDwords(
				    pixel->push_dwords.data(),
				    pixel->push_dwords.size(), 64);
			}
		}
		const uint64_t line_bytes =
		    1024 + binds.size() + vb_hex.size() + cb_hex.size() +
		    idx_hex.size() + user_data.size() +
		    ps_user_data.size() + shader_data.size() +
		    ps_shader_data.size() + push_data.size() +
		    ps_desc_field.size();
		if (!fw.NoteLine(line_bytes)) {
			// over byte cap: counted bytes_skipped, no line
		} else {
			std::fprintf(
			    dump_file,
			    "NHL27FRAMEWITNESS draw episode=%llu frame=%lld "
			    "ord=%u lane=%d tick=%llu ps=0x%016llx "
			    "vs=0x%016llx ps_active=%u prim=%u "
			    "rt=0x%llx:%ux%u:g%u rt_size=%llu slot=%u "
			    "guest_mip=%u guest_layer=%u view_level=%u "
			    "view_layer=%u colors=%u index=%u instances=%u "
			    "first_instance=%u vertex_offset=%d "
			    "first_vertex=%u indexed=%u indirect=%u "
			    "indirect_args=0x%llx viewport=%.2f,%.2f,%.2f,"
			    "%.2f scissor=%d,%d,%d,%d blend=%u src=%u "
			    "dst=%u comb=%u cull_front=%u cull_back=%u "
			    "rt_mask=0x%x shader_mask=0x%x "
			    "write_mask=0x%x present_marker=%u "
			    "binds=[%s] %s %s idx_addr=0x%llx elem=%u "
			    "idx_hex[%llu]=%s%s%s user_data=[%s] "
			    "ps_user_data=[%s] shader_data=[%s] "
			    "ps_shader_data=[%s] push=[%s]%s\n",
			    static_cast<unsigned long long>(fw.episode),
			    static_cast<long long>(frame_num),
			    ordinal, lane,
			    static_cast<unsigned long long>(tick),
			    static_cast<unsigned long long>(ps_hash),
			    static_cast<unsigned long long>(vs_hash),
			    state.ps_active ? 1u : 0u,
			    static_cast<uint32_t>(
			        buffer.GetUserConfig().GetPrimType()),
			    static_cast<unsigned long long>(
			        draw_state.rt_addr),
			    ext.width, ext.height, draw_state.rt_format,
			    static_cast<unsigned long long>(
			        draw_state.rt_size),
			    rt0.target_slot, rt0.guest_mip_level,
			    rt0.guest_array_layer,
			    rt0.desc.view_info.base_level,
			    rt0.desc.view_info.base_layer, state.color_count,
			    draw.index_count, draw.instance_count,
			    draw.first_instance, emit.vertex_offset,
			    emit.first_vertex, draw.IsIndexed() ? 1u : 0u,
			    emit.indirect_stage != nullptr ? 1u : 0u,
			    static_cast<unsigned long long>(
			        emit.indirect_stage != nullptr
			            ? emit.indirect_stage->args_addr
			            : 0),
			    draw_state.viewport_x, draw_state.viewport_y,
			    draw_state.viewport_w, draw_state.viewport_h,
			    draw_state.scissor_left, draw_state.scissor_top,
			    draw_state.scissor_right,
			    draw_state.scissor_bottom,
			    draw_state.blend_enable ? 1u : 0u,
			    draw_state.blend_src, draw_state.blend_dst,
			    draw_state.blend_comb,
			    draw_state.cull_front ? 1u : 0u,
			    draw_state.cull_back ? 1u : 0u,
			    draw_state.rt_mask, draw_state.shader_mask,
			    draw_state.rt_mask & draw_state.shader_mask,
			    present_marker ? 1u : 0u, binds.c_str(),
			    vb_desc.c_str(), attr_desc.c_str(),
			    static_cast<unsigned long long>(
			        index_source.address),
			    index_source.guest_element_size,
			    static_cast<unsigned long long>(idx_got),
			    idx_hex.c_str(), vb_hex.c_str(), cb_hex.c_str(),
			    user_data.c_str(), ps_user_data.c_str(),
			    shader_data.c_str(), ps_shader_data.c_str(),
			    push_data.c_str(), ps_desc_field.c_str());
		}
	} else if (record && dump_file == nullptr) {
		++fw.file_fail;
	}
	if (end) {
		std::printf(
		    "NHL27FRAMEWITNESS end episode=%llu frame=%lld "
		    "complete=%u draws=%u board=%llu screen=%llu "
		    "overflow=%llu bytes=%llu bytes_skipped=%llu "
		    "read_fail=%llu file_fail=%llu present_markers=%u "
		    "refused_lane=%llu,%llu,%llu,%llu,%llu,%llu "
		    "prepare_fail=%llu predicated_hooked=%u "
		    "compute_hooked=%u captures_done=%u attempts=%u "
		    "desc=%llu desc_fail=%llu\n",
		    static_cast<unsigned long long>(fw.episode),
		    static_cast<long long>(fw.capture_frame),
		    complete ? 1u : 0u, fw.ordinal,
		    static_cast<unsigned long long>(fw.board_draws),
		    static_cast<unsigned long long>(fw.screen_draws),
		    static_cast<unsigned long long>(fw.overflow),
		    static_cast<unsigned long long>(fw.bytes_written),
		    static_cast<unsigned long long>(fw.bytes_skipped),
		    static_cast<unsigned long long>(fw.read_fail),
		    static_cast<unsigned long long>(fw.file_fail),
		    static_cast<unsigned>(fw.present_markers),
		    static_cast<unsigned long long>(fw.refused_by_lane[0]),
		    static_cast<unsigned long long>(fw.refused_by_lane[1]),
		    static_cast<unsigned long long>(fw.refused_by_lane[2]),
		    static_cast<unsigned long long>(fw.refused_by_lane[3]),
		    static_cast<unsigned long long>(fw.refused_by_lane[4]),
		    static_cast<unsigned long long>(fw.refused_by_lane[5]),
		    static_cast<unsigned long long>(fw.prepare_fail),
		    fw.predicated_hooked, fw.compute_hooked,
		    fw.captures_done, fw.attempts,
		    static_cast<unsigned long long>(fw.desc_dumps),
		    static_cast<unsigned long long>(fw.desc_fail));
		std::fflush(stdout);
		if (dump_file != nullptr) {
			std::fprintf(
			    dump_file,
			    "NHL27FRAMEWITNESS end episode=%llu frame=%lld "
			    "complete=%u draws=%u board=%llu screen=%llu "
			    "overflow=%llu\n",
			    static_cast<unsigned long long>(fw.episode),
			    static_cast<long long>(fw.capture_frame),
			    complete ? 1u : 0u, fw.ordinal,
			    static_cast<unsigned long long>(fw.board_draws),
			    static_cast<unsigned long long>(fw.screen_draws),
			    static_cast<unsigned long long>(fw.overflow));
			std::fflush(dump_file);
		}
	}
	if (fw.SummaryDue(now_ms)) {
		std::printf(
		    "NHL27FRAMEWITNESS summary phase=%u episode=%llu "
		    "captures_done=%u attempts=%u draws=%u board=%llu "
		    "screen=%llu "
		    "overflow=%llu refused_lane=%llu,%llu,%llu,%llu,"
		    "%llu,%llu prepare_fail=%llu predicated_hooked=%u "
		    "compute_hooked=%u desc=%llu desc_fail=%llu "
		    "tick=%llu\n",
		    fw.phase,
		    static_cast<unsigned long long>(fw.episode),
		    fw.captures_done, fw.attempts, fw.ordinal,
		    static_cast<unsigned long long>(fw.board_draws),
		    static_cast<unsigned long long>(fw.screen_draws),
		    static_cast<unsigned long long>(fw.overflow),
		    static_cast<unsigned long long>(fw.refused_by_lane[0]),
		    static_cast<unsigned long long>(fw.refused_by_lane[1]),
		    static_cast<unsigned long long>(fw.refused_by_lane[2]),
		    static_cast<unsigned long long>(fw.refused_by_lane[3]),
		    static_cast<unsigned long long>(fw.refused_by_lane[4]),
		    static_cast<unsigned long long>(fw.refused_by_lane[5]),
		    static_cast<unsigned long long>(fw.prepare_fail),
		    fw.predicated_hooked, fw.compute_hooked,
		    static_cast<unsigned long long>(fw.desc_dumps),
		    static_cast<unsigned long long>(fw.desc_fail),
		    static_cast<unsigned long long>(tick));
		std::fflush(stdout);
	}
}

// Whole-session texture first-seen census (#341 outfix348):
// every prepared draw at the ExecutePreparedDraw hook, no
// lane/marker/episode trigger, vertex span + pixel bindings
// (images + table_images), each NEW key one line to
// KYTY_MAGENTA_TEXSEEN_FILE (default nhl27-texseen347.txt
// in cwd; arm sets D:\Downloads\captures\texseen347.txt).
// Stdout gets the config line + a 60 s summary only, so the
// 5000-lines/6min stdout gate is never in play; no hex.
// Core/key/window rules in experiments.h (TexSeenState).
// Reachable here: exactly the prepared vertex span
// (bindings.vertex[0..VertexStageCount)) + pixel when a PS
// is active. NOT reachable, stated: draws refused before
// ExecutePreparedDraw (prepare_fail, zero-count, predicated
// discards), the CopyDepthToColor / mesh-zero early
// returns above this hook, guest compute dispatch, pixel
// bindings of PS-less draws (none prepared), buffer-type
// descriptors (buffer_sources, not textures), and colour
// targets past slot 0 for the key RT extent (board refresh
// still checks every colour target). Unbound slots
// (image_id null) are skipped; bound addr=0 is logged and
// counted null_addr. One mutex lock per draw; hash lookup
// per binding, allocation only in the file line buffer.
static void TexSeenDraw(CommandBuffer& buffer,
                        DrawRenderState& state,
                        std::span<const PreparedBindings> vertex,
                        const PreparedBindings* pixel,
                        uint64_t tick) {
	namespace Exp = Common::Experiments;
	const auto& cfg = MagentaConfigOnce();
	if (cfg.tex_seen == 0 || cfg.parse_error) {
		return;
	}
	const uint64_t ps_hash =
	    state.ps_active && state.ps_input_info.stage
	        ? state.ps_input_info.stage.program->shader_hash
	        : 0;
	const auto&    vs_info = state.vertex_info[0];
	const uint64_t vs_hash =
	    vs_info.stage ? vs_info.stage.program->shader_hash : 0;
	const uint32_t rt_width =
	    state.color_count != 0 ? state.colors[0].Extent().width : 0;
	const uint32_t rt_height =
	    state.color_count != 0 ? state.colors[0].Extent().height : 0;
	bool board_rt = false;
	for (uint32_t i = 0; i < state.color_count; i++) {
		const auto ext = state.colors[i].Extent();
		board_rt = board_rt ||
		           Exp::TexSeenBoardRt(ext.width, ext.height);
	}
	bool present_marker = false;
	if (pixel != nullptr) {
		const auto marker = [&present_marker](
		                        const TextureBinding& binding) {
			if (binding.image_id) {
				const auto& info = binding.desc.info;
				present_marker = present_marker ||
				    Exp::TexSeenPresentMarkerTex(
				        info.extent.width, info.extent.height);
			}
		};
		for (const auto& binding: pixel->images) {
			marker(binding);
		}
		for (const auto& binding: pixel->table_images) {
			marker(binding);
		}
	}
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	const int64_t frame_num =
	    static_cast<int64_t>(buffer.GetContext().GetGpu().GetFrameNum());
	std::lock_guard lock {Exp::g_texseen_mutex};
	auto&           ts = Exp::g_texseen;
	++ts.draws;
	ts.NoteRefresh(now_ms, board_rt, present_marker);
	const bool    active        = ts.BoardActive(now_ms);
	const int64_t ms_since      = ts.MsSinceBoard(now_ms);
	static std::FILE* dump_file = nullptr;
	static bool       dump_tried = false;
	if (!dump_tried) {
		dump_tried       = true;
		const char* path = std::getenv("KYTY_MAGENTA_TEXSEEN_FILE");
		dump_file = std::fopen(
		    path != nullptr && path[0] != '\0'
		        ? path
		        : "nhl27-texseen347.txt",
		    "a");
		if (dump_file == nullptr) {
			++ts.file_fail;
		} else {
			std::fprintf(
			    dump_file,
			    "NHL27TEXSEEN begin cap=%u window_ms=%lld "
			    "tick=%llu frame=%lld\n",
			    Exp::TexSeenState::kKeyCap,
			    static_cast<long long>(
			        Exp::TexSeenState::kBoardWindowMs),
			    static_cast<unsigned long long>(tick),
			    static_cast<long long>(frame_num));
		}
	}
	uint32_t new_lines = 0;
	const auto offer_stage = [&](const PreparedBindings& bindings,
	                             uint32_t stage, uint32_t stage_idx) {
		const auto offer_lane = [&](uint32_t lane) {
			const auto& list =
			    lane == 0 ? bindings.images : bindings.table_images;
			for (size_t slot = 0; slot < list.size(); slot++) {
				const auto& binding = list[slot];
				if (!binding.image_id) {
					continue;
				}
				++ts.bindings;
				const auto& info = binding.desc.info;
				if (info.data.address == 0) {
					++ts.null_addr;
				}
				Exp::TexSeenKey key;
				key.addr         = info.data.address;
				key.ps_hash      = ps_hash;
				key.vs_hash      = vs_hash;
				key.fmt = static_cast<uint32_t>(info.guest_format);
				key.width        = info.extent.width;
				key.height       = info.extent.height;
				key.rt_width     = rt_width;
				key.rt_height    = rt_height;
				key.stage        = stage;
				key.lane         = lane;
				key.board_active = active;
				if (ts.Offer(key) != 1 || dump_file == nullptr) {
					continue;
				}
				const int64_t root =
				    lane == 1 && slot < bindings.table_roots.size()
				        ? static_cast<int64_t>(
				              bindings.table_roots[slot])
				        : -1;
				std::fprintf(
				    dump_file,
				    "NHL27TEXSEEN first seq=%u tick=%llu "
				    "frame=%lld stage=%c stage_idx=%u lane=%c "
				    "slot=%llu root=%lld addr=0x%llx fmt=g%u "
				    "size=%ux%u layer=%u level=%u tex_size=%llu "
				    "rt=%ux%u colors=%u ps=0x%016llx "
				    "vs=0x%016llx board_active=%u "
				    "ms_since_board=%lld board_rt=%u "
				    "present_marker=%u keys=%u overflow=%llu\n",
				    ts.key_count,
				    static_cast<unsigned long long>(tick),
				    static_cast<long long>(frame_num),
				    stage == 0 ? 'v' : 'p', stage_idx,
				    lane == 0 ? 'i' : 't',
				    static_cast<unsigned long long>(slot),
				    static_cast<long long>(root),
				    static_cast<unsigned long long>(key.addr),
				    key.fmt, key.width, key.height,
				    binding.desc.view_info.base_layer,
				    binding.desc.view_info.base_level,
				    static_cast<unsigned long long>(
				        info.data.size),
				    rt_width, rt_height, state.color_count,
				    static_cast<unsigned long long>(ps_hash),
				    static_cast<unsigned long long>(vs_hash),
				    active ? 1u : 0u,
				    static_cast<long long>(ms_since),
				    board_rt ? 1u : 0u,
				    present_marker ? 1u : 0u, ts.key_count,
				    static_cast<unsigned long long>(ts.overflow));
				++new_lines;
			}
		};
		offer_lane(0);
		offer_lane(1);
	};
	for (size_t i = 0; i < vertex.size(); i++) {
		offer_stage(vertex[i], 0, static_cast<uint32_t>(i));
	}
	if (pixel != nullptr) {
		offer_stage(*pixel, 1, 0);
	}
	if (new_lines != 0 && dump_file != nullptr) {
		std::fflush(dump_file);
	}
	if (ts.SummaryDue(now_ms)) {
		std::printf(
		    "NHL27TEXSEEN summary draws=%llu bindings=%llu "
		    "keys=%u board_active_keys=%u overflow=%llu "
		    "null_addr=%llu refresh_board=%llu "
		    "refresh_present=%llu file_ok=%u file_fail=%llu "
		    "tick=%llu frame=%lld\n",
		    static_cast<unsigned long long>(ts.draws),
		    static_cast<unsigned long long>(ts.bindings),
		    ts.key_count, ts.board_active_keys,
		    static_cast<unsigned long long>(ts.overflow),
		    static_cast<unsigned long long>(ts.null_addr),
		    static_cast<unsigned long long>(ts.refresh_board),
		    static_cast<unsigned long long>(ts.refresh_present),
		    dump_file != nullptr ? 1u : 0u,
		    static_cast<unsigned long long>(ts.file_fail),
		    static_cast<unsigned long long>(tick),
		    static_cast<long long>(frame_num));
		std::fflush(stdout);
		if (dump_file != nullptr) {
			std::fprintf(
			    dump_file,
			    "NHL27TEXSEEN summary draws=%llu bindings=%llu "
			    "keys=%u board_active_keys=%u overflow=%llu "
			    "null_addr=%llu refresh_board=%llu "
			    "refresh_present=%llu file_ok=%u file_fail=%llu "
			    "tick=%llu frame=%lld\n",
			    static_cast<unsigned long long>(ts.draws),
			    static_cast<unsigned long long>(ts.bindings),
			    ts.key_count, ts.board_active_keys,
			    static_cast<unsigned long long>(ts.overflow),
			    static_cast<unsigned long long>(ts.null_addr),
			    static_cast<unsigned long long>(ts.refresh_board),
			    static_cast<unsigned long long>(
			        ts.refresh_present),
			    dump_file != nullptr ? 1u : 0u,
			    static_cast<unsigned long long>(ts.file_fail),
			    static_cast<unsigned long long>(tick),
			    static_cast<long long>(frame_num));
			std::fflush(dump_file);
		}
	}
}

// Visible-board frame capture (#342 outfix348): on a new
// KYTY_MAGENTA_FRAMECAP_TRIGGER appearance (the harness
// LEADERS-F2 episode token file at arm), log EVERY prepared
// draw of the next 3 complete frames, no dedup, one line per
// draw to KYTY_MAGENTA_FRAMECAP_FILE (default
// nhl27-framecap348.txt in cwd; arm sets
// D:\\Downloads\\captures\\framecap348.txt and the trigger to
// D:\\Downloads\\captures\\episodedump303.trigger). Stdout gets
// the config line, one begin/end line per capture and a 60 s
// summary only; no hex. Core/trigger/cap rules in
// experiments.h (FrameCapState). Poll cadence: the trigger
// file is read at most once per frame (first prepared draw
// of a new frame number; one fopen + <=128-byte read + hash,
// ~60/s); idle per-draw cost is the config check, the frame
// number read and two atomic loads. While capturing, one
// mutex lock + one file line per draw (~21k draws over 3
// frames at the #341-measured rate). Reachable here: exactly
// the prepared vertex span (bindings.vertex[0..
// VertexStageCount)) + pixel when a PS is active, images +
// table_images (null slots shown, so slot layout is exact),
// every colour target with its per-slot blend control, the
// depth target + z/stencil state, viewport[0], final scissor
// (calc_final_scissor on colour target 0; screen scissor
// when colour_count=0), colour control, rt/shader masks and
// cull -- all read from buffer.GetRegisters() / state at
// this hook, only while capturing. NOT reachable, stated:
// draws refused before ExecutePreparedDraw (prepare_fail,
// zero-count, predicated discards), the CopyDepthToColor /
// mesh-zero early returns above this hook, guest compute
// dispatch, pixel bindings of PS-less draws (none prepared),
// buffer-type descriptors (buffer_sources, not textures),
// vertex positions/UVs (no guest buffer bytes are read),
// viewports/scissors past slot 0, and any draw in a frame
// the trigger missed because the board rotated away first
// (the panel-composite control in decode is the check).
// #343: PacketCapWindow mirrors the capture window into
// the packet disposition census on every call that reaches
// here; prepared packets are counted in the record branch
// (their framecap line is the record); PacketCapCaptureEnd
// prints the per-capture disposition ledger at end. UI-ps
// draws into board extents (UiCapWanted) append UiCapFields:
// vertex descriptors + attribute sharps, index bytes,
// gathered drawn-vertex records (distinct vids from the
// index buffer + vertex_offset, or sequential for
// non-indexed), VS/PS user_data, constant-buffer
// (buffer_sources) bytes and shader/push dwords -- all
// capped (1024 draws/capture, 16 KiB raw bytes/draw,
// overflow/truncation/read failures counted on the line).
// Guest bytes via TryReadBacking only (the framewitness
// precedent: raw guest buffer bytes ARE reachable at this
// hook; AcquireVertexBuffers merges descriptor ranges for
// the host bind, but the guest descriptor addr/stride/
// num_records in state.vertex_info[0] plus the index buffer
// name the drawn records exactly). Attribute base may
// offset inside a record; the whole record is dumped and
// the attr sharp/base is on the line. Indirect draws:
// executed count/indices unknown, descriptors + user_data
// only, ui_trunc bit0. Instances > 1: per-instance fetch
// is not gathered (instance_count is on the framecap line).
// Binding is not sampling: a descriptor the shader never
// reads still logs; ps/viewport/scissor/blend/order on the
// line is the discriminator.
static std::string UiCapFields(const DrawCallInfo& draw,
                               const DrawEmitInfo& emit,
                               const DrawIndexBufferSource& index_source,
                               DrawRenderState& state,
                               std::span<const PreparedBindings> vertex,
                               const PreparedBindings* pixel) {
	namespace Exp = Common::Experiments;
	auto& ui      = Exp::g_uicap;
	if (!ui.NoteDraw()) {
		return " uicap=0 ui_overflow=1";
	}
	uint64_t budget    = Exp::UiCapState::kRawBytesPerDraw;
	uint64_t raw_used  = 0;
	uint32_t read_fail = 0;
	uint32_t trunc     = 0;
	const auto& vs_info = state.vertex_info[0];
	char        buf[512];
	std::string out = " uicap=1 ui_vb=[";
	const int vb_num = std::clamp(vs_info.buffers_num, 0,
	                              ShaderVertexInputInfo::RES_MAX);
	for (int i = 0; i < vb_num; i++) {
		const auto& vb = vs_info.buffers[i];
		std::snprintf(buf, sizeof(buf),
		              "%svb%d=0x%llx:stride%u:rec%u:fetch%u:desc%llu",
		              i == 0 ? "" : " ", i,
		              static_cast<unsigned long long>(vb.addr), vb.stride,
		              vb.num_records, vb.fetch_index,
		              static_cast<unsigned long long>(
		                  static_cast<uint64_t>(vb.stride) *
		                  vb.num_records));
		out += buf;
	}
	out += "] ui_attr=[";
	const int attr_num = std::clamp(vs_info.resources_num, 0,
	                                ShaderVertexInputInfo::RES_MAX);
	for (int i = 0; i < attr_num && i < 16; i++) {
		const auto& r  = vs_info.resources[i];
		const auto& rd = vs_info.resources_dst[i];
		std::snprintf(buf, sizeof(buf),
		              "%sattr%d=buf%d:base0x%llx:fmt%u:reg%d:nreg%d:"
		              "fetch%u:sharp%08x,%08x,%08x,%08x",
		              i == 0 ? "" : " ", i, rd.buffer_index,
		              static_cast<unsigned long long>(r.Base48()),
		              r.RawFormat(), rd.register_start, rd.registers_num,
		              rd.fetch_index, r.fields[0], r.fields[1],
		              r.fields[2], r.fields[3]);
		out += buf;
	}
	out += "]";
	// Index bytes + drawn-vertex set.
	Exp::UiCapVertices verts;
	std::string        idx_hex;
	uint64_t           idx_got = 0;
	const bool         indirect = emit.indirect_stage != nullptr;
	if (indirect) {
		trunc |= 1u;
	} else if (draw.IsIndexed()) {
		const uint32_t elem = index_source.guest_element_size != 0
		                          ? index_source.guest_element_size
		                          : 2u;
		const uint32_t want_count =
		    draw.index_count < 4096u ? draw.index_count : 4096u;
		if (draw.index_count > want_count) {
			trunc |= 4u;
		}
		const uint64_t want =
		    static_cast<uint64_t>(want_count) *
		    (index_source.host_data != nullptr ? 2u : elem);
		const uint64_t cap =
		    std::min<uint64_t>({want, budget, 8192ull});
		static thread_local uint8_t idx_buf[8192];
		bool ok = false;
		if (cap != 0 && index_source.host_data != nullptr) {
			std::memcpy(idx_buf, index_source.host_data,
			            static_cast<size_t>(cap));
			ok = true;
		} else if (cap != 0 && index_source.address != 0) {
			ok = LibKernel::Memory::TryReadBacking(
			    index_source.address, idx_buf, cap);
		}
		if (ok) {
			idx_got = cap;
			idx_hex = FrameWitnessHex(idx_buf, cap);
			verts   = Exp::UiCapParseIndices(
                idx_buf, cap,
                index_source.host_data != nullptr ? 2u : elem,
                want_count, emit.vertex_offset);
		} else if (want != 0) {
			++read_fail;
			trunc |= 4u;
		}
		budget -= idx_got;
		raw_used += idx_got;
	} else {
		verts = Exp::UiCapSequentialVertices(emit.first_vertex,
		                                     draw.index_count);
	}
	if (verts.trunc) {
		trunc |= 4u;
	}
	std::snprintf(buf, sizeof(buf),
	              " ui_idx=0x%llx:elem%u:host%u:hex[%llu]=%s "
	              "ui_vids=%u ui_vid_min=%lld ui_vid_max=%lld "
	              "ui_restart=%u",
	              static_cast<unsigned long long>(index_source.address),
	              index_source.guest_element_size,
	              index_source.host_data != nullptr ? 1u : 0u,
	              static_cast<unsigned long long>(idx_got),
	              idx_hex.c_str(), verts.count,
	              static_cast<long long>(verts.min_vid),
	              static_cast<long long>(verts.max_vid), verts.restart);
	out += buf;
	// Gathered drawn-vertex records per buffer.
	uint32_t oob = 0;
	out += " ui_verts=[";
	for (int i = 0; i < vb_num; i++) {
		const auto& vb = vs_info.buffers[i];
		std::snprintf(buf, sizeof(buf), "%svb%d:", i == 0 ? "" : " ",
		              i);
		out += buf;
		if (vb.addr == 0) {
			out += "null";
			continue;
		}
		if (vb.stride == 0) {
			uint64_t    got = 0;
			bool        ok  = false;
			std::string hex = FrameWitnessGuestHex(
			    vb.addr, 256, std::min<uint64_t>(budget, 256), got, ok);
			if (!ok) {
				++read_fail;
			}
			budget -= got;
			raw_used += got;
			std::snprintf(buf, sizeof(buf), "const[%llu]=", 
			              static_cast<unsigned long long>(got));
			out += buf;
			out += hex;
			continue;
		}
		bool first = true;
		for (uint32_t v = 0; v < verts.count; v++) {
			const uint32_t vid = verts.vids[v];
			if (vb.num_records != 0 && vid >= vb.num_records) {
				++oob;
				trunc |= 16u;
				continue;
			}
			if (budget == 0) {
				trunc |= 2u;
				break;
			}
			const uint64_t cap = std::min<uint64_t>(
			    {static_cast<uint64_t>(vb.stride), budget, 8192ull});
			if (cap < vb.stride) {
				trunc |= 32u;
			}
			uint64_t    got = 0;
			bool        ok  = false;
			std::string hex = FrameWitnessGuestHex(
			    vb.addr + static_cast<uint64_t>(vid) * vb.stride,
			    vb.stride, cap, got, ok);
			if (!ok) {
				++read_fail;
				continue;
			}
			budget -= got;
			raw_used += got;
			std::snprintf(buf, sizeof(buf), "%sv%u=", first ? "" : ";",
			              vid);
			out += buf;
			out += hex;
			first = false;
		}
		if (first) {
			out += "none";
		}
	}
	out += "]";
	// VS/PS user_data dwords (shader constants / SGPRs).
	const auto add_user = [&](const char* name,
	                          const auto* resources) {
		const size_t count =
		    resources != nullptr ? resources->user_data.size() : 0;
		if (count > 64) {
			trunc |= 8u;
		}
		std::snprintf(buf, sizeof(buf), " %s_count=%llu %s=[%s]", name,
		              static_cast<unsigned long long>(count), name,
		              count != 0
		                  ? FrameWitnessDwords(
		                        resources->user_data.data(), count, 64)
		                        .c_str()
		                  : "");
		out += buf;
	};
	add_user("ui_user",
	         vs_info.stage ? vs_info.stage.resources : nullptr);
	add_user("ui_ps_user",
	         state.ps_input_info.stage
	             ? state.ps_input_info.stage.resources
	             : nullptr);
	// Constant buffers (buffer_sources), dedup per draw.
	out += " ui_cb=[";
	uint64_t seen_addr[16] {};
	uint64_t seen_size[16] {};
	char     seen_kind[16] {};
	uint32_t seen_idx[16] {};
	int      seen_num = 0;
	bool     cb_first = true;
	const auto add_cb = [&](char kind, const PreparedBindings* stage) {
		if (stage == nullptr) {
			return;
		}
		for (size_t i = 0; i < stage->buffer_sources.size() && i < 8;
		     i++) {
			const auto& src = stage->buffer_sources[i];
			if (src.address == 0 || src.size == 0) {
				continue;
			}
			bool dup = false;
			for (int s = 0; s < seen_num; s++) {
				if (seen_addr[s] == src.address &&
				    seen_size[s] == src.size) {
					std::snprintf(
					    buf, sizeof(buf),
					    "%scb%c%zu=0x%llx:sz%llu:dup_of=cb%c%u",
					    cb_first ? "" : ";", kind, i,
					    static_cast<unsigned long long>(src.address),
					    static_cast<unsigned long long>(src.size),
					    seen_kind[s], seen_idx[s]);
					out += buf;
					cb_first = false;
					dup      = true;
					break;
				}
			}
			if (dup) {
				continue;
			}
			if (seen_num < 16) {
				seen_addr[seen_num] = src.address;
				seen_size[seen_num] = src.size;
				seen_kind[seen_num] = kind;
				seen_idx[seen_num]  = static_cast<uint32_t>(i);
				++seen_num;
			}
			const uint64_t cap =
			    std::min<uint64_t>({src.size, budget, 2048ull});
			if (cap < src.size) {
				trunc |= 2u;
			}
			uint64_t    got = 0;
			bool        ok  = false;
			std::string hex =
			    FrameWitnessGuestHex(src.address, src.size, cap, got, ok);
			if (!ok && cap != 0) {
				++read_fail;
			}
			budget -= got;
			raw_used += got;
			std::snprintf(buf, sizeof(buf),
			              "%scb%c%zu=0x%llx:sz%llu:hex[%llu]=",
			              cb_first ? "" : ";", kind, i,
			              static_cast<unsigned long long>(src.address),
			              static_cast<unsigned long long>(src.size),
			              static_cast<unsigned long long>(got));
			out += buf;
			out += hex;
			cb_first = false;
		}
	};
	add_cb('v', vertex.empty() ? nullptr : &vertex[0]);
	add_cb('p', pixel);
	out += "]";
	const auto add_dwords = [&](const char* name, const auto* data,
	                            size_t cap) {
		const size_t count = data != nullptr ? data->size() : 0;
		if (count > cap) {
			trunc |= 8u;
		}
		std::snprintf(buf, sizeof(buf), " %s_count=%llu %s=[%s]", name,
		              static_cast<unsigned long long>(count), name,
		              count != 0
		                  ? FrameWitnessDwords(data->data(), count, cap)
		                        .c_str()
		                  : "");
		out += buf;
	};
	add_dwords("ui_shader",
	           vertex.empty() ? nullptr : &vertex[0].shader_data, 64);
	add_dwords("ui_ps_shader",
	           pixel != nullptr ? &pixel->shader_data : nullptr, 64);
	std::snprintf(buf, sizeof(buf), " ui_push=[%s]",
	              pixel != nullptr && pixel->push_dwords_valid
	                  ? FrameWitnessDwords(pixel->push_dwords.data(),
	                                       pixel->push_dwords.size(), 32)
	                        .c_str()
	                  : "");
	out += buf;
	std::snprintf(buf, sizeof(buf),
	              " ui_oob=%u ui_raw=%llu ui_read_fail=%u ui_trunc=%u",
	              oob, static_cast<unsigned long long>(raw_used),
	              read_fail, trunc);
	out += buf;
	ui.NoteBytes(raw_used, read_fail, trunc != 0);
	return out;
}
// #344 narrowed deep capture fields (see experiments.h
// DeepCapState), widened #345 to the logo-quad draws:
// appended after UiCapFields only for DeepCapWanted draws
// (UI-ps panel idx 6/24/30/42, strip idx
// 6/54/60/72/78/84/90/102). Guest
// reads are chunked at 8 KiB into the hex string --
// FrameWitnessGuestHex's 16 KiB thread_local buffer must
// never see a 43904 B cbv2 read. A source is either full
// hex, dup_of=<id> (hash-verified identical hex earlier in
// this capture), or header-only with a trunc bit; partial
// prefixes are never emitted, so decode completeness is
// exact. Descriptor tables: user_data[0..1] pointer per
// stage, 512 B full hex (raw guest descriptor dwords for
// all slots; PS layout per #336, VS dumped raw).
static std::string DeepCapGuestHex(uint64_t addr, uint64_t size,
                                   uint64_t& hash, bool& ok) {
	hash = Common::Experiments::kDeepCapHashSeed;
	ok   = false;
	if (addr == 0 || size == 0) {
		return {};
	}
	std::string out;
	out.resize(static_cast<size_t>(size) * 2);
	static constexpr char kHex[] = "0123456789abcdef";
	uint8_t               chunk[8192];
	uint64_t              done = 0;
	while (done < size) {
		const uint64_t want =
		    size - done < sizeof(chunk) ? size - done : sizeof(chunk);
		if (!LibKernel::Memory::TryReadBacking(addr + done, chunk,
		                                       want)) {
			return {};
		}
		hash = Common::Experiments::DeepCapHashBytes(chunk, want,
		                                             hash);
		for (uint64_t i = 0; i < want; i++) {
			out[static_cast<size_t>(done + i) * 2] =
			    kHex[chunk[i] >> 4u];
			out[static_cast<size_t>(done + i) * 2 + 1] =
			    kHex[chunk[i] & 0xfu];
		}
		done += want;
	}
	ok = true;
	return out;
}
static std::string DeepCapFields(const DrawCallInfo& draw,
                                 const DrawEmitInfo& emit,
                                 const DrawIndexBufferSource& index_source,
                                 DrawRenderState& state,
                                 std::span<const PreparedBindings> vertex,
                                 const PreparedBindings* pixel,
                                 uint32_t rt_w, uint32_t rt_h) {
	namespace Exp = Common::Experiments;
	auto& dc      = Exp::g_deepcap;
	if (!dc.NoteDraw()) {
		return " deepcap=0 dc_overflow=1";
	}
	uint64_t raw_used  = 0;
	uint64_t read_used = 0;
	uint32_t read_fail = 0;
	uint32_t trunc     = 0;
	char     buf[512];
	std::string out = " deepcap=1";
	std::snprintf(buf, sizeof(buf),
	              " dc_lane=%s dc_index=%u dc_voff=%d dc_fv=%u "
	              "dc_instances=%u dc_indirect=%u",
	              (rt_w == 832 && rt_h == 112) ? "strip" : "panel", draw.index_count,
	              emit.vertex_offset, emit.first_vertex,
	              draw.instance_count,
	              emit.indirect_stage != nullptr ? 1u : 0u);
	out += buf;
	if (emit.indirect_stage != nullptr) {
		trunc |= 1u;
	}
	// Index bytes + values explicit (elem/vertex_offset are
	// the vertex-pull identity: #343 elem=4, voff=0, values
	// (slot<<16)|corner).
	{
		const uint32_t elem =
		    index_source.host_data != nullptr
		        ? 2u
		        : (index_source.guest_element_size != 0
		               ? index_source.guest_element_size
		               : 0u);
		const uint32_t want_count =
		    draw.index_count < Exp::DeepCapState::kIndexCap
		        ? draw.index_count
		        : Exp::DeepCapState::kIndexCap;
		if (draw.index_count > want_count || elem == 0) {
			trunc |= 4u;
		}
		std::string idx_hex;
		std::string idx_vals;
		uint64_t    idx_got = 0;
		if (elem != 0 && want_count != 0 &&
		    emit.indirect_stage == nullptr) {
			const uint64_t want =
			    static_cast<uint64_t>(want_count) * elem;
			uint8_t idx_buf[Exp::DeepCapState::kIndexCap * 4];
			bool    ok = false;
			if (index_source.host_data != nullptr) {
				std::memcpy(idx_buf, index_source.host_data,
				            static_cast<size_t>(want));
				ok = true;
			} else if (index_source.address != 0) {
				ok = LibKernel::Memory::TryReadBacking(
				    index_source.address, idx_buf, want);
			}
			if (ok) {
				idx_got = want;
				idx_hex = FrameWitnessHex(idx_buf, want);
				for (uint32_t i = 0; i < want_count; i++) {
					uint32_t value = 0;
					for (uint32_t b = 0; b < elem; b++) {
						value |= static_cast<uint32_t>(
						             idx_buf[i * elem + b])
						         << (8u * b);
					}
					std::snprintf(buf, sizeof(buf), "%s%u",
					              i == 0 ? "" : ",", value);
					idx_vals += buf;
				}
			} else {
				++read_fail;
				trunc |= 4u;
			}
			read_used += idx_got;
			raw_used += idx_got;
		}
		std::snprintf(buf, sizeof(buf),
		              " dc_idx_addr=0x%llx dc_elem=%u dc_idx_host=%u "
		              "dc_idx_hex[%llu]=",
		              static_cast<unsigned long long>(
		                  index_source.address),
		              elem,
		              index_source.host_data != nullptr ? 1u : 0u,
		              static_cast<unsigned long long>(idx_got));
		out += buf;
		out += idx_hex;
		out += " dc_idx_vals=[";
		out += idx_vals;
		out += "]";
	}
	// Vertex descriptors explicit (zero = vertex pull proof);
	// gathered records only if buffers ever appear.
	const auto& vs_info = state.vertex_info[0];
	const int   vb_num  = std::clamp(vs_info.buffers_num, 0,
	                                 ShaderVertexInputInfo::RES_MAX);
	const int   attr_num = std::clamp(vs_info.resources_num, 0,
	                                  ShaderVertexInputInfo::RES_MAX);
	std::snprintf(buf, sizeof(buf), " dc_vb_num=%d dc_attr_num=%d dc_vb=[",
	              vb_num, attr_num);
	out += buf;
	for (int i = 0; i < vb_num; i++) {
		const auto& vb = vs_info.buffers[i];
		std::snprintf(buf, sizeof(buf),
		              "%svb%d=0x%llx:stride%u:rec%u:fetch%u",
		              i == 0 ? "" : " ", i,
		              static_cast<unsigned long long>(vb.addr), vb.stride,
		              vb.num_records, vb.fetch_index);
		out += buf;
	}
	out += "] dc_attr=[";
	for (int i = 0; i < attr_num && i < 16; i++) {
		const auto& r  = vs_info.resources[i];
		const auto& rd = vs_info.resources_dst[i];
		std::snprintf(buf, sizeof(buf),
		              "%sattr%d=buf%d:base0x%llx:fmt%u:reg%d:nreg%d:"
		              "fetch%u:sharp%08x,%08x,%08x,%08x",
		              i == 0 ? "" : " ", i, rd.buffer_index,
		              static_cast<unsigned long long>(r.Base48()),
		              r.RawFormat(), rd.register_start, rd.registers_num,
		              rd.fetch_index, r.fields[0], r.fields[1],
		              r.fields[2], r.fields[3]);
		out += buf;
	}
	if (attr_num > 16) {
		trunc |= 8u;
	}
	out += "]";
	uint64_t desc_p_addr = 0;
	// user_data + pointed descriptor table per stage.
	const auto add_stage_user = [&](const char* name,
	                                const auto* resources) {
		const size_t count =
		    resources != nullptr ? resources->user_data.size() : 0;
		if (count > Exp::DeepCapState::kUserCap) {
			trunc |= 8u;
		}
		std::snprintf(buf, sizeof(buf), " dc_user_%s_count=%llu dc_user_%s=[%s]",
		              name, static_cast<unsigned long long>(count), name,
		              count != 0
		                  ? FrameWitnessDwords(
		                        resources->user_data.data(), count,
		                        Exp::DeepCapState::kUserCap)
		                        .c_str()
		                  : "");
		out += buf;
		const uint64_t desc_addr = Exp::FrameWitnessDescAddr(
		    count >= 1 ? resources->user_data[0] : 0,
		    count >= 2 ? resources->user_data[1] : 0, count);
		if (name[0] == 'p' && name[1] == '\0') {
			desc_p_addr = desc_addr;
		}
		uint64_t    hash = 0;
		bool        ok   = false;
		std::string hex  = DeepCapGuestHex(
            desc_addr, Exp::DeepCapState::kDescBytes, hash, ok);
		if (!ok) {
			++read_fail;
			trunc |= 16u;
			hex.clear();
		} else {
			read_used += Exp::DeepCapState::kDescBytes;
			raw_used += Exp::DeepCapState::kDescBytes;
		}
		std::snprintf(buf, sizeof(buf),
		              " dc_desc_%s_addr=0x%llx dc_desc_%s_hash=0x%016llx "
		              "dc_desc_%s_hex[%llu]=",
		              name, static_cast<unsigned long long>(desc_addr),
		              name, static_cast<unsigned long long>(ok ? hash : 0),
		              name,
		              static_cast<unsigned long long>(
		                  ok ? Exp::DeepCapState::kDescBytes : 0));
		out += buf;
		out += hex;
	};
	for (size_t s = 0; s < state.vertex_info.size(); s++) {
		if (s != 0 && !state.vertex_info[s].stage) {
			continue;
		}
		char name[32];
		std::snprintf(name, sizeof(name), "v%zu", s);
		add_stage_user(name,
		               state.vertex_info[s].stage
		                   ? state.vertex_info[s].stage.resources
		                   : nullptr);
	}
	add_stage_user("p", state.ps_input_info.stage
	                        ? state.ps_input_info.stage.resources
	                        : nullptr);
	// #348: join exact PS descriptor slot addresses
	// against the builder-source last-write table.
	if (MagentaConfigOnce().bcap != 0) {
		BcapJoinSlots(desc_p_addr, rt_w, rt_h,
		              draw.index_count);
	}
	// Every buffer_source of every stage, full hex or
	// hash-verified dup_of; header-only + trunc otherwise.
	out += " dc_src=[";
	uint32_t src_null  = 0;
	bool     src_first = true;
	const auto add_sources = [&](const char* name,
	                             const PreparedBindings* stage) {
		if (stage == nullptr) {
			return;
		}
		for (size_t i = 0; i < stage->buffer_sources.size(); i++) {
			const auto& src = stage->buffer_sources[i];
			if (src.address == 0 || src.size == 0) {
				++src_null;
				continue;
			}
			if (src.size > Exp::DeepCapState::kSourceCap ||
			    raw_used + src.size >
			        Exp::DeepCapState::kRawPerDraw) {
				trunc |= 2u;
				std::snprintf(buf, sizeof(buf),
				              "%s%s.%zu=0x%llx:sz%llu:over_cap",
				              src_first ? "" : ";", name, i,
				              static_cast<unsigned long long>(
				                  src.address),
				              static_cast<unsigned long long>(src.size));
				out += buf;
				src_first = false;
				continue;
			}
			uint64_t    hash = 0;
			bool        ok   = false;
			std::string hex =
			    DeepCapGuestHex(src.address, src.size, hash, ok);
			if (!ok) {
				++read_fail;
				trunc |= 64u;
				std::snprintf(buf, sizeof(buf),
				              "%s%s.%zu=0x%llx:sz%llu:read_fail",
				              src_first ? "" : ";", name, i,
				              static_cast<unsigned long long>(
				                  src.address),
				              static_cast<unsigned long long>(src.size));
				out += buf;
				src_first = false;
				continue;
			}
			read_used += src.size;
			bool           dup = false;
			const uint32_t id =
			    dc.RegisterSource(src.address, src.size, hash, dup);
			if (id == 0) {
				trunc |= 32u;
			}
			if (dup) {
				std::snprintf(buf, sizeof(buf),
				              "%s%s.%zu=0x%llx:sz%llu:hash0x%016llx:"
				              "dup_of=%u",
				              src_first ? "" : ";", name, i,
				              static_cast<unsigned long long>(
				                  src.address),
				              static_cast<unsigned long long>(src.size),
				              static_cast<unsigned long long>(hash), id);
				out += buf;
			} else {
				raw_used += src.size;
				std::snprintf(buf, sizeof(buf),
				              "%s%s.%zu=0x%llx:sz%llu:hash0x%016llx:"
				              "id%u:hex[%llu]=",
				              src_first ? "" : ";", name, i,
				              static_cast<unsigned long long>(
				                  src.address),
				              static_cast<unsigned long long>(src.size),
				              static_cast<unsigned long long>(hash), id,
				              static_cast<unsigned long long>(src.size));
				out += buf;
				out += hex;
			}
			src_first = false;
		}
	};
	for (size_t s = 0; s < vertex.size(); s++) {
		char name[32];
		std::snprintf(name, sizeof(name), "v%zu", s);
		add_sources(name, &vertex[s]);
	}
	add_sources("p", pixel);
	out += "]";
	// Shader/push dwords full (cap counted).
	const auto add_dwords = [&](const char* name, const auto* data) {
		const size_t count = data != nullptr ? data->size() : 0;
		if (count > Exp::DeepCapState::kUserCap) {
			trunc |= 8u;
		}
		std::snprintf(buf, sizeof(buf), " %s_count=%llu %s=[%s]", name,
		              static_cast<unsigned long long>(count), name,
		              count != 0
		                  ? FrameWitnessDwords(
		                        data->data(), count,
		                        Exp::DeepCapState::kUserCap)
		                        .c_str()
		                  : "");
		out += buf;
	};
	for (size_t s = 0; s < vertex.size(); s++) {
		char name[48];
		std::snprintf(name, sizeof(name), "dc_shader_v%zu", s);
		add_dwords(name, &vertex[s].shader_data);
	}
	add_dwords("dc_shader_p",
	           pixel != nullptr ? &pixel->shader_data : nullptr);
	std::snprintf(buf, sizeof(buf), " dc_push=[%s]",
	              pixel != nullptr && pixel->push_dwords_valid
	                  ? FrameWitnessDwords(pixel->push_dwords.data(),
	                                       pixel->push_dwords.size(),
	                                       Exp::DeepCapState::kUserCap)
	                        .c_str()
	                  : "");
	out += buf;
	std::snprintf(buf, sizeof(buf),
	              " dc_src_null=%u dc_raw=%llu dc_read=%llu "
	              "dc_read_fail=%u dc_trunc=%u",
	              src_null, static_cast<unsigned long long>(raw_used),
	              static_cast<unsigned long long>(read_used), read_fail,
	              trunc);
	out += buf;
	dc.NoteBytes(raw_used, read_used, read_fail, trunc != 0);
	return out;
}
static void FrameCapDraw(CommandBuffer& buffer,
                         const DrawCallInfo& draw,
                         const DrawEmitInfo& emit,
                         const DrawIndexBufferSource& index_source,
                         DrawRenderState& state,
                         std::span<const PreparedBindings> vertex,
                         const PreparedBindings* pixel,
                         uint64_t tick) {
	namespace Exp = Common::Experiments;
	const auto& cfg = MagentaConfigOnce();
	if (cfg.frame_cap == 0 || cfg.parse_error) {
		return;
	}
	const int64_t frame_num =
	    static_cast<int64_t>(buffer.GetContext().GetGpu().GetFrameNum());
	static std::atomic<int64_t> last_frame {INT64_MIN};
	static std::atomic<bool>    active {false};
	if (!active.load(std::memory_order_relaxed) &&
	    frame_num == last_frame.load(std::memory_order_relaxed)) {
		return; // idle, same frame: already polled
	}
	std::lock_guard lock {Exp::g_framecap_mutex};
	auto&           fc = Exp::g_framecap;
	last_frame.store(frame_num, std::memory_order_relaxed);
	static std::FILE* dump_file   = nullptr;
	static bool       dump_tried  = false;
	static const char* trigger_path = [] {
		const char* p = std::getenv("KYTY_MAGENTA_FRAMECAP_TRIGGER");
		return p != nullptr && p[0] != '\0' ? p : nullptr;
	}();
	if (frame_num != fc.last_poll_frame) {
		bool     present = false;
		uint64_t hash    = 0xcbf29ce484222325ull;
		if (trigger_path != nullptr) {
			if (std::FILE* tf = std::fopen(trigger_path, "rb")) {
				present = true;
				char   buf[128];
				size_t n = std::fread(buf, 1, sizeof(buf), tf);
				for (size_t i = 0; i < n; i++) {
					hash ^= static_cast<uint8_t>(buf[i]);
					hash *= 0x100000001b3ull;
				}
				hash ^= n + 0x9e3779b97f4a7c15ull;
				std::fclose(tf);
			}
		}
		fc.NoteTrigger(present, hash, frame_num);
	}
	const int action = fc.NoteDrawFrame(frame_num);
	active.store(fc.pending || fc.capturing,
	             std::memory_order_relaxed);
	// #343: mirror the window into the packet census.
	PacketCapWindow(fc.pending, fc.capturing, fc.pending_frame,
	                fc.start_frame,
	                fc.pending ? fc.captures_started + 1
	                           : fc.capture_id);
	if ((action & Exp::FrameCapState::kBegin) != 0) {
		if (!dump_tried) {
			dump_tried       = true;
			const char* path = std::getenv(
			    "KYTY_MAGENTA_FRAMECAP_FILE");
			dump_file = std::fopen(
			    path != nullptr && path[0] != '\0'
			        ? path
			        : "nhl27-framecap348.txt",
			    "a");
			if (dump_file == nullptr) {
				++fc.file_fail;
			}
		}
		Common::Experiments::g_uicap.BeginCapture();
		Common::Experiments::g_deepcap.BeginCapture();
		std::printf(
		    "NHL27FRAMECAP begin capture=%u frame_start=%lld "
		    "frames=%lld tick=%llu trigger_hash=0x%016llx "
		    "polls=%llu file_ok=%u\n",
		    fc.capture_id, static_cast<long long>(fc.start_frame),
		    static_cast<long long>(Exp::FrameCapState::kFrames),
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(fc.last_trigger_hash),
		    static_cast<unsigned long long>(fc.polls),
		    dump_file != nullptr ? 1u : 0u);
		std::fflush(stdout);
		if (dump_file != nullptr) {
			std::fprintf(
			    dump_file,
			    "NHL27FRAMECAP begin capture=%u frame_start=%lld "
			    "frames=%lld tick=%llu trigger_hash=0x%016llx "
			    "polls=%llu\n",
			    fc.capture_id,
			    static_cast<long long>(fc.start_frame),
			    static_cast<long long>(Exp::FrameCapState::kFrames),
			    static_cast<unsigned long long>(tick),
			    static_cast<unsigned long long>(
			        fc.last_trigger_hash),
			    static_cast<unsigned long long>(fc.polls));
			std::fflush(dump_file);
		}
	}
	if ((action & Exp::FrameCapState::kRecord) != 0) {
		const uint64_t ps_hash =
		    state.ps_active && state.ps_input_info.stage
		        ? state.ps_input_info.stage.program->shader_hash
		        : 0;
		const auto&    vs_info = state.vertex_info[0];
		const uint64_t vs_hash =
		    vs_info.stage ? vs_info.stage.program->shader_hash : 0;
		// #343 packet disposition: prepared packet (counted;
		// this framecap line is its record).
		PacketCapNote(Common::Experiments::PacketPrepared, ps_hash,
		              vs_hash, draw.index_count, draw.instance_count,
		              tick, frame_num,
		              state.color_count != 0
		                  ? state.colors[0].desc.info.data.address
		                  : 0,
		              state.color_count != 0
		                  ? state.colors[0].Extent().width
		                  : 0,
		              state.color_count != 0
		                  ? state.colors[0].Extent().height
		                  : 0,
		              0);
		const auto& regs = buffer.GetRegisters();
		const auto& svp  = regs.GetScreenViewport();
		const auto& vp   = svp.viewports[0];
		int32_t sc_left = svp.screen_scissor_left;
		int32_t sc_top = svp.screen_scissor_top;
		int32_t sc_right = svp.screen_scissor_right;
		int32_t sc_bottom = svp.screen_scissor_bottom;
		if (state.color_count != 0) {
			const auto sc = calc_final_scissor(
			    svp, regs.GetScanModeControl(),
			    state.colors[0].Extent(), 0);
			sc_left   = sc.left;
			sc_top    = sc.top;
			sc_right  = sc.right;
			sc_bottom = sc.bottom;
		}
		const auto& cc = regs.GetColorControl();
		const auto& dc = regs.GetDepthControl();
		const auto& mc = regs.GetModeControl();
		std::string rts;
		char        rbuf[320];
		for (uint32_t i = 0; i < state.color_count; i++) {
			const auto& color = state.colors[i];
			const auto& info  = color.desc.info;
			const auto& bc = regs.GetBlendControl(color.target_slot);
			std::snprintf(
			    rbuf, sizeof(rbuf),
			    "%sslot%u:0x%llx:%ux%u:g%u:sz%llu:blend%u,%u,%u,%u,"
			    "%u,%u,%u,%u",
			    rts.empty() ? "" : " ", color.target_slot,
			    static_cast<unsigned long long>(info.data.address),
			    info.extent.width, info.extent.height,
			    static_cast<uint32_t>(info.guest_format),
			    static_cast<unsigned long long>(info.data.size),
			    bc.enable ? 1u : 0u, bc.color_srcblend,
			    bc.color_destblend, bc.color_comb_fcn,
			    bc.alpha_srcblend, bc.alpha_destblend,
			    bc.alpha_comb_fcn,
			    bc.separate_alpha_blend ? 1u : 0u);
			rts += rbuf;
		}
		std::string binds;
		char        bbuf[256];
		const auto add_stage = [&](const PreparedBindings& bindings,
		                           char stage, uint32_t stage_idx) {
			const auto add_lane = [&](uint32_t lane) {
				const auto& list = lane == 0
				                       ? bindings.images
				                       : bindings.table_images;
				for (size_t slot = 0; slot < list.size(); slot++) {
					const auto& binding = list[slot];
					const int64_t root =
					    lane == 1 &&
					            slot < bindings.table_roots.size()
					        ? static_cast<int64_t>(
					              bindings.table_roots[slot])
					        : -1;
					if (!binding.image_id) {
						std::snprintf(
						    bbuf, sizeof(bbuf), "%s%c%u%c%llur%lld:null",
						    binds.empty() ? "" : " ", stage,
						    stage_idx, lane == 0 ? 'i' : 't',
						    static_cast<unsigned long long>(slot),
						    static_cast<long long>(root));
						binds += bbuf;
						continue;
					}
					++fc.binds;
					const auto& info = binding.desc.info;
					std::snprintf(
					    bbuf, sizeof(bbuf),
					    "%s%c%u%c%llur%lld:0x%llx:g%u:%ux%u:L%u/l%u:"
					    "sz%llu",
					    binds.empty() ? "" : " ", stage, stage_idx,
					    lane == 0 ? 'i' : 't',
					    static_cast<unsigned long long>(slot),
					    static_cast<long long>(root),
					    static_cast<unsigned long long>(
					        info.data.address),
					    static_cast<uint32_t>(info.guest_format),
					    info.extent.width, info.extent.height,
					    binding.desc.view_info.base_layer,
					    binding.desc.view_info.base_level,
					    static_cast<unsigned long long>(
					        info.data.size));
					binds += bbuf;
				}
			};
			add_lane(0);
			add_lane(1);
		};
		for (size_t i = 0; i < vertex.size(); i++) {
			add_stage(vertex[i], 'v', static_cast<uint32_t>(i));
		}
		if (pixel != nullptr) {
			add_stage(*pixel, 'p', 0);
		}
		const auto& depth = *state.depth;
		char        header[1024];
		std::snprintf(
		    header, sizeof(header),
		    "NHL27FRAMECAP draw capture=%u frame=%lld ord=%llu "
		    "tick=%llu ps=0x%016llx vs=0x%016llx ps_active=%u "
		    "prim=%u index=%u instances=%u first_instance=%u "
		    "vertex_offset=%d first_vertex=%u indexed=%u "
		    "indirect=%u colors=%u rts=[%s] "
		    "depth=0x%llx:%ux%u:g%u viewport=%.2f,%.2f,%.2f,%.2f "
		    "scissor=%d,%d,%d,%d screen_scissor=%d,%d,%d,%d "
		    "cc=%u,%u rt_mask=0x%x shader_mask=0x%x cull=%u,%u "
		    "z=%u,%u,%u stencil=%u binds=[",
		    fc.capture_id, static_cast<long long>(frame_num),
		    static_cast<unsigned long long>(fc.draws_this),
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(ps_hash),
		    static_cast<unsigned long long>(vs_hash),
		    state.ps_active ? 1u : 0u,
		    static_cast<uint32_t>(
		        buffer.GetUserConfig().GetPrimType()),
		    draw.index_count, draw.instance_count,
		    draw.first_instance, emit.vertex_offset,
		    emit.first_vertex, draw.IsIndexed() ? 1u : 0u,
		    emit.indirect_stage != nullptr ? 1u : 0u,
		    state.color_count, rts.c_str(),
		    static_cast<unsigned long long>(
		        depth.desc.info.data.address),
		    depth.desc.info.extent.width,
		    depth.desc.info.extent.height,
		    static_cast<uint32_t>(depth.desc.info.guest_format),
		    vp.xoffset - vp.xscale, vp.yoffset - vp.yscale,
		    vp.xscale * 2.0f, vp.yscale * 2.0f, sc_left, sc_top,
		    sc_right, sc_bottom, svp.screen_scissor_left,
		    svp.screen_scissor_top, svp.screen_scissor_right,
		    svp.screen_scissor_bottom, cc.mode, cc.op,
		    regs.GetRenderTargetMask(),
		    regs.GetShaderRegisters().m_cbShaderMask,
		    mc.cull_front ? 1u : 0u, mc.cull_back ? 1u : 0u,
		    dc.z_enable ? 1u : 0u, dc.z_write_enable ? 1u : 0u,
		    static_cast<uint32_t>(dc.zfunc),
		    dc.stencil_enable ? 1u : 0u);
		std::string line = header;
		line += binds;
		line += "]";
		// #343 UI quad capture: only UI-ps draws into board
		// extents append descriptors/vertices/constants.
		if (state.color_count != 0 &&
		    Common::Experiments::UiCapWanted(
		        cfg, ps_hash, state.colors[0].Extent().width,
		        state.colors[0].Extent().height)) {
			line += UiCapFields(draw, emit, index_source, state,
			                    vertex, pixel);
		}
		// #344 narrowed deep capture: UI-ps idx6 strip/panel.
		if (state.color_count != 0 &&
		    Common::Experiments::DeepCapWanted(
		        cfg, ps_hash, state.colors[0].Extent().width,
		        state.colors[0].Extent().height, draw.index_count)) {
			line += DeepCapFields(draw, emit, index_source, state,
			                      vertex, pixel,
			                      state.colors[0].Extent().width,
			                      state.colors[0].Extent().height);
		}
		line += "\n";
		if (fc.NoteLine(line.size())) {
			if (dump_file != nullptr) {
				std::fwrite(line.data(), 1, line.size(), dump_file);
			} else {
				++fc.file_fail_draws;
			}
		}
	}
	if ((action & Exp::FrameCapState::kEnd) != 0) {
		std::printf(
		    "NHL27FRAMECAP end capture=%u frame_start=%lld "
		    "frame_end=%lld draws=%llu lines=%u bytes=%llu "
		    "overflow=%llu captures_done=%u file_ok=%u "
		    "file_fail=%llu\n",
		    fc.capture_id, static_cast<long long>(fc.start_frame),
		    static_cast<long long>(frame_num),
		    static_cast<unsigned long long>(fc.draws_this),
		    fc.lines_this,
		    static_cast<unsigned long long>(fc.bytes_this),
		    static_cast<unsigned long long>(fc.overflow_this),
		    fc.captures_done, dump_file != nullptr ? 1u : 0u,
		    static_cast<unsigned long long>(fc.file_fail));
		std::fflush(stdout);
		if (dump_file != nullptr) {
			std::fprintf(
			    dump_file,
			    "NHL27FRAMECAP end capture=%u frame_start=%lld "
			    "frame_end=%lld draws=%llu lines=%u bytes=%llu "
			    "overflow=%llu captures_done=%u file_fail=%llu\n",
			    fc.capture_id,
			    static_cast<long long>(fc.start_frame),
			    static_cast<long long>(frame_num),
			    static_cast<unsigned long long>(fc.draws_this),
			    fc.lines_this,
			    static_cast<unsigned long long>(fc.bytes_this),
			    static_cast<unsigned long long>(fc.overflow_this),
			    fc.captures_done,
			    static_cast<unsigned long long>(fc.file_fail));
			std::fflush(dump_file);
		}
	}
	if ((action & Exp::FrameCapState::kEnd) != 0) {
		// #343 per-capture disposition ledger.
		PacketCapCaptureEnd(fc.capture_id);
		if (cfg.tscan != 0) {
			TScanLaunch(fc.capture_id);
		}
	}
	const int64_t now_ms = static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
	if (fc.SummaryDue(now_ms)) {
		std::printf(
		    "NHL27FRAMECAP summary polls=%llu triggers=%llu "
		    "triggers_during=%llu refused_cap=%llu "
		    "captures_started=%u captures_done=%u draws=%llu "
		    "lines=%llu bytes=%llu overflow=%llu binds=%llu "
		    "file_ok=%u file_fail=%llu file_fail_draws=%llu "
		    "trigger_path_set=%u uicap_draws=%llu "
		    "uicap_overflow=%llu uicap_read_fail=%llu "
		    "deepcap_draws=%llu deepcap_overflow=%llu "
		    "deepcap_read_fail=%llu deepcap_trunc=%llu "
		    "deepcap_dedup=%llu tick=%llu frame=%lld\n",
		    static_cast<unsigned long long>(fc.polls),
		    static_cast<unsigned long long>(fc.triggers),
		    static_cast<unsigned long long>(fc.triggers_during),
		    static_cast<unsigned long long>(fc.refused_cap),
		    fc.captures_started, fc.captures_done,
		    static_cast<unsigned long long>(fc.draws_recorded),
		    static_cast<unsigned long long>(fc.lines),
		    static_cast<unsigned long long>(fc.bytes),
		    static_cast<unsigned long long>(fc.overflow),
		    static_cast<unsigned long long>(fc.binds),
		    dump_file != nullptr ? 1u : 0u,
		    static_cast<unsigned long long>(fc.file_fail),
		    static_cast<unsigned long long>(fc.file_fail_draws),
		    trigger_path != nullptr ? 1u : 0u,
		    static_cast<unsigned long long>(
		        Exp::g_uicap.draws),
		    static_cast<unsigned long long>(
		        Exp::g_uicap.overflow),
		    static_cast<unsigned long long>(
		        Exp::g_uicap.read_fail),
		    static_cast<unsigned long long>(Exp::g_deepcap.draws),
		    static_cast<unsigned long long>(
		        Exp::g_deepcap.overflow),
		    static_cast<unsigned long long>(
		        Exp::g_deepcap.read_fail),
		    static_cast<unsigned long long>(
		        Exp::g_deepcap.trunc_draws),
		    static_cast<unsigned long long>(
		        Exp::g_deepcap.dedup_hits),
		    static_cast<unsigned long long>(tick),
		    static_cast<long long>(frame_num));
		std::fflush(stdout);
	}
}

void RenderExecutor::ExecutePreparedDraw(uint64_t submit_id, CommandBuffer& buffer,
                                         const DrawCallInfo& draw, DrawRenderState& state,
                                         vk::PrimitiveTopology topology, const DrawEmitInfo& emit,
                                         const DrawIndexBufferSource& index_source,
	                                     bool primitive_restart_enable) {
	BufferCache::PerfTimerScope phase_timer(BufferCache::PerfTimer::DrawExecute);
	auto& ucfg = buffer.GetUserConfig();
	if (CopyDepthToColor(buffer, draw, emit, state)) {
		// #327 bypass census: this success never reaches
		// the outside census (early return).
		Out332Bypass(
		    0, m_context.GetCommandScheduler().CurrentTick(),
		    state.depth_info.desc.info.data.address,
		    state.depth_info.desc.info.extent.width,
		    state.depth_info.desc.info.extent.height,
		    static_cast<uint32_t>(
		        state.depth_info.desc.info.guest_format),
		    state.color_info[0].desc.info.data.address,
		    state.color_info[0].desc.info.extent.width,
		    state.color_info[0].desc.info.extent.height,
		    static_cast<uint32_t>(
		        state.color_info[0].desc.info.guest_format));
		// #332: depth-copy success never reaches the panel census.
		PanelCensusSkipLog(
		    "depth_copy",
		    state.ps_active && state.ps_input_info.stage
		        ? state.ps_input_info.stage.program->shader_hash
		        : 0,
		    state.vertex_info[0].stage
		        ? state.vertex_info[0].stage.program->shader_hash
		        : 0,
		    draw.index_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    state.color_info[0].desc.info.extent.width,
		    state.color_info[0].desc.info.extent.height,
		    state.color_info[0].desc.info.data.address);
		WriterCensusSimple(
		    Common::Experiments::WriterDepthCopy, 0,
		    state.ps_active && state.ps_input_info.stage
		        ? state.ps_input_info.stage.program->shader_hash
		        : 0,
		    state.vertex_info[0].stage
		        ? state.vertex_info[0].stage.program->shader_hash
		        : 0,
		    draw.index_count, draw.instance_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    state.color_info[0].desc.info.data.address,
		    state.color_info[0].desc.info.extent.width,
		    state.color_info[0].desc.info.extent.height,
		    static_cast<uint32_t>(
		        state.color_info[0].desc.info.guest_format),
		    state.color_info[0].desc.info.data.size,
		    state.depth_info.desc.info.data.address,
		    state.depth_info.desc.info.extent.width,
		    state.depth_info.desc.info.extent.height,
		    static_cast<uint32_t>(
		        state.depth_info.desc.info.guest_format),
		    state.depth_info.desc.info.data.size, 0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		return;
	}
	const auto vertex_stages =
	    std::span {state.vertex_info.data(), state.programs.VertexStageCount()};
	const bool mesh_active = state.vertex_info[0].stage.program->stage == ShaderType::Mesh;
	uint32_t   mesh_groups = 0;
	if (mesh_active) {
		const auto& mesh = state.vertex_info[0].mesh;
		EXIT_NOT_IMPLEMENTED(mesh.fast_launch && (draw.IsIndexed() || primitive_restart_enable));
		static std::atomic_bool restart_warned = false;
		if (primitive_restart_enable && !restart_warned.exchange(true, std::memory_order_relaxed)) {
			std::printf("Warning: primitive restart is not implemented for mesh shaders; "
			            "continuing draw (primitive=%u indexed=%u)\n",
			            static_cast<uint32_t>(ucfg.GetPrimType()), draw.IsIndexed());
		}
		if (mesh.primitives_per_group == 0) {
			EXIT("unsupported mesh draw: primitive=%u indexed=%u restart=%u\n",
			     static_cast<uint32_t>(ucfg.GetPrimType()), draw.IsIndexed(), primitive_restart_enable);
		}
		const auto primitives = mesh.InputPrimitiveCount(draw.index_count);
		if (primitives == 0 || draw.instance_count == 0) {
			// #332: mesh zero-primitive/instance drop.
			PanelCensusSkipLog(
			    "mesh_zero",
			    state.ps_active && state.ps_input_info.stage
			        ? state.ps_input_info.stage.program->shader_hash
			        : 0,
			    state.vertex_info[0].stage
			        ? state.vertex_info[0].stage.program->shader_hash
			        : 0,
			    draw.index_count,
			    m_context.GetCommandScheduler().CurrentTick(),
			    state.color_count != 0
			        ? state.colors[0].Extent().width
			        : 0,
			    state.color_count != 0
			        ? state.colors[0].Extent().height
			        : 0,
			    state.color_count != 0
			        ? state.colors[0].desc.info.data.address
			        : 0);
			WriterCensusRefused(
			    Common::Experiments::WriterRefusedMeshZero,
			    state.ps_active && state.ps_input_info.stage
			        ? state.ps_input_info.stage.program->shader_hash
			        : 0,
			    state.vertex_info[0].stage
			        ? state.vertex_info[0].stage.program->shader_hash
			        : 0,
			    draw.index_count, draw.instance_count,
			    m_context.GetCommandScheduler().CurrentTick(),
			    state.color_count != 0
			        ? state.colors[0].desc.info.data.address
			        : 0,
			    state.color_count != 0
			        ? state.colors[0].Extent().width
			        : 0,
			    state.color_count != 0
			        ? state.colors[0].Extent().height
			        : 0,
			    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
			return;
		}
		mesh_groups        = (primitives - 1u) / mesh.primitives_per_group + 1u;
		const auto& limits = m_context.GetGraphics().mesh_shader_properties;
		if (mesh_groups > limits.maxMeshWorkGroupCount[0] ||
		    draw.instance_count > limits.maxMeshWorkGroupCount[1] ||
		    static_cast<uint64_t>(mesh_groups) * draw.instance_count >
		        limits.maxMeshWorkGroupTotalCount) {
			EXIT("mesh draw exceeds host workgroup limits: %ux%u\n", mesh_groups,
			     draw.instance_count);
		}
	}

	if (mesh_active && draw.IsIndexed()) {
		FrameBreakdown::Timer buffers_timer(FrameBreakdown::g_counters.dp_buffers_ns);
		FrameBreakdown::Timer vertex_index_timer(FrameBreakdown::g_counters.dp_vertex_index_ns);
		// Register the original guest indices for shader reads; PrepareGraphicsBindings
		// synchronizes registered BDA ranges before any draw commands are committed.
		(void)m_context.GetBufferCache().FindBuffer(
		    index_source.address, static_cast<uint64_t>(draw.index_count) *
		                              index_source.guest_element_size);
	}
	LogDrawPhase(draw.Name(), "PrepareBindings");
	BufferCache::PerfTimerScope section(BufferCache::PerfTimer::DrawBindPrepare);
	auto&                            bindings = m_graphics_bindings;
	std::array<PreparedBindings*, 4> descriptor_stages {};
	uint32_t                         stage_count = 0;
	for (uint32_t i = 0; i < vertex_stages.size(); i++) {
		PrepareBindings(state.vertex_info[i].stage, bindings.vertex[i]);
		descriptor_stages[stage_count++] = &bindings.vertex[i];
	}
	if (state.ps_active) {
		if (!bindings.pixel) bindings.pixel.emplace();
		PrepareBindings(state.ps_input_info.stage, *bindings.pixel);
		descriptor_stages[stage_count++] = &*bindings.pixel;
	}
	const auto stages = std::span {descriptor_stages.data(), stage_count};
	if (emit.indirect_stage != nullptr && state.vertex_info[0].stage.program->info.native_draw &&
	    emit.indirect_stage->snapshot->HasDeviceAddress()) {
		const auto dword = state.vertex_info[0].stage.program->bindings.native_draw_dword;
		const auto address = emit.indirect_stage->snapshot->BufferDeviceAddress();
		bindings.vertex[0].shader_data[dword] = static_cast<uint32_t>(address);
		bindings.vertex[0].shader_data[dword + 1] = static_cast<uint32_t>(address >> 32u);
		bindings.vertex[0].shader_data[dword + 2] = emit.indirect_stage->stride;
	}
	// Discover indirect ranges before finalizing descriptors and vertex buffer handles.
	if (emit.indirect_stage != nullptr) {
		FrameBreakdown::Timer buffers_timer(FrameBreakdown::g_counters.dp_buffers_ns);
		FrameBreakdown::Timer indirect_timer(FrameBreakdown::g_counters.dp_indirect_ns);
		auto& source = *emit.indirect_stage;
		auto& cache = m_context.GetBufferCache();
		(void)cache.FindBuffer(source.args_addr, source.ArgsSize());
		if (source.count_addr != 0) (void)cache.FindBuffer(source.count_addr, sizeof(uint32_t));
	}
	section.Stop();
	BufferCache::PerfTimerScope resolve_section(BufferCache::PerfTimer::DrawBindResolve);
	PrepareGraphicsBindings(stages, std::span {state.colors, state.color_count});
	if (PanelTraceDrawWanted(std::span {state.colors, state.color_count},
	                         bindings.pixel ? &*bindings.pixel : nullptr)) {
		LogPanelTraceDraw(buffer, draw.index_count, draw.instance_count,
		                  bindings.pixel ? &*bindings.pixel : nullptr,
		                  std::span {state.colors, state.color_count},
		                  m_context.GetCommandScheduler().CurrentTick(),
		                  state.ps_active && state.ps_input_info.stage
		                      ? state.ps_input_info.stage.program->shader_hash
		                      : 0);
	}
	// #307 census runs beside, not inside, the wanted predicate: a crest
	// draw into the final RT binds no panel-family texture, so the
	// predicate above never fires for it. LogCompositeCensus gates
	// itself (probe bit, episode window, small-quad crest scan).
	LogCompositeCensus(draw.index_count, draw.instance_count,
	                   bindings.pixel ? &*bindings.pixel : nullptr,
	                   std::span {state.colors, state.color_count},
	                   m_context.GetCommandScheduler().CurrentTick(),
	                   state.ps_active && state.ps_input_info.stage
	                       ? state.ps_input_info.stage.program->shader_hash
	                       : 0);
	// #317 buffer census (control) + v0.0/v0.1/v0.2 content
	// witness, beside the two probes above: after
	// PrepareBindings + PrepareGraphicsBindings, before
	// AcquireVertexBuffers / PrepareIndexBuffer.
	// Predicate-first inside (pshash compare), bounded
	// lines by pure cap arithmetic.
	// #323 outside census first: every draw, counter-first,
	// split-lane dedup log + candidate witness in episode windows.
	LogOutFix332Outside(
	    buffer, draw, state,
	    std::span {bindings.vertex.data(), vertex_stages.size()},
	    bindings.pixel ? &*bindings.pixel : nullptr,
	    std::span {state.colors, state.color_count},
	    m_context.GetCommandScheduler().CurrentTick(),
	    state.ps_active && state.ps_input_info.stage
	        ? state.ps_input_info.stage.program->shader_hash
	        : 0);
	LogOutFix332(
	    buffer, draw, emit, index_source, primitive_restart_enable, state,
	    std::span {bindings.vertex.data(), vertex_stages.size()},
	    bindings.pixel ? &*bindings.pixel : nullptr,
	    std::span {state.colors, state.color_count}, mesh_active,
	    m_context.GetCommandScheduler().CurrentTick(),
	    state.ps_active && state.ps_input_info.stage
	        ? state.ps_input_info.stage.program->shader_hash
	        : 0);
	resolve_section.Stop();
	BufferCache::PerfTimerScope vertex_section(BufferCache::PerfTimer::DrawVertex);
	PreparedVertexBuffers vertex_bindings;
	PreparedIndexBuffer   index_binding;
	if (!mesh_active) {
		FrameBreakdown::Timer buffers_timer(FrameBreakdown::g_counters.dp_buffers_ns);
		FrameBreakdown::Timer vertex_index_timer(FrameBreakdown::g_counters.dp_vertex_index_ns);
		LogDrawPhase(draw.Name(), "PrepareVertexBuffers");
		vertex_bindings = AcquireVertexBuffers(buffer, state.vertex_info[0]);
		index_binding   = PrepareIndexBuffer(buffer, index_source);
	}
	// Upstream's DrawIndirectArgs records are never produced here: indirect draws take
	// emit.indirect_stage (NativeIndirectDraw).
	EXIT_IF(emit.indirect.address != 0);
	if (draw.IsIndexed()) {
		LogDrawPhase(draw.Name(), "CreatePipeline");
	}
	if (emit.indirect_stage != nullptr) {
		FrameBreakdown::Timer buffers_timer(FrameBreakdown::g_counters.dp_buffers_ns);
		FrameBreakdown::Timer indirect_timer(FrameBreakdown::g_counters.dp_indirect_ns);
		auto& source = *emit.indirect_stage;
		auto& cache = m_context.GetBufferCache();
		const auto [args, args_offset] = cache.ObtainBuffer(source.args_addr, source.ArgsSize(), false);
		Buffer* count = nullptr;
		uint64_t count_offset = 0;
		if (source.count_addr != 0) {
			const auto obtained = cache.ObtainBuffer(source.count_addr, sizeof(uint32_t), false);
			count = obtained.first;
			count_offset = obtained.second;
		}
		const auto vk_copy = buffer.Handle();
		buffer.EndRendering();
		vk::MemoryBarrier ready {};
		ready.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
		ready.dstAccessMask = vk::AccessFlagBits::eTransferRead;
		vk_copy.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                        vk::PipelineStageFlagBits::eTransfer, {}, 1, &ready, 0, nullptr, 0, nullptr);
		vk::BufferCopy copy {args_offset, 0, source.ArgsSize()};
		vk_copy.copyBuffer(args->Handle(), source.snapshot->Handle(), 1, &copy);
		if (count != nullptr) {
			copy = vk::BufferCopy {count_offset, source.ArgsSize(), sizeof(uint32_t)};
			vk_copy.copyBuffer(count->Handle(), source.snapshot->Handle(), 1, &copy);
		} else {
			vk_copy.updateBuffer(source.snapshot->Handle(), source.ArgsSize(), sizeof(uint32_t), &source.max_count);
		}
		if (source.indexed) {
			if (!m_native_indirect_prep) m_native_indirect_prep = std::make_shared<NativeIndirectPrep>(m_context.GetGraphics());
			m_native_indirect_prep->Record(buffer, source);
		}
		vk::MemoryBarrier copied {};
		copied.srcAccessMask = vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite;
		copied.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead | vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eShaderRead;
		vk_copy.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader,
		                        vk::PipelineStageFlagBits::eDrawIndirect | vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eVertexShader,
		                        {}, 1, &copied, 0, nullptr, 0, nullptr);
	}
	vertex_section.Stop();
	BufferCache::PerfTimerScope pipeline_section(BufferCache::PerfTimer::DrawPipeline);
	// Pipeline bucket: paused around CommitBindings (its own bucket) and stopped after the draw.
	std::optional<FrameBreakdown::Timer> pipeline_timer;
	pipeline_timer.emplace(FrameBreakdown::g_counters.dp_pipeline_ns);
	// #329 magenta: census + selector first (ps hash + RT extent +
	// index class + per-flip ordinal, ungated by default); the
	// pipeline flag is set only around this call, on this thread,
	// and always cleared. Pixel bindings are already prepared, so
	// the census can read s4/s5 extents on a first sight.
	uint64_t       magenta_ordinal = 0;
	// #331 g182-fire log state: registers read only when a
	// sample selector is active; #332 panel census reads the
	// same state for panel-RT draws; carried arms pass defaults.
	Common::Experiments::MagentaDrawState magenta_draw_state;
	{
		const auto& magenta_cfg = MagentaConfigOnce();
		if (state.color_count != 0 && !magenta_cfg.parse_error &&
		    ((magenta_cfg.mode != 0 &&
		      Common::Experiments::MagentaSampleActive(magenta_cfg)) ||
		     (magenta_cfg.panel_census != 0 &&
		      Common::Experiments::PanelCensusRtMatches(
		          state.colors[0].Extent().width,
		          state.colors[0].Extent().height)) ||
		     (magenta_cfg.writer_census != 0 &&
		      Common::Experiments::WriterExtentLane(
		          state.colors[0].Extent().width,
		          state.colors[0].Extent().height) >= 0) ||
		     (magenta_cfg.frame_witness != 0 &&
		      Common::Experiments::FrameWitnessLane(
		          state.colors[0].Extent().width,
		          state.colors[0].Extent().height) >= 0))) {
			const auto& regs = buffer.GetRegisters();
			const auto& svp  = regs.GetScreenViewport();
			const auto& vp   = svp.viewports[0];
			const auto  sc   = calc_final_scissor(
			    svp, regs.GetScanModeControl(), state.colors[0].Extent(),
			    0);
			const auto& bc =
			    regs.GetBlendControl(state.colors[0].target_slot);
			const auto& mc = regs.GetModeControl();
			magenta_draw_state.rt_addr =
			    state.colors[0].desc.info.data.address;
			magenta_draw_state.rt_size =
			    state.colors[0].desc.info.data.size;
			magenta_draw_state.rt_format = static_cast<uint32_t>(
			    state.colors[0].desc.info.guest_format);
			magenta_draw_state.viewport_x = vp.xoffset - vp.xscale;
			magenta_draw_state.viewport_y = vp.yoffset - vp.yscale;
			magenta_draw_state.viewport_w = vp.xscale * 2.0f;
			magenta_draw_state.viewport_h = vp.yscale * 2.0f;
			magenta_draw_state.scissor_left   = sc.left;
			magenta_draw_state.scissor_top    = sc.top;
			magenta_draw_state.scissor_right  = sc.right;
			magenta_draw_state.scissor_bottom = sc.bottom;
			magenta_draw_state.blend_enable   = bc.enable;
			magenta_draw_state.blend_src      = bc.color_srcblend;
			magenta_draw_state.blend_dst      = bc.color_destblend;
			magenta_draw_state.blend_comb     = bc.color_comb_fcn;
			magenta_draw_state.cull_front     = mc.cull_front;
			magenta_draw_state.cull_back      = mc.cull_back;
			magenta_draw_state.rt_mask =
			    regs.GetRenderTargetMask();
			magenta_draw_state.shader_mask =
			    regs.GetShaderRegisters().m_cbShaderMask;
		}
	}
	const uint32_t magenta_mode =
	    state.ps_active && state.ps_input_info.stage && state.color_count != 0
	        ? MagentaSelectDraw(state.ps_input_info.stage.program->shader_hash,
	                            state.colors[0].Extent().width,
	                            state.colors[0].Extent().height, draw.index_count,
	                            state.color_count,
	                            m_context.GetCommandScheduler().CurrentTick(),
	                            bindings.pixel ? &*bindings.pixel : nullptr,
	                            magenta_draw_state, magenta_ordinal,
	                            state.ps_input_info.stage.resources != nullptr &&
	                                    state.ps_input_info.stage.resources
	                                            ->user_data.size() >= 2
	                                ? Common::Experiments::FrameWitnessDescAddr(
	                                      state.ps_input_info.stage.resources
	                                          ->user_data[0],
	                                      state.ps_input_info.stage.resources
	                                          ->user_data[1],
	                                      state.ps_input_info.stage.resources
	                                          ->user_data.size())
	                                : 0)
	        : 0;
	// #337 plate substitution (from boot, panel PS + panel RT
	// only; self-gates on KYTY_MAGENTA_PLATESUB). #338 also
	// invalidates BufferCache (stale upload source) and the
	// cache TU force-uploads + host-readback-witnesses.
	if (state.ps_active && state.ps_input_info.stage &&
	    state.color_count != 0) {
		PlateSubDraw(state.ps_input_info.stage.program->shader_hash,
		             state.colors[0].Extent().width,
		             state.colors[0].Extent().height,
		             m_context.GetCommandScheduler().CurrentTick(),
		             bindings.pixel ? &*bindings.pixel : nullptr,
		             m_context.GetTextureCache(),
		             m_context.GetBufferCache());
	}
	// #339 passive slot census (self-gates on
	// KYTY_MAGENTA_IOCENSUS; PLATESUB stays off this run).
	if (state.ps_active && state.ps_input_info.stage &&
	    state.color_count != 0) {
		IoCensusSlotDraw(state.ps_input_info.stage.program->shader_hash,
		                 state.colors[0].Extent().width,
		                 state.colors[0].Extent().height,
		                 m_context.GetCommandScheduler().CurrentTick(),
		                 bindings.pixel ? &*bindings.pixel : nullptr);
	}
	// #332 widened panel census: any PS/VS, PS-less draws too
	// (pixel bindings only when a PS is active).
	if (state.color_count != 0) {
		PanelCensusDraw(
		    state.ps_active && state.ps_input_info.stage
		        ? state.ps_input_info.stage.program->shader_hash
		        : 0,
		    vertex_stages.empty() || !state.vertex_info[0].stage
		        ? 0
		        : state.vertex_info[0].stage.program->shader_hash,
		    state.ps_active, state.colors[0].Extent().width,
		    state.colors[0].Extent().height, draw.index_count,
		    draw.instance_count, state.color_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    state.ps_active && bindings.pixel ? &*bindings.pixel
		                                      : nullptr,
		    magenta_draw_state);
	}
	// #333 widened writer census: all four board extents.
	if (state.color_count != 0) {
		WriterCensusDraw(
		    state.ps_active && state.ps_input_info.stage
		        ? state.ps_input_info.stage.program->shader_hash
		        : 0,
		    vertex_stages.empty() || !state.vertex_info[0].stage
		        ? 0
		        : state.vertex_info[0].stage.program->shader_hash,
		    state.ps_active, state.colors[0].Extent().width,
		    state.colors[0].Extent().height, draw.index_count,
		    draw.instance_count, draw.first_instance,
		    emit.vertex_offset, emit.first_vertex, draw.IsIndexed(),
		    emit.indirect_stage != nullptr,
		    emit.indirect_stage != nullptr
		        ? emit.indirect_stage->args_addr
		        : 0,
		    emit.indirect_stage != nullptr
		        ? emit.indirect_stage->count_addr
		        : 0,
		    emit.indirect_stage != nullptr
		        ? emit.indirect_stage->stride
		        : 0,
		    emit.indirect_stage != nullptr
		        ? emit.indirect_stage->max_count
		        : 0,
		    emit.indirect_stage != nullptr &&
		        emit.indirect_stage->indexed,
		    state.color_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    state.ps_active && bindings.pixel ? &*bindings.pixel
		                                      : nullptr,
		    magenta_draw_state);
	}
	MagentaWitnessDraw(buffer, draw, emit, index_source, state,
	                   bindings.pixel ? &*bindings.pixel : nullptr,
	                   m_context.GetCommandScheduler().CurrentTick(),
	                   magenta_mode);
	// #334 geometry-selected frame witness (own file partition).
	if (state.color_count != 0) {
		FrameWitnessDraw(
		    buffer, draw, emit, index_source, state,
		    vertex_stages.empty() ? nullptr : &bindings.vertex[0],
		    state.ps_active && bindings.pixel ? &*bindings.pixel
		                                      : nullptr,
		    m_context.GetCommandScheduler().CurrentTick(),
		    magenta_draw_state);
	}
	// #341 whole-session texture first-seen census (own file
	// partition; self-gates on KYTY_MAGENTA_TEXSEEN). Every
	// prepared draw, colour count included at 0: no lane,
	// marker or episode trigger by design.
	TexSeenDraw(buffer, state,
	            std::span {bindings.vertex.data(),
	                       vertex_stages.size()},
	            state.ps_active && bindings.pixel ? &*bindings.pixel
	                                              : nullptr,
	            m_context.GetCommandScheduler().CurrentTick());
	// #343 visible-board frame capture (own file partition;
	// self-gates on KYTY_MAGENTA_FRAMECAP). Idle cost is a
	// config check + frame-number compare; the trigger file
	// is polled at most once per frame, and every prepared
	// draw of the 3 complete frames after a LEADERS-F2
	// trigger appearance is logged with no dedup.
	FrameCapDraw(buffer, draw, emit, index_source, state,
	             std::span {bindings.vertex.data(),
	                        vertex_stages.size()},
	             state.ps_active && bindings.pixel ? &*bindings.pixel
	                                               : nullptr,
	             m_context.GetCommandScheduler().CurrentTick());
	if (magenta_mode != 0) {
		Common::Experiments::MagentaSetPipeline(magenta_mode);
	}
	auto& pipeline = m_context.GetPipelineCache().GetGraphicsPipeline(
	    std::span {state.colors, state.color_count}, *state.depth, vertex_stages, buffer,
	    state.ps_active ? &state.ps_input_info : nullptr, topology, primitive_restart_enable,
	    state.programs);
	if (magenta_mode != 0) {
		Common::Experiments::MagentaSetPipeline(0);
	}
	pipeline_section.Stop();
	BufferCache::PerfTimerScope attachments_section(BufferCache::PerfTimer::DrawAttachments);
	vk::ImageAspectFlags feedback_aspects;
	FrameBreakdown::Timer targets_timer(FrameBreakdown::g_pl.targets_ns, FrameBreakdown::Verbose());
	const auto rendering =
	    AcquireRenderTargets(buffer, state.colors, state.color_count, *state.depth,
	                         feedback_aspects, stages);
	attachments_section.Stop();
	BufferCache::PerfTimerScope commit_section(BufferCache::PerfTimer::DrawCommit);
	targets_timer.Stop();

	// Resource preparation above may synchronously finish and restart the scheduler. From this
	// point onward, every operation targets the current command buffer and cannot touch guest
	// memory.
	auto vk_buffer = buffer.Handle();
	g_work_epoch.fetch_add(1, std::memory_order_relaxed);
	SetDrawDebugPhase(buffer, submit_id, draw, draw.IsIndexed() ? 0x100u : 0x200u);
	if (!mesh_active) {
		FrameBreakdown::Timer vcommit_timer(FrameBreakdown::g_pl.vcommit_ns, FrameBreakdown::Verbose());
		CommitVertexBuffers(vk_buffer, vertex_bindings);
	}
	if (state.ps_active && !draw.IsIndexed()) {
		SetDrawDebugPhase(buffer, submit_id, draw, 0x300u);
	}
	pipeline_timer.reset();
	{
		FrameBreakdown::Timer descriptors_timer(FrameBreakdown::g_counters.dp_descriptors_ns);
		CommitBindings(buffer, vk::PipelineBindPoint::eGraphics, pipeline, stages);
	}
	pipeline_timer.emplace(FrameBreakdown::g_counters.dp_pipeline_ns);
	std::optional<FrameBreakdown::Timer> vcommit2_timer;
	vcommit2_timer.emplace(FrameBreakdown::g_pl.vcommit_ns, FrameBreakdown::Verbose());
	if (mesh_active) {
		const uint32_t draw_data[] {
		    draw.index_count,
		    draw.IsIndexed() ? static_cast<uint32_t>(emit.vertex_offset) : emit.first_vertex,
		    emit.first_instance, index_source.guest_element_size,
		    static_cast<uint32_t>(index_source.address),
		    static_cast<uint32_t>(index_source.address >> 32u)};
		static_assert(std::size(draw_data) == ShaderRecompiler::IR::PushData::MeshDrawDwordCount);
		InvalidateRedundantBinds();
		vk_buffer.pushConstants(pipeline.pipeline_layout,
		                        vk::ShaderStageFlagBits::eMeshEXT |
		                            vk::ShaderStageFlagBits::eFragment,
		                        0, sizeof(draw_data), draw_data);
	} else {
		CommitIndexBuffer(vk_buffer, index_binding);
	}
	vcommit2_timer.reset();
	using ShaderRecompiler::IR::PushData;
	const auto draw_stages =
	    vk::ShaderStageFlagBits::eFragment |
	    (mesh_active ? vk::ShaderStageFlagBits::eMeshEXT : vk::ShaderStageFlagBits::eVertex);
	const auto draw_dwords =
	    PushData::GraphicsDrawDwords(mesh_active, state.ps_input_info.object_primitive_id);
	if (draw_dwords != 0) {
		std::array<uint32_t, PushData::MeshDrawDwordCount> draw_data {};
		if (mesh_active) {
			draw_data = {draw.index_count,
			             static_cast<uint32_t>(emit.vertex_offset),
			             emit.first_instance,
			             index_source.guest_element_size,
			             static_cast<uint32_t>(index_source.address),
			             static_cast<uint32_t>(index_source.address >> 32u)};
		} else {
			draw_data[0] = buffer.GetUserConfig().GetObjectId();
		}
		vk_buffer.pushConstants(pipeline.pipeline_layout, draw_stages, 0,
		                        draw_dwords * sizeof(uint32_t), draw_data.data());
	}
	if (const auto planes = vertex_stages.back().user_clip_planes; planes != 0) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, draw_stages,
		                        PushData::UserClipPlaneDword * sizeof(uint32_t),
		                        std::bit_width(planes) * 4u * sizeof(uint32_t),
		                        buffer.GetRegisters().GetUserClipPlanes().data());
	}


	// KYTY_PIPELINE_MEMO. The pipeline bound by this path is remembered together with the recording it was bound
	// in: (VkCommandBuffer, scheduler tick, graphics epoch). The tick advances on every submit, so a recycled
	// VkCommandBuffer handle never matches; every other graphics bind in the renderer (blit helper) bumps
	// g_graphics_pipeline_epoch. While the same pipeline is still the bound one, binding it again is a no-op.
	static GfxBindState gfx_bound;
	const bool pipeline_memo = Common::RuntimeFlags::Current().pipeline_memo;
	const uint64_t gfx_tick  = m_context.GetCommandScheduler().CurrentTick();
	const uint64_t gfx_epoch = g_graphics_pipeline_epoch.load(std::memory_order_relaxed);
	const bool same_bound = gfx_bound.cmd == vk_buffer.Key() && gfx_bound.tick == gfx_tick &&
	                        gfx_bound.epoch == gfx_epoch && gfx_bound.pipeline == pipeline.pipeline &&
	                        pipeline.pipeline != vk::Pipeline {};
	// The blit helper sets viewport and scissor directly and bumps the epoch; the tracked
	// dynamic state no longer mirrors the command buffer after it.
	const bool foreign_state = gfx_bound.epoch != gfx_epoch;
	gfx_bound.cmd      = vk_buffer.Key();
	gfx_bound.tick     = gfx_tick;
	gfx_bound.epoch    = gfx_epoch;
	gfx_bound.pipeline = pipeline.pipeline;
	if (same_bound) {
		FrameBreakdown::VAdd(FrameBreakdown::g_pl.bind_same);
	}

	{
		FrameBreakdown::Timer dyn_timer(FrameBreakdown::g_pl.dyn_ns, FrameBreakdown::Verbose());
		auto& dynamic_state = m_context.GetCommandScheduler().GetDynamicState();
		if (foreign_state) {
			dynamic_state.Invalidate();
		}
		UpdateGraphicsDynamicState(buffer, dynamic_state, vertex_stages.back(), *state.depth,
		                           rendering);
		dynamic_state.SetAttachmentFeedbackLoopAspects(feedback_aspects);
		dynamic_state.Commit(m_context.GetGraphics(), vk_buffer);
	}
	if (magenta_mode == 2) {
		// Magenta mode 2 (#328 walk variant, kept): depth/stencil/
		// scissor cannot kill the quad.
		// Guest state already reads ztest=0/stencil=false/scissor
		// full in the board dump, so this is the control arm: any
		// difference from mode 1 convicts host dynamic state.
		const auto ext = state.colors[0].Extent();
		const vk::Rect2D full {{0, 0}, {ext.width, ext.height}};
		vk_buffer.setDepthTestEnable(VK_FALSE);
		vk_buffer.setDepthWriteEnable(VK_FALSE);
		vk_buffer.setStencilTestEnable(VK_FALSE);
		vk_buffer.setScissorWithCount(1, &full);
		// Invalidate so the forced state cannot leak into the
		// next draw: the tracker must re-commit guest state.
		m_context.GetCommandScheduler().GetDynamicState().Invalidate();
	}
	if (magenta_mode == 4) {
		// Magenta mode 4 (#330 arm): viewport forced to the full
		// RT; guest depth/stencil/scissor/cull stay. Any
		// difference from mode 1 convicts viewport/clip mapping.
		const auto ext = state.colors[0].Extent();
		const vk::Viewport full {0.0f, 0.0f,
		                         static_cast<float>(ext.width),
		                         static_cast<float>(ext.height), 0.0f, 1.0f};
		vk_buffer.setViewportWithCount(1, &full);
		m_context.GetCommandScheduler().GetDynamicState().Invalidate();
	}
	commit_section.Stop();
	BufferCache::PerfTimerScope record_section(BufferCache::PerfTimer::DrawRecord);
	vk::PipelineStageFlags shader_write_stages = {};
	for (const auto& stage: vertex_stages) {
		if (HasShaderBufferWrites(stage.stage)) {
			shader_write_stages |= ShaderPipelineStages(NativeShaderStage(stage.logical_stage));
		}
	}
	if (state.ps_active && HasShaderBufferWrites(state.ps_input_info.stage)) {
		shader_write_stages |= vk::PipelineStageFlagBits::eFragmentShader;
	}
	if (shader_write_stages) {
		// As for dispatches, buffer writes wait for earlier accesses to the memory.
		m_context.GetCommandScheduler().EndRendering();
		ShaderWriteHazardBarrier(vk_buffer, shader_write_stages);
	}

	LogDrawPhase(draw.Name(), "BeginRendering");
	if (!draw.IsIndexed()) {
		SetDrawDebugPhase(buffer, submit_id, draw, 0x400u);
	}
	{
		FrameBreakdown::Timer begin_timer(FrameBreakdown::g_pl.begin_ns, FrameBreakdown::Verbose());
		m_context.GetCommandScheduler().BeginRendering(rendering);
	}
	if (same_bound && pipeline_memo) {
		FrameBreakdown::VAdd(FrameBreakdown::g_pl.binds_skipped);
	} else {
		FrameBreakdown::Timer bind_timer(FrameBreakdown::g_pl.bind_ns, FrameBreakdown::Verbose());
		FrameBreakdown::VAdd(FrameBreakdown::g_pl.binds);
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.pipeline);
	}
	std::optional<FrameBreakdown::Timer> emit_timer;
	emit_timer.emplace(FrameBreakdown::g_pl.emit_ns, FrameBreakdown::Verbose());
	if (!draw.IsIndexed()) {
		SetDrawDebugPhase(buffer, submit_id, draw, 0x500u);
	}
	const uint64_t crumb_vs = vertex_stages.empty() || !state.vertex_info[0].stage
	                              ? 0
	                              : state.vertex_info[0].stage.program->shader_hash;
	const uint64_t crumb_ps =
	    state.ps_active && state.ps_input_info.stage ? state.ps_input_info.stage.program->shader_hash
	                                                 : 0;
	const uint64_t crumb_info = (static_cast<uint64_t>(draw.index_count) << 32u) |
	                            draw.instance_count;
	// KYTY_IDLE_TRACE side-file info: first colour target (format << 32 | width << 16 | height).
	uint64_t crumb_aux = 0;
	if (state.color_count != 0) {
		const auto& rt0 = state.colors[0];
		const auto  ext = rt0.Extent();
		crumb_aux = (static_cast<uint64_t>(rt0.desc.info.pixel_format) << 32u) |
		            (static_cast<uint64_t>(ext.width & 0xffffu) << 16u) | (ext.height & 0xffffu);
	}
	DbgLogSmallTextureDraw(state.ps_active ? &*bindings.pixel : nullptr, state, draw, crumb_vs,
	                       crumb_ps);
	// Debugging: KYTY_DBG_SKIP_PS=<hex hash>[,<hex hash>...] skips matching pixel shaders.
	static const std::vector<uint64_t> skip_ps = [] {
		std::vector<uint64_t> list;
		const char* value = std::getenv("KYTY_DBG_SKIP_PS");
		while (value != nullptr && *value != '\0') {
			char* end = nullptr;
			const auto hash = std::strtoull(value, &end, 16);
			if (end == value) break;
			if (hash != 0) list.push_back(hash);
			value = *end == ',' ? end + 1 : end;
		}
		return list;
	}();
	const auto skipped_shader = std::find(skip_ps.begin(), skip_ps.end(), crumb_ps);
	const bool skip_draw = skipped_shader != skip_ps.end();
	if (skip_draw) {
		static std::vector<std::atomic<uint32_t>> skipped(skip_ps.size());
		if (skipped[static_cast<size_t>(skipped_shader - skip_ps.begin())].fetch_add(1) < 8) {
			std::printf("NHL26DBG: skipping draw VS 0x%016llx PS 0x%016llx count=%u instances=%u "
			            "indexed=%d mesh=%d\n",
			            static_cast<unsigned long long>(crumb_vs),
			            static_cast<unsigned long long>(crumb_ps), draw.index_count,
			            draw.instance_count, static_cast<int>(draw.IsIndexed()),
			            static_cast<int>(mesh_active));
			std::fflush(stdout);
		}
		// #332: debug-skipped draw (census saw it pre-skip; this
		// line names that it never emitted).
		PanelCensusSkipLog("dbg_skip_ps", crumb_ps, crumb_vs,
		                   draw.index_count,
		                   m_context.GetCommandScheduler().CurrentTick(),
		                   state.color_count != 0
		                       ? state.colors[0].Extent().width
		                       : 0,
		                   state.color_count != 0
		                       ? state.colors[0].Extent().height
		                       : 0,
		                   state.color_count != 0
		                       ? state.colors[0].desc.info.data.address
	                       : 0);
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedDbgSkip, crumb_ps,
		    crumb_vs, draw.index_count, draw.instance_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    state.color_count != 0
		        ? state.colors[0].desc.info.data.address
		        : 0,
		    state.color_count != 0 ? state.colors[0].Extent().width
		                           : 0,
		    state.color_count != 0 ? state.colors[0].Extent().height
		                           : 0,
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
	} else {
		const auto crumb =
		    BreadcrumbBegin(m_context.GetGraphics(), vk_buffer, mesh_active ? "draw-mesh" : "draw",
		                    crumb_vs, crumb_ps, crumb_info, crumb_aux);
		if (mesh_active) {
			vk_buffer.drawMeshTasksEXT(mesh_groups, draw.instance_count, 1);
		} else {
			if (emit.indirect_stage != nullptr) {
				const auto& source = *emit.indirect_stage;
				if (source.indexed && source.count_addr != 0) {
					vk_buffer.drawIndexedIndirectCount(source.snapshot->Handle(), 0, source.snapshot->Handle(), source.ArgsSize(), source.max_count, source.stride);
				} else if (source.indexed) {
					vk_buffer.drawIndexedIndirect(source.snapshot->Handle(), 0, source.max_count, source.stride);
				} else if (source.count_addr != 0) {
					vk_buffer.drawIndirectCount(source.snapshot->Handle(), 0, source.snapshot->Handle(), source.ArgsSize(), source.max_count, source.stride);
				} else {
					vk_buffer.drawIndirect(source.snapshot->Handle(), 0, source.max_count, source.stride);
				}
			} else {
				EmitDrawPrimitives(ucfg, vk_buffer, draw, emit);
			}
		}
		BreadcrumbEnd(m_context.GetGraphics(), vk_buffer, crumb);
		FrameBreakdown::DrawEmitted();
	}
	emit_timer.reset();
	pipeline_timer.reset();

	if (FrameDump::TraceEnabled()) {
		for (uint32_t i = 0; i < state.color_count && i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
			const auto& d = state.colors[i].desc.info.data;
			FrameDump::TraceWrite("draw-rt", d.address, d.address + d.size, "draw", crumb_ps);
		}
	}
	{
		// NHL27PRESENT: feed the present-stage diagnostic every draw (no-op unless a
		// colour target is a known flip buffer).
		uint64_t pd_targets[RENDER_COLOR_ATTACHMENTS_MAX];
		uint32_t pd_count = 0;
		for (uint32_t i = 0; i < state.color_count && i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
			pd_targets[pd_count++] = state.colors[i].desc.info.data.address;
		}
		PresentDiag::NoteDraw(pd_targets, pd_count, state.ps_active,
		                      state.ps_active && bindings.pixel ? &bindings.pixel->images : nullptr);
	}
	if (FrameDump::Active()) {
		FrameDump::TargetRef color_refs[RENDER_COLOR_ATTACHMENTS_MAX];
		for (uint32_t i = 0; i < state.color_count && i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
			const auto& c = state.colors[i];
			auto&       r = color_refs[i];
			r.view      = rendering.color_attachments[c.target_slot].image_view;
			r.layout    = rendering.color_attachments[c.target_slot].image_layout;
			r.image_id  = c.image_id;
			r.slot      = c.target_slot;
			r.desc      = &c.desc;
			r.mip       = c.guest_mip_level;
			r.layer     = c.guest_array_layer;
			r.extent    = c.Extent();
		}
		FrameDump::TargetRef depth_ref;
		if (state.depth->image_id) {
			depth_ref.view     = rendering.depth_stencil_attachment.image_view;
			depth_ref.layout   = rendering.depth_stencil_attachment.image_layout;
			depth_ref.image_id = state.depth->image_id;
			depth_ref.desc     = &state.depth->desc;
		}
		FrameDump::DrawLog log;
		log.vs_hash       = crumb_vs;
		log.ps_hash       = crumb_ps;
		log.count         = draw.index_count;
		log.instances     = draw.instance_count;
		log.indexed       = draw.IsIndexed();
		log.mesh          = mesh_active;
		log.indirect      = emit.indirect_stage != nullptr;
		log.ps_active     = state.ps_active;
		log.depth_test    = state.depth->depth_test_enable;
		log.depth_write   = state.depth->depth_write_enable;
		log.depth_compare = state.depth->depth_compare_op;
		log.colors        = std::span<const FrameDump::TargetRef>(
            color_refs, std::min<uint32_t>(state.color_count, RENDER_COLOR_ATTACHMENTS_MAX));
		log.depth         = state.depth->image_id ? &depth_ref : nullptr;
		for (uint32_t i = 0; i < vertex_stages.size() && i < 3; i++) {
			log.vs_images[i] = &bindings.vertex[i].images;
		}
		log.ps_images = state.ps_active && bindings.pixel ? &bindings.pixel->images : nullptr;
		log.ps_bindings = state.ps_active && bindings.pixel ? &*bindings.pixel : nullptr;
		log.skipped = skip_draw;
		if (emit.indirect_stage != nullptr) {
			log.indirect_snapshot = emit.indirect_stage->snapshot;
			log.indirect_args_size = emit.indirect_stage->ArgsSize();
			log.indirect_guest_addr = emit.indirect_stage->args_addr;
			log.indirect_stride = emit.indirect_stage->stride;
			log.indirect_max_count = emit.indirect_stage->max_count;
		}
		const auto& regs = buffer.GetRegisters();
		const auto& dc = regs.GetDepthControl();
		log.state_text = fmt::format("    guest_state: rt_mask=0x{:08x} shader_mask=0x{:08x} stencil={} front_func={} back_func={}\n",
		    regs.GetRenderTargetMask(), regs.GetShaderRegisters().m_cbShaderMask,
		    dc.stencil_enable, dc.stencilfunc, dc.stencilfunc_bf);
		for (uint32_t i = 0; i < state.color_count; ++i) {
			const auto slot = state.colors[i].target_slot;
			const auto& blend = regs.GetBlendControl(slot);
			log.state_text += fmt::format("    blend[{}]: enable={} color_src={} color_dst={} color_op={} separate_alpha={} alpha_src={} alpha_dst={} alpha_op={} export_mode={}\n",
			    slot, blend.enable, blend.color_srcblend, blend.color_destblend, blend.color_comb_fcn,
			    blend.separate_alpha_blend, blend.alpha_srcblend, blend.alpha_destblend,
			    blend.alpha_comb_fcn, state.ps_input_info.target_output_mode[slot]);
		}
		const auto& viewport = regs.GetScreenViewport();
		for (uint32_t i = 0; i < std::size(viewport.viewports); ++i) {
			const auto& v = viewport.viewports[i];
			const auto sc = calc_final_scissor(viewport, regs.GetScanModeControl(),
			    vk::Extent2D {rendering.width, rendering.height}, i);
			log.state_text += fmt::format("    viewport[{}]: x={} y={} w={} h={} scissor=({},{})-({},{})\n",
			    i, v.xoffset-v.xscale, v.yoffset-v.yscale, 2*v.xscale, 2*v.yscale,
			    sc.left, sc.top, sc.right, sc.bottom);
		}
		FrameDump::OnDraw(m_context, log);
	}
	m_context.GetTextureCache().FlushStorageShadows();
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::DrawInstances, draw.instance_count);


	if (!draw.IsIndexed()) {
		SetDrawDebugPhase(buffer, submit_id, draw, 0x600u);
	}
	BufferCache::PerfCount(BufferCache::PerfEvent::Draw);
	NoteShaderWork();
	if (shader_write_stages) {
		m_context.GetCommandScheduler().EndRendering();
		ShaderWriteBarrier(vk_buffer, shader_write_stages);
	}
	LogDrawPhase(draw.Name(), "DrawComplete");
	if (!draw.IsIndexed()) {
		SetDrawDebugPhase(buffer, submit_id, draw, 0x700u);
	}
}

// DIAGNOSTIC (KYTY_DBG_ZERO_INSTANCE): a draw dropped by the zero index/vertex or instance
// count check, with the instance source and the depth/colour target registers it would use.
static void LogZeroInstanceDraw(const char* kind, uint64_t submit_id, CommandBuffer& buffer,
                                uint32_t count, uint32_t instance_count, uint8_t instance_source,
                                uint64_t instance_args_addr) {
	// #332: zero-count drop into a known panel buffer (extent is
	// not in the registers here; RT address identity decides).
	PanelCensusSkipLog(kind, 0, 0, count, submit_id, 0, 0,
	                   buffer.GetRegisters().GetRenderTarget(0).base.addr);
	WriterCensusRefused(
	    kind[0] == 'i'
	        ? Common::Experiments::WriterRefusedZeroIndex
	        : Common::Experiments::WriterRefusedZeroAuto,
	    0, 0, count, instance_count, submit_id,
	    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
	    instance_args_addr,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
	if (!InstanceZeroDiag::Enabled() || !InstanceZeroDiag::TakeLine()) {
		return;
	}
	const auto& regs       = buffer.GetRegisters();
	const auto& depth_rt   = regs.GetDepthRenderTarget();
	const auto& depth_size = regs.GetDepthDepthSizeXY();
	const auto& dc         = regs.GetDepthControl();
	const uint64_t depth   = depth_rt.z_write_base_addr != 0 ? depth_rt.z_write_base_addr
	                                                         : depth_rt.z_read_base_addr;
	const uint64_t rt0     = regs.GetRenderTarget(0).base.addr;
	const char*    src     = instance_source == InstanceZeroDiag::kSourcePending   ? "pending"
	                         : instance_source == InstanceZeroDiag::kSourcePersist ? "persist"
	                                                                               : "explicit";
	std::printf("NHL27INST: %s #%llu count=%u instances=%u src=%s args=0x%llx depth=0x%llx "
	            "%ux%u zwrite=%d ztest=%d zfunc=%u rt0=0x%llx\n",
	            kind, static_cast<unsigned long long>(submit_id), count, instance_count, src,
	            static_cast<unsigned long long>(instance_args_addr),
	            static_cast<unsigned long long>(depth), depth_size.x_max + 1u,
	            depth_size.y_max + 1u, dc.z_write_enable ? 1 : 0, dc.z_enable ? 1 : 0,
	            static_cast<unsigned>(dc.zfunc), static_cast<unsigned long long>(rt0));
}

namespace {
// KYTY_DBG_DRAW_COST=1: CPU time of RenderExecutor::DrawIndex per shader pair (program addresses),
// printed every 5 s as NHL27DRAWCOST lines (top 16 by total time).
struct DrawCostScope {
	static bool Enabled() {
		static const bool enabled = std::getenv("KYTY_DBG_DRAW_COST") != nullptr;
		return enabled;
	}
	struct Entry {
		uint64_t ns = 0, count = 0, vs = 0, ps = 0;
	};
	static std::unordered_map<uint64_t, Entry>& Table() {
		static std::unordered_map<uint64_t, Entry> table;
		return table;
	}
	uint64_t                              vs = 0, ps = 0;
	std::chrono::steady_clock::time_point start;
	DrawCostScope(uint64_t vs_addr, uint64_t ps_addr): vs(vs_addr), ps(ps_addr), start(std::chrono::steady_clock::now()) {}
	~DrawCostScope() {
		const auto now = std::chrono::steady_clock::now();
		auto&      e   = Table()[vs * 0x9E3779B97F4A7C15ull ^ ps];
		e.ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count());
		e.count++;
		e.vs = vs;
		e.ps = ps;
		static auto last = now;
		if (now - last < std::chrono::seconds(5)) return;
		last = now;
		std::vector<Entry> rows;
		uint64_t           total = 0, draws = 0;
		for (const auto& [key, entry]: Table()) {
			rows.push_back(entry);
			total += entry.ns;
			draws += entry.count;
		}
		std::sort(rows.begin(), rows.end(), [](const Entry& x, const Entry& y) { return x.ns > y.ns; });
		std::printf("NHL27DRAWCOST: ---- total=%.1f ms draws=%llu pairs=%zu\n", static_cast<double>(total) / 1e6,
		            static_cast<unsigned long long>(draws), rows.size());
		for (size_t i = 0; i < rows.size() && i < 16; ++i) {
			std::printf("NHL27DRAWCOST: %7.1f ms %5.1f%% n=%7llu avg=%6.2f us vs=0x%llx ps=0x%llx\n",
			            static_cast<double>(rows[i].ns) / 1e6, 100.0 * static_cast<double>(rows[i].ns) / std::max<double>(1.0, static_cast<double>(total)),
			            static_cast<unsigned long long>(rows[i].count),
			            static_cast<double>(rows[i].ns) / 1e3 / static_cast<double>(std::max<uint64_t>(1, rows[i].count)),
			            static_cast<unsigned long long>(rows[i].vs), static_cast<unsigned long long>(rows[i].ps));
		}
		std::fflush(stdout);
		Table().clear();
	}
};
} // namespace

// Vulkan offsets for a prepared draw, or nullopt when its indirect records need CPU counts, as
// mesh and quad-list draws do. Indirect records carry their own offsets.
static std::optional<DrawEmitInfo> ResolveDrawEmit(const HW::UserConfig&        ucfg,
                                                   const ShaderVertexInputInfo& vs,
                                                   DrawOffsetSource             source,
                                                   int32_t                      first_vertex,
                                                   uint32_t                     first_instance,
                                                   const DrawIndirectArgs&      indirect) {
	if (indirect.address != 0) {
		if (vs.stage.program->stage == ShaderType::Mesh ||
		    ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy) {
			return std::nullopt;
		}
		return DrawEmitInfo {.indirect = indirect};
	}
	if (source == DrawOffsetSource::IndirectArgs) {
		// Native fetches consume the patched SGPRs; rewritten fetches need Vulkan offsets.
		return vs.fetch_embedded
		           ? DrawEmitInfo {.vertex_offset = first_vertex, .first_instance = first_instance}
		           : DrawEmitInfo {};
	}
	const auto [vertex_offset, instance_offset] = ResolveDrawOffsets(ucfg.GetIndexOffset(), vs);
	return DrawEmitInfo {.vertex_offset = vertex_offset + first_vertex,
	                     .first_instance = instance_offset};
}

bool RenderExecutor::DrawIndex(uint64_t submit_id, CommandBuffer& buffer,

                               const DrawIndexArgs& args) {
	KYTY_PROFILER_FUNCTION();
	std::optional<DrawCostScope> draw_cost;
	if (DrawCostScope::Enabled()) {
		const auto& vs_info = buffer.GetShaders().GetVs();
		draw_cost.emplace(vs_info.gs_regs.data_addr != 0 ? vs_info.gs_regs.data_addr : vs_info.es_regs.data_addr,
		                  buffer.GetShaders().GetPs().ps_regs.data_addr);
	}

	EXIT_IF(buffer.IsInvalid());
	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DrawIndex), submit_id,
	                    args.index_count, 0, 1, args.instance_count,
	                    reinterpret_cast<uint64_t>(args.index_addr));

	Common::LockGuard lock(m_context.GetMutex());
	if (args.index_count == 0 || (args.instance_count == 0 && args.indirect.address == 0)) {
		LogZeroInstanceDraw("index", submit_id, buffer, args.index_count, args.instance_count,
		                    args.instance_source, args.instance_args_addr);
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer, args.render_target_slice_offset)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedMetadataConsumed, 0, 0,
		    0, 0, m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		InvalidateRenderTargetMemo();
		ResetBindings();
		return true;
	}
	if (DepthStencilCopy(buffer)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedDepthCopyConsumed, 0, 0,
		    0, 0, m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		InvalidateRenderTargetMemo();
		ResetBindings();
		return true;
	}
	if (ResolveColorTargets(buffer, args.render_target_slice_offset)) {
		InvalidateRenderTargetMemo();
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedInvalidVs, 0, 0, 0, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndex():Shader:\n");
		uc_print("GraphicsRenderDrawIndex():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndex():Parameters:\n"
		     "\t index_type_and_size = 0x%08" PRIx32 "\n"
		     "\t index_count         = 0x%08" PRIx32 "\n"
		     "\t index_addr          = 0x%016" PRIx64 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t base_vertex         = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.index_type_and_size, args.index_count,
		     reinterpret_cast<uint64_t>(args.index_addr), args.instance_count,
		     static_cast<uint32_t>(args.base_vertex), args.first_instance);
	}

	uc_check(ucfg);

	// A pure check of the context registers: once per register snapshot.
	if (m_context_id == 0 || m_context_id != m_checked_context_id ||
	    graphics_debug_dump_enabled()) {
		hw_check(buffer);
		m_checked_context_id = m_context_id;
	}

	vk::PrimitiveTopology topology = vk::PrimitiveTopology::ePointList;
	if (!GetDrawTopology(ucfg, topology)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedTopology, 0, 0,
		    args.index_count, args.instance_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		return true;
	}

	DrawIndexBufferSource index_source {};
	index_source.address = reinterpret_cast<uint64_t>(args.index_addr);
	switch (static_cast<Prospero::IndexType>(args.index_type_and_size)) {
		case Prospero::IndexType::kIndex16:
			index_source.type               = vk::IndexType::eUint16;
			index_source.guest_element_size = 2;
			break;
		case Prospero::IndexType::kIndex32:
			index_source.type               = vk::IndexType::eUint32;
			index_source.guest_element_size = 4;
			break;
		case Prospero::IndexType::kIndex8:
			index_source.guest_element_size = 1;
			break;
		default: EXIT("unknown index_type_and_size: %u\n", args.index_type_and_size);
	}
	index_source.size = static_cast<uint64_t>(args.index_count) * index_source.guest_element_size;
	const bool primitive_restart = ResolvePrimitiveRestart(buffer, index_source);

	std::vector<uint16_t> expanded_indices;
	if (index_source.guest_element_size == 1) {
		EXIT_NOT_IMPLEMENTED(args.index_addr == nullptr);
		const auto* src = static_cast<const uint8_t*>(args.index_addr);
		expanded_indices.resize(args.index_count);
		for (uint32_t i = 0; i < args.index_count; i++) {
			expanded_indices[i] = primitive_restart && src[i] == 0xffu ? 0xffffu : src[i];
		}
		index_source.host_data = expanded_indices.data();
		index_source.size      = expanded_indices.size() * sizeof(uint16_t);
	}

	const DrawCallInfo draw {CommandBufferDebugOp::DrawIndex, args.index_count,
	                        args.instance_count, args.first_instance};
	bool               shaders_resolved = false;
	auto& state = AcquireDrawRenderState(ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch,
	                                     shaders_resolved);
	if (!PrepareDrawRenderState(buffer, shaders_resolved, draw, args.render_target_slice_offset,
	                            state)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedPrepareFail, 0, 0, 0, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, args.index_type_and_size,
	                     args.index_addr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  args.base_vertex, args.first_instance, args.indirect);
	if (emit) {
		ExecutePreparedDraw(submit_id, buffer, draw, state, topology, *emit, index_source,
		                    primitive_restart);
	}
	if (!emit) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedEmitNull, 0, 0, 0, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    args.indirect.address,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
	}
	ResetBindings();
	return emit.has_value();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool RenderExecutor::DrawAuto(uint64_t submit_id, CommandBuffer& buffer, const DrawAutoArgs& args) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(buffer.IsInvalid());
	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DrawIndexAuto), submit_id,
	                    args.vertex_count, 0, args.first_vertex, args.instance_count,
	                    args.first_instance);

	Common::LockGuard lock(m_context.GetMutex());
	if (args.indirect.address == 0 && (args.vertex_count == 0 || args.instance_count == 0)) {
		LogZeroInstanceDraw("auto", submit_id, buffer, args.vertex_count, args.instance_count,
		                    args.instance_source, args.instance_args_addr);
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer, args.render_target_slice_offset)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedMetadataConsumed, 0, 0,
		    0, 0, m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		InvalidateRenderTargetMemo();
		ResetBindings();
		return true;
	}
	if (DepthStencilCopy(buffer)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedDepthCopyConsumed, 0, 0,
		    0, 0, m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		InvalidateRenderTargetMemo();
		ResetBindings();
		return true;
	}
	if (ResolveColorTargets(buffer, args.render_target_slice_offset)) {
		InvalidateRenderTargetMemo();
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedInvalidVs, 0, 0, 0, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndexAuto():Shader:\n");
		uc_print("GraphicsRenderDrawIndexAuto():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndexAuto():Parameters:\n"
		     "\t vertex_count        = 0x%08" PRIx32 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t first_vertex        = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.vertex_count, args.instance_count, args.first_vertex, args.first_instance);
	}

	uc_check(ucfg);

	// A pure check of the context registers: once per register snapshot.
	if (m_context_id == 0 || m_context_id != m_checked_context_id ||
	    graphics_debug_dump_enabled()) {
		hw_check(buffer);
		m_checked_context_id = m_context_id;
	}

	const DrawCallInfo draw {CommandBufferDebugOp::DrawIndexAuto,
	                         args.vertex_count, args.instance_count, args.first_instance};

	vk::PrimitiveTopology topology = vk::PrimitiveTopology::ePointList;
	if (!GetDrawTopology(ucfg, topology)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedTopology, 0, 0,
		    args.vertex_count, args.instance_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		ResetBindings();
		return true;
	}
	bool  shaders_resolved = false;
	auto& state = AcquireDrawRenderState(ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch,
	                                     shaders_resolved);
	if (!PrepareDrawRenderState(buffer, shaders_resolved, draw, args.render_target_slice_offset,
	                            state)) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedPrepareFail, 0, 0, 0, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		ResetBindings();
		return true;
	}

	const bool rect_list = Prospero::IsRectList(ucfg.GetPrimType());
	if (rect_list && state.vertex_info[0].buffers_num == 0 &&
	    state.vertex_info[0].stage.program->param_export_mask == 0 &&
	    state.ps_input_info.input_num != 0) {
		if (graphics_debug_dump_enabled()) {
			LOGF("DrawIndexAuto: skipping rect-list draw with no VS param exports and PS inputs: "
			     "ps_inputs=%u ps=0x%016" PRIx64 " es=0x%016" PRIx64 " gs=0x%016" PRIx64 "\n",
			     state.ps_input_info.input_num, sh_ctx.GetPs().ps_regs.data_addr,
			     sh_ctx.GetVs().es_regs.data_addr, sh_ctx.GetVs().gs_regs.data_addr);
		}
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedRectList, 0, 0,
		    args.vertex_count, args.instance_count,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, 0, nullptr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  static_cast<int32_t>(args.first_vertex), args.first_instance,
	                                  args.indirect);
	if (emit) {
		ExecutePreparedDraw(submit_id, buffer, draw, state, topology, *emit, {}, false);
	}
	if (!emit) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedEmitNull, 0, 0, 0, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    args.indirect.address,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
	}
	ResetBindings();
	return emit.has_value();
}

bool RenderExecutor::DrawAutoIndirect(uint64_t submit_id, CommandBuffer& buffer,
                                      NativeIndirectDraw& source) {
	const auto writer_refused = [&](uint64_t site) {
		WriterCensusRefused(
		    Common::Experiments::WriterRefusedIndirect, 0, 0,
		    source.max_count, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    buffer.GetRegisters().GetRenderTarget(0).base.addr,
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.width + 1),
		    static_cast<uint32_t>(
		        buffer.GetRegisters().GetRenderTarget(0).attrib2.height + 1),
		    site,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
	};
	const auto& graphics = m_context.GetGraphics();
	const bool patched = std::ranges::any_of(source.shader_regs, [](uint32_t reg) { return reg != Pm4::SH_NOP; });
	if (patched && (!graphics.native_draw_parameters_enabled || source.ArgsSize() > UINT32_MAX ||
	    !std::ranges::all_of(source.shader_regs, [](uint32_t reg) { return reg == Pm4::SH_NOP ||
	        (reg >= Pm4::SPI_SHADER_USER_DATA_GS_0 && reg <= Pm4::SPI_SHADER_USER_DATA_GS_31); }))) { writer_refused(1); return false; }
	if (source.indexed && (static_cast<uint64_t>(source.max_count) + 63u) / 64u >
	    graphics.GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount[0]) { writer_refused(2); return false; }
	if (!graphics.native_indirect_enabled || source.max_count == 0 ||
	    source.max_count > graphics.GetPhysicalDeviceProperties().limits.maxDrawIndirectCount ||
	    source.stride < source.RecordSize() || (source.stride & 3u) != 0 ||
	    (source.args_addr & 3u) != 0 || (source.count_addr & 3u) != 0 ||
	    !m_context.IsMapped(source.args_addr, source.ArgsSize()) ||
	    (source.count_addr != 0 && !m_context.IsMapped(source.count_addr, sizeof(uint32_t)))) { writer_refused(3); return false; }
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	auto& ucfg = buffer.GetUserConfig();
	const auto& ctx = buffer.GetRegisters();
	// Unknown counts must not cause clear, resolve or metadata operations for an empty draw.
	const auto color_mode = ctx.GetColorControl().mode;
	if (color_mode != 1 || ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy ||
	    ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch ||
	    !DrawHasValidVertexShader(buffer.GetShaders())) { writer_refused(4); return false; }
	vk::PrimitiveTopology topology {};
	if (!GetDrawTopology(ucfg, topology)) { writer_refused(5); return false; }
	DrawIndexBufferSource index_source {};
	bool restart = false;
	if (source.indexed) {
		if (source.index_type > 1 || source.index_count_limit == 0 || source.index_base == 0) { writer_refused(6); return false; }
		index_source.guest_element_size = source.index_type == 0 ? 2u : 4u;
		if ((source.index_base & (index_source.guest_element_size - 1u)) != 0) { writer_refused(7); return false; }
		index_source.type = source.index_type == 0 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
		index_source.address = source.index_base;
		index_source.size = static_cast<uint64_t>(source.index_count_limit) * index_source.guest_element_size;
		if (!m_context.IsMapped(index_source.address, index_source.size)) { writer_refused(8); return false; }
		const auto control = ucfg.GetPrimitiveResetControl();
		if ((control & ~3u) != 0) { writer_refused(9); return false; }
		if ((control & 1u) != 0) {
			const auto primitive = ucfg.GetPrimType();
			if (primitive == Prospero::PrimitiveType::kTriStrip || primitive == Prospero::PrimitiveType::kTriFan || primitive == Prospero::PrimitiveType::kLineStrip) {
				const uint32_t mask = source.index_type == 0 ? 0xffffu : UINT32_MAX;
				const auto reset = ctx.GetPrimitiveResetIndex();
				if ((control & 2u) != 0 && (reset & ~mask) != 0) { writer_refused(10); return false; }
				if ((reset & mask) != mask) { writer_refused(11); return false; }
				restart = true;
			}
		}
	}
	const auto debug_op = source.indexed ? CommandBufferDebugOp::DrawIndex : CommandBufferDebugOp::DrawIndexAuto;
	DrawCallInfo draw {debug_op, UINT32_MAX, UINT32_MAX, 0, &source};
	DrawRenderState state {};
	ResetDrawRenderState(state, false);
	if (!PrepareDrawRenderState(buffer, false, draw, 0, state)) { writer_refused(12); ResetBindings(); return false; }
	if (state.programs.VertexStageCount() != 1 ||
	    state.vertex_info[0].logical_stage != ShaderType::Vertex ||
	    state.depth->depth_clear_enable || state.depth->stencil_clear_enable ||
	    (Prospero::IsRectList(ucfg.GetPrimType()) && state.vertex_info[0].buffers_num == 0 &&
	     state.vertex_info[0].stage.program->param_export_mask == 0 &&
	     state.ps_input_info.input_num != 0)) { writer_refused(13); ResetBindings(); return false; }
	auto& scheduler = m_context.GetCommandScheduler();
	// The snapshot needs a device address whenever the draw path below reads it through one: indexed
	// draws (NativeIndirectPrep) and vertex programs built with native draw parameters. The program can
	// carry native_draw even when this draw's native_draw info is off (Oct 18 crash: Buffer without BDA).
	const bool snapshot_bda = source.indexed || state.vertex_info[0].native_draw.Enabled() ||
	                          (state.vertex_info[0].stage.program != nullptr &&
	                           state.vertex_info[0].stage.program->info.native_draw);
	source.snapshot = std::make_shared<Buffer>(m_context.GetGraphics(), scheduler,
	    MemoryUsage::Download, 0, AllFlags | (snapshot_bda
	        ? vk::BufferUsageFlagBits::eShaderDeviceAddress : vk::BufferUsageFlags {}),
	    source.ArgsSize() + sizeof(uint32_t));
	// The scheduler retains ownership even if SET_NUM_INSTANCES discards the CPU snapshot early.

	DrawEmitInfo emit {};
	emit.indirect_stage = &source;
	buffer.SetDebugInfo(static_cast<uint32_t>(debug_op), submit_id,
	                    UINT32_MAX, 0, 1, UINT32_MAX, source.args_addr);
	ExecutePreparedDraw(submit_id, buffer, draw, state, topology, emit, index_source, restart);
	scheduler.DeferOperation([snapshot = source.snapshot] {});
	ResetBindings();
	static std::array<std::atomic<uint32_t>, 4> reported {};
	const auto kind = static_cast<uint32_t>(source.indexed) * 2u + static_cast<uint32_t>(patched);
	if (reported[kind].fetch_add(1, std::memory_order_relaxed) < 4) {
		std::printf("NHL27INDIRECT: native args=0x%llx max=%u counted=%u indexed=%u patched=%u\n",
		            static_cast<unsigned long long>(source.args_addr), source.max_count,
		            static_cast<unsigned>(source.count_addr != 0), static_cast<unsigned>(source.indexed), static_cast<unsigned>(patched));
		std::fflush(stdout);
	}
	return true;
}

bool RenderExecutor::ResolveColorTargets(CommandBuffer& buffer, uint32_t render_target_slice_offset) {
	const auto& hw = buffer.GetRegisters();
	if (hw.GetColorControl().mode != 3) {
		return false;
	}

	const auto& src_rt = hw.GetRenderTarget(0);
	const auto& dst_rt = hw.GetRenderTarget(1);
	if (src_rt.base.addr == 0 || dst_rt.base.addr == 0) {
		return false;
	}

	RenderColorInfo src {};
	RenderColorInfo dst {};
	ResolveRenderColorTarget(buffer, src, render_target_slice_offset, 0, true, true);
	ResolveRenderColorTarget(buffer, dst, render_target_slice_offset, 1, true, true);
	if (!src.image_id || !dst.image_id) {
		return false;
	}
	if (src.desc.info.data.address == dst.desc.info.data.address &&
	    src.guest_mip_level == dst.guest_mip_level &&
	    src.guest_array_layer == dst.guest_array_layer) {
		WriterCensusSimple(
		    Common::Experiments::WriterResolve, 1, 0, 0, 0, 0,
		    m_context.GetCommandScheduler().CurrentTick(),
		    dst.desc.info.data.address, dst.desc.info.extent.width,
		    dst.desc.info.extent.height,
		    static_cast<uint32_t>(dst.desc.info.guest_format),
		    dst.desc.info.data.size, src.desc.info.data.address,
		    src.desc.info.extent.width, src.desc.info.extent.height,
		    static_cast<uint32_t>(src.desc.info.guest_format),
		    src.desc.info.data.size, 0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
		return true;
	}

	auto& cache = m_context.GetTextureCache();
	cache.MarkGpuWritten(dst.image_id);
	// #327 bypass census (also gpu_mark in cache census;
	// not independent compute evidence).
	Out332Bypass(
	    1, m_context.GetCommandScheduler().CurrentTick(),
	    src.desc.info.data.address, src.desc.info.extent.width,
	    src.desc.info.extent.height,
	    static_cast<uint32_t>(src.desc.info.guest_format),
	    dst.desc.info.data.address, dst.desc.info.extent.width,
	    dst.desc.info.extent.height,
	    static_cast<uint32_t>(dst.desc.info.guest_format));
	WriterCensusSimple(
	    Common::Experiments::WriterResolve, 0, 0, 0, 0, 0,
	    m_context.GetCommandScheduler().CurrentTick(),
	    dst.desc.info.data.address, dst.desc.info.extent.width,
	    dst.desc.info.extent.height,
	    static_cast<uint32_t>(dst.desc.info.guest_format),
	    dst.desc.info.data.size, src.desc.info.data.address,
	    src.desc.info.extent.width, src.desc.info.extent.height,
	    static_cast<uint32_t>(src.desc.info.guest_format),
	    src.desc.info.data.size, 0,
		    static_cast<int64_t>(
		        buffer.GetContext().GetGpu().GetFrameNum()));
	auto& source      = cache.GetImage(src.image_id);
	auto& destination = cache.GetImage(dst.image_id);
	destination.Resolve(source, {src.guest_mip_level, 1, src.guest_array_layer, 1},
	                    {dst.guest_mip_level, 1, dst.guest_array_layer, 1});
	return true;
}

} // namespace Libs::Graphics
