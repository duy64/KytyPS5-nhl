#ifndef EMULATOR_SRC_COMMON_EXPERIMENTS_H_
#define EMULATOR_SRC_COMMON_EXPERIMENTS_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <initializer_list>

namespace Common::Experiments {

// Startup switches that can also be changed while the emulator runs, so A/B comparisons can
// alternate inside one match instead of comparing noisy separate runs.
// Each bit starts from its KYTY_* environment variable: "1" = on, "0" = off, unset = the default
// noted below (the NHL 27 recommended set is on by default). When KYTY_EXPERIMENT_FILE names a file,
// a background thread reads a decimal mask from it every 500 ms; while the file exists its mask
// replaces the environment defaults.
//
// Features that also have a live runtime flag (common/runtimeFlags.h, flags.ctl) are NOT here:
// KYTY_GUEST_SYNC, KYTY_LONG_BUFFER_GC_AGE, KYTY_RENDER_TARGET_MEMO (flag KYTY_RT_DECODE_MEMO),
// KYTY_FAULT_COALESCE, KYTY_SPARSE_BUFFER_GC, KYTY_DIRECT_EOP_INTERRUPTS, KYTY_READBACK_QUEUE.
// Their bit numbers are reused: 13 ClockWaitAhead (now env-only KYTY_CLOCK_WAIT_AHEAD, bit 13 is GpuConditionsBothPaths), 14 ComputeUnlocked, 16 AheadUnlocked, 17 BackingReadMru, 19
// DispatchAhead, 20 BackingLookupCache. Bit 4 (once SrtJit, now env-only KYTY_SRT_JIT) is CpBackingReads,
// bit 6 (once FalseShareReads, now env-only KYTY_FALSE_SHARE_READS) is WideWriteDownloads. Bit 0 (once GuestSync) is
// EarlySubmitWriters, bit 8 (once GpuThreadPriority, then ReadbackTransfer) is RobustLoads and bit 9 (once
// ImageRecycle, unconditional since the GTA port, then ReadbackSpin) is FusedMad.
// KYTY_RESOURCE_MULTI_CACHE (16-state resource memo) is read only by the resource memo itself.
enum Bit : uint64_t {
	EarlySubmitWriters = 1u << 0u, // KYTY_EARLY_SUBMIT_WRITERS (default off; a draw/dispatch writing bytes resource reads waited for is submitted at once)
	SkipRedundantBinds = 1u << 1u, // KYTY_SKIP_REDUNDANT_BINDS (default off)
	ReadbackCompute    = 1u << 2u, // KYTY_READBACK_COMPUTE (default on; second-queue readbacks on a compute-only queue family)
	CpuCopyForward     = 1u << 3u, // KYTY_CPU_COPY_FORWARD (default off)
	RobustLoads        = 1u << 8u, // KYTY_ROBUST_LOADS (default on; storage-buffer loads without per-load exec and bounds branches, relying on robustBufferAccess2; part of shader keys; was ReadbackTransfer)
	FusedMad           = 1u << 9u, // KYTY_FUSED_MAD (default off; V_MAD/V_MAC_F32 as one fused multiply-add, part of shader keys; was ReadbackSpin)
	CpBackingReads     = 1u << 4u, // KYTY_CP_BACKING_READS (default on; command-processor reads of read-protected pages go through the execution thread and the backing store instead of faulting; was SrtJit, now env-only KYTY_SRT_JIT)
	FaultPageDirect    = 1u << 5u, // KYTY_FAULT_PAGE_DIRECT (default on; direct SRT reads and read-ahead checks of pages that faulted before use the backing)
	WideWriteDownloads = 1u << 6u, // KYTY_WIDE_WRITE_DOWNLOADS (default on; a guest store into a GPU-written page downloads the GPU-written bytes of its 64 KiB window at once; was FalseShareReads, now env-only KYTY_FALSE_SHARE_READS)
	ProgramLockSplit   = uint64_t {1} << 38u, // KYTY_PROGRAM_LOCK_SPLIT (default off; the resolve thread walks shader tables without holding the program lock; was aliased to AbPending on this bit before the 2026-10-27 fix)
	FillPatterns       = uint64_t {1} << 39u, // KYTY_FILL_PATTERNS (default off; a proven compute fill of a repeating 2-4 word pattern is remembered like a uniform fill, so color-clear decoding needs no readback; was aliased to ExecBranches on this bit before the 2026-10-27 fix, so it ran in every default build despite this comment)
	UnmapBufferWait    = uint64_t {1} << 40u, // KYTY_UNMAP_BUFFER_WAIT (default off; an unmap of GPU-written buffer bytes waits only for their writers, not for the whole GPU; was aliased to ExecBranchMemory on this bit before the 2026-10-27 fix, so it ran in every default build despite this comment)
	SrtBatchReads      = 1u << 7u, // KYTY_SRT_BATCH_READS (default on; also read by the program cache)
	DirectSrtReads     = 1u << 10u, // KYTY_DIRECT_SRT_READS (default on; SRT reads without the IR walk)
	GpuConditionsBothPaths = 1u << 13u, // KYTY_GPU_CONDITIONS_BOTH_PATHS (default on; a resource walk takes both paths of a branch on GPU-written bytes instead of waiting for them; was ClockWaitAhead, now env-only)
	ComputeUnlocked    = 1u << 14u, // KYTY_COMPUTE_UNLOCKED (default on; the execution thread materializes compute resources without the program lock)
	AheadUnlocked      = 1u << 16u, // KYTY_AHEAD_UNLOCKED (default on; the resolve thread materializes resources ahead without the program lock)
	BackingLookupCache = 1u << 20u, // KYTY_BACKING_LOOKUP_CACHE (default on; backing reads of another mapping use a per-64 KiB lookup cache)
	DispatchAhead      = 1u << 19u, // KYTY_DISPATCH_AHEAD (default on; the resolve thread resolves direct dispatches' programs ahead, as for draws)
	BackingReadMru     = 1u << 17u, // KYTY_BACKING_READ_MRU (default on; backing reads remember the thread's last two mappings, not one)
	NativeMinMax       = 1u << 11u, // KYTY_NATIVE_MINMAX (default on; f32 min/max as GLSL NMin/NMax, part of shader keys; was TextureDescCache)
	ImageLookupHint    = 1u << 12u, // KYTY_IMAGE_LOOKUP_HINT (default on; skip the region scan for known images)
	WideFaultWindows     = 1u << 15u, // KYTY_WIDE_FAULT_WINDOWS (default on; a CPU write fault releases KYTY_FAULT_COALESCE_PAGES pages, else 4; was AdaptiveResourceMemo)
	CleanFromDirect      = 1u << 18u, // KYTY_CLEAN_FROM_DIRECT (default on; strict evaluator reuses direct SRT words)
	AsyncSubmit          = 1u << 21u, // KYTY_ASYNC_SUBMIT (default off; SubmitSplitRefresh in graphicsRun.cpp reads it to pick the submit-split thresholds; the recording thread still submits)
	LazySharedWrites     = 1u << 22u, // KYTY_LAZY_SHARED_WRITES (default on; CPU stores next to few GPU-written bytes do not wait)
	NativeFp16           = 1u << 23u, // KYTY_NATIVE_FP16 (default off; f16vec2 math for packed f16 ops, needs shaderFloat16)
	FaultPageReads       = 1u << 24u, // KYTY_FAULT_PAGE_READS (default on; SRT reads of pages that faulted before use the backing)
	GpuColorClear        = 1u << 26u, // KYTY_GPU_COLOR_CLEAR (default on; fast-clear checks of GPU-written metadata on the GPU)
	ExecSelects          = 1u << 25u, // KYTY_EXEC_SELECTS (default off; drop EXEC-mask selects nobody observes, part of shader keys)
	PooledBdaBuffers     = 1u << 27u, // KYTY_POOLED_BDA_BUFFERS (default off; small device-address buffers share VMA blocks)
	AsyncGuestReads      = 1u << 28u, // KYTY_ASYNC_GUEST_READS (default on; a guest thread waits for its own readback)
	BdaDirtyRegions      = 1u << 29u, // KYTY_BDA_DIRTY_REGIONS (default on; BDA preparation syncs only CPU-written regions)
	LdsLaneSlots         = 1u << 30u, // KYTY_LDS_LANE_SLOTS (default on; per-lane LDS slots of non-compute stages as a small array, part of shader keys)
	ProtectSharedLock    = uint64_t {1} << 32u, // KYTY_PROTECT_SHARED_LOCK (default off; page-tracking protections of different pages run in parallel)
	ClockWaitPredict     = uint64_t {1} << 33u, // KYTY_CLOCK_WAIT_PREDICT (default off; WAIT_REG_MEM on a pending clock write need not wait for it)
	FalseShareAnyThread  = uint64_t {1} << 34u, // KYTY_FALSE_SHARE_ANY_THREAD (default on; CP and guest reads of clean bytes on GPU-dirty pages use the backing)
	CpCleanRegReads      = uint64_t {1} << 35u, // KYTY_CP_CLEAN_REG_READS (default off; the command processor reads clean indirect register tables from the backing)
	CpSkipIdleSpin       = uint64_t {1} << 36u, // KYTY_CP_SKIP_IDLE_SPIN (default off; work queued while the command processor waited for the execution thread starts at once, not after a 2 ms spin)
	ExecBranches         = uint64_t {1} << 53u, // KYTY_EXEC_BRANCHES (default on; runs of lane-wise instructions under one partial EXEC run in a divergent branch instead of selecting each written VGPR per lane; part of shader keys; moved from bit 39 in the 2026-10-27 collision fix, was aliased to FillPatterns)
	ExecBranchMemory     = uint64_t {1} << 54u, // KYTY_EXEC_BRANCH_MEMORY (default on; ExecBranches runs also take memory operations under their EXEC; part of shader keys; moved from bit 40 in the 2026-10-27 collision fix, was aliased to UnmapBufferWait)
	DispatchResolver     = uint64_t {1} << 41u, // KYTY_DISPATCH_RESOLVER (default off; a second resolve thread resolves dispatches ahead while the first resolves draws; was aliased to DirectGpuReads on this bit before the 2026-10-27 fix)
	BdaLoadGroups        = uint64_t {1} << 42u, // KYTY_BDA_LOAD_GROUPS (default off; consecutive DWORD loads through an address share one page lookup; part of shader keys; was aliased to AsyncReadback on this bit before the 2026-10-27 fix)
	DrawResolver         = uint64_t {1} << 43u, // KYTY_DRAW_RESOLVER (default on since 2026-10-22; earlier off for 2 guest job-thread crashes in 8 boots, since fixed causes; a second resolve thread resolves about half of the draws ahead, by shader addresses; was aliased to SpeculateStrict on this bit before the 2026-10-27 fix)
	SpeculateDirtyReads  = uint64_t {1} << 37u, // KYTY_SPECULATE_DIRTY_READS (default off; shader-table reads of GPU-written bytes the GPU keeps rewriting unchanged use the backing, checked later)
	DirectGpuReads       = uint64_t {1} << 55u, // KYTY_DIRECT_GPU_READS (default off; downloads of bytes whose GPU writer already finished read the mapped game buffer, needs the same variable at startup; moved from bit 41 in the 2026-10-27 collision fix, was aliased to DispatchResolver)
	AsyncReadback        = uint64_t {1} << 56u, // KYTY_ASYNC_READBACK (default off; guest and command-processor downloads wait on their own thread, not the execution thread; moved from bit 42 in the 2026-10-27 collision fix, was aliased to BdaLoadGroups)
	SpeculateStrict      = uint64_t {1} << 57u, // KYTY_SPECULATE_STRICT (default off; with SpeculateDirtyReads, never guess bytes that changed twice or were guessed wrong once; moved from bit 43 in the 2026-10-27 collision fix, was aliased to DrawResolver)
	PanelTraceProbe      = uint64_t {1} << 61u, // KYTY_PANELTRACE (default on; KYTY_PANELTRACE=0 kills it; log-only NHL27PANELTRACE composite-sample probe #300 after #299 branch 4: panel-family cache events + compose/composite draws + board ordering ring on one tick, per-event-class caps; branch-3 build adds throttled panel content hash at bind_tex/pre_clear/bind_rt; #301 board-tex-priority composite budget + small-quad scene qualifier + generation-synchronized ring dumps (below); bit 61 is free on main: 58/59/60/62 unused, 63 is the Uninitialized sentinel)
	// A/B only (no environment variable): selects the code a pending change replaces.
	AbLegacy = 1u << 31u,
	// A/B only, like AbLegacy, for the changes made after it was taken (AbLegacy also turns off
	// the earlier changes it still selects).
	// Moved from bit 38 in the 2026-10-27 collision fix (was aliased to ProgramLockSplit).
	AbPending = uint64_t {1} << 52u,
	// More A/B-only bits, so that one boot can compare several pending changes (KytyPS5-toolsbmulti.sh).
	AbPending2 = uint64_t {1} << 44u,
	AbPending3 = uint64_t {1} << 45u,
	AbPending4 = uint64_t {1} << 49u,
	// KYTY_GUEST_OFF_STAGE_CORES (default on): threads without a CPU of their own (guest, driver
	// and helper threads) keep off both logical CPUs of the execution and resolve threads' cores.
	GuestOffStageCores = uint64_t {1} << 46u,
	// KYTY_GUEST_OFF_COPY_CORE (default off; with GuestOffStageCores): the host copy thread's
	// core too. Bit 47 was GuestOffStageSiblings (only the two siblings: no gain).
	GuestOffCopyCore = uint64_t {1} << 47u,
	// KYTY_GUEST_OFF_CP_CORES (default off; with GuestOffStageCores): the command processor's and
	// the recording thread's cores too.
	GuestOffCpCores = uint64_t {1} << 48u,
	// KYTY_EXEC_BRANCH_CONTINUE (default on; with ExecBranches): runs in loop continue targets
	// (loop bodies that branch back) too; part of shader keys.
	ExecBranchContinue = uint64_t {1} << 50u,
	// KYTY_F16_LANE_VIEWS (default on; with NativeFp16): scalar f16 ops read and write their
	// 16-bit lanes as halves of an f16vec2 instead of masking them out of U32s; part of shader keys.
	F16LaneViews = uint64_t {1} << 51u,
};

// Every Bit value must be unique. Six names shared bits 38-43 with other names
// (ProgramLockSplit/AbPending, FillPatterns/ExecBranches, UnmapBufferWait/
// ExecBranchMemory, DispatchResolver/DirectGpuReads, BdaLoadGroups/AsyncReadback,
// DrawResolver/SpeculateStrict), so setting one silently flipped the other —
// FillPatterns and UnmapBufferWait ran in every default build although their
// comments said "default off". The second name of each pair moved to bits 52-57
// in the 2026-10-27 fix. Add every new bit to kAllBits as well as to the enum:
// the static_assert below fails the build if two names share a bit again, and
// tests/ExperimentsTests.cpp checks the same list (including its size) at
// runtime, so adding a bit without updating the list fails the test.
inline constexpr Bit kAllBits[] = {
	EarlySubmitWriters, SkipRedundantBinds, ReadbackCompute, CpuCopyForward,
	RobustLoads, FusedMad, CpBackingReads, FaultPageDirect, WideWriteDownloads,
	ProgramLockSplit, FillPatterns, UnmapBufferWait, SrtBatchReads, DirectSrtReads,
	GpuConditionsBothPaths, ComputeUnlocked, AheadUnlocked, BackingLookupCache,
	DispatchAhead, BackingReadMru, NativeMinMax, ImageLookupHint, WideFaultWindows,
	CleanFromDirect, AsyncSubmit, LazySharedWrites, NativeFp16, FaultPageReads,
	GpuColorClear, ExecSelects, PooledBdaBuffers, AsyncGuestReads, BdaDirtyRegions,
	LdsLaneSlots, ProtectSharedLock, ClockWaitPredict, FalseShareAnyThread,
	CpCleanRegReads, CpSkipIdleSpin, ExecBranches, ExecBranchMemory,
	DispatchResolver, BdaLoadGroups, DrawResolver, SpeculateDirtyReads,
	DirectGpuReads, AsyncReadback, SpeculateStrict, PanelTraceProbe, AbLegacy, AbPending,
	AbPending2, AbPending3, AbPending4, GuestOffStageCores, GuestOffCopyCore,
	GuestOffCpCores, ExecBranchContinue, F16LaneViews,
};
inline constexpr bool AllBitValuesUnique() {
	for (size_t i = 0; i < sizeof(kAllBits) / sizeof(*kAllBits); ++i) {
		for (size_t j = i + 1; j < sizeof(kAllBits) / sizeof(*kAllBits); ++j) {
			if (kAllBits[i] == kAllBits[j]) return false;
		}
	}
	return true;
}
static_assert(AllBitValuesUnique(), "experiment Bit values must be unique: two names share a bit");

namespace Detail {
// The live mask; bit 63 stays set until the first use reads the environment. Enabled() runs
// millions of times per second on the GPU thread, so its fast path is inline.
inline constexpr uint64_t Uninitialized = uint64_t {1} << 63u;
extern std::atomic<uint64_t> g_mask;
[[nodiscard]] uint64_t InitMask() noexcept;
} // namespace Detail

[[nodiscard]] inline uint64_t Mask() noexcept {
	uint64_t mask = Detail::g_mask.load(std::memory_order_relaxed);
	if ((mask & Detail::Uninitialized) != 0) [[unlikely]] {
		mask = Detail::InitMask();
	}
	return mask;
}

[[nodiscard]] inline bool Enabled(Bit bit) noexcept {
	return (Mask() & bit) != 0;
}

// NHL27PANELTRACE synchronized ring dumps (#301): #300's independent
// geometric ring triggers produced tick-disjoint cache/draw windows, so
// compose->sample->clear ordering stayed unproven. The draw TU counts
// board_tex composite occurrences and at milestones calls
// PanelTraceRequestRingDump(tick), which bumps the shared generation
// (returned) and records the trigger tick, then dumps its own ring
// immediately. The cache TU polls PanelTraceRingDumpGeneration() on
// each board-class ring push and dumps after the first push past a new
// generation, so both windows end at the same board episode. Log-only;
// generation 0 = no dump requested yet.
[[nodiscard]] uint64_t PanelTraceRequestRingDump(uint64_t tick) noexcept;
[[nodiscard]] uint64_t PanelTraceRingDumpGeneration() noexcept;
[[nodiscard]] uint64_t PanelTraceRingDumpTick() noexcept;

// Board-composite companion registry (#305): #304 r1 branch 6(f) --
// 41 board panel dumps all splash/scene, leaders content never in
// the 1024x512 panel at bind_tex. Every sampled board_composite
// draw (920/920, tex_count=2) also samples ONE companion texture:
// 1024x1024 BC3 (guest fmt 174, 11 levels, view fmt 138 = BC3 sRGB
// block), only 2 addresses all session, 1 switch. That companion
// is the unexamined surface. Extent alone cannot name it (49
// distinct 1024x1024 BC3 addresses in sampled tex lists), so the
// draw TU registers the non-board BC3 1024x1024 address co-bound
// with the board panel in a board-composite draw, and the cache TU
// dumps only registered addresses at bind_tex. Cap 4 distinct
// addresses; registration is lock-free (CAS claim), races benign:
// a lost claim re-registers on the next board-composite draw.
inline constexpr uint64_t kPanelCompanionCap = 4;
extern std::atomic<uint64_t> g_panel_companion_addrs[kPanelCompanionCap];
extern std::atomic<uint64_t> g_panel_companion_refused;
// True when addr is registered after the call; is_new_out is true
// only for the call that claimed the slot (bounded log lines).
inline bool PanelTraceRegisterCompanion(uint64_t addr, bool& is_new_out) noexcept {
	is_new_out = false;
	if (addr == 0) {
		return false;
	}
	for (uint64_t i = 0; i < kPanelCompanionCap; i++) {
		if (g_panel_companion_addrs[i].load(std::memory_order_relaxed) == addr) {
			return true;
		}
	}
	for (uint64_t i = 0; i < kPanelCompanionCap; i++) {
		uint64_t expected = 0;
		if (g_panel_companion_addrs[i].compare_exchange_strong(
		        expected, addr, std::memory_order_relaxed)) {
			is_new_out = true;
			return true;
		}
		if (expected == addr) {
			return true;
		}
	}
	g_panel_companion_refused.fetch_add(1, std::memory_order_relaxed);
	return false;
}
[[nodiscard]] inline bool PanelTraceIsCompanion(uint64_t addr) noexcept {
	if (addr == 0) {
		return false;
	}
	for (uint64_t i = 0; i < kPanelCompanionCap; i++) {
		if (g_panel_companion_addrs[i].load(std::memory_order_relaxed) == addr) {
			return true;
		}
	}
	return false;
}
[[nodiscard]] inline uint64_t PanelTraceCompanionCount() noexcept {
	uint64_t count = 0;
	for (uint64_t i = 0; i < kPanelCompanionCap; i++) {
		count += g_panel_companion_addrs[i].load(std::memory_order_relaxed) != 0
		             ? 1u
		             : 0u;
	}
	return count;
}

// Board-composite g177 registry (#308 g177dump308): #307 branch 2 -- the
// board_composite draw (pshash 0xf6d59530ca065410, tex_count=10)
// samples a NEW 1024x1024 texture at slot 0, guest fmt 177 =
// Prospero::BufferFormat::kBc5UNorm (gpu_defs.h; host
// vk::Format::eBc5UnormBlock, vulkanCommon.cpp), besides the
// acquitted companion g174 s5 and panel g56 s6. Census: 2
// board_tex lines (ep1 0x12d1d0a000, ep3 0x12e390a000), same
// pshash both games; shape alone names 2057 census appearances /
// hundreds of addresses, so registration requires extent + guest
// fmt + slot 0 co-bound on a board_tex + non-panel-RT draw with
// that pshash -- never address or shape alone. Census stays live,
// so pshash/slot drift is diagnosable, not silent. Inline
// variables (the #307 episode-publish pattern), not extern: no
// experiments.cpp change, push stays 3 files. Cap 4, lock-free CAS
// claim like the companion registry; companion registry unchanged.
inline constexpr uint64_t kPanelG177Cap         = 4;
inline constexpr uint64_t kPanelG177BoardPshash = 0xf6d59530ca065410ull;
[[nodiscard]] constexpr bool PanelTraceG177Candidate(uint32_t guest_fmt,
                                                     uint32_t width,
                                                     uint32_t height,
                                                     int64_t  slot) noexcept {
	return guest_fmt == 177u && width == 1024u && height == 1024u && slot == 0;
}
[[nodiscard]] constexpr bool PanelTraceG177RegisterWanted(
    bool board_tex, bool has_nonpanel_rt, uint64_t ps_hash) noexcept {
	return board_tex && has_nonpanel_rt && ps_hash == kPanelG177BoardPshash;
}
inline std::atomic<uint64_t> g_panel_g177_addrs[kPanelG177Cap] {};
inline std::atomic<uint64_t> g_panel_g177_refused {0};
inline bool PanelTraceRegisterG177(uint64_t addr, bool& is_new_out) noexcept {
	is_new_out = false;
	if (addr == 0) {
		return false;
	}
	for (uint64_t i = 0; i < kPanelG177Cap; i++) {
		if (g_panel_g177_addrs[i].load(std::memory_order_relaxed) == addr) {
			return true;
		}
	}
	for (uint64_t i = 0; i < kPanelG177Cap; i++) {
		uint64_t expected = 0;
		if (g_panel_g177_addrs[i].compare_exchange_strong(
		        expected, addr, std::memory_order_relaxed)) {
			is_new_out = true;
			return true;
		}
		if (expected == addr) {
			return true;
		}
	}
	g_panel_g177_refused.fetch_add(1, std::memory_order_relaxed);
	return false;
}
[[nodiscard]] inline bool PanelTraceIsG177(uint64_t addr) noexcept {
	if (addr == 0) {
		return false;
	}
	for (uint64_t i = 0; i < kPanelG177Cap; i++) {
		if (g_panel_g177_addrs[i].load(std::memory_order_relaxed) == addr) {
			return true;
		}
	}
	return false;
}
[[nodiscard]] inline uint64_t PanelTraceG177Count() noexcept {
	uint64_t count = 0;
	for (uint64_t i = 0; i < kPanelG177Cap; i++) {
		count += g_panel_g177_addrs[i].load(std::memory_order_relaxed) != 0
		             ? 1u
		             : 0u;
	}
	return count;
}

// Board-composite g71/g62 registries (#311 outfix348;
// registries unchanged from #310): #309
// branch 2 -- g177 dumps are flat neutral BC5 (all 7 pixel-
// identical R=G=128), so panel (#304), companion (#306) and g177
// are acquitted; boards 119 defective / 0 clean. The remaining
// textures sampled by the board_composite draw (pshash
// 0xf6d59530ca065410, tex_count=10) are g62 64x4 guest fmt 62
// (k32_32UInt, gpu_defs.h; host eR32G32Uint) at slot 1 and two
// g71 128x128 guest fmt 71 (k16_16_16_16Float; host
// eR16G16B16A16Sfloat) at slots 2 and 9 (census #307, addresses
// stable across #307/#308: g62 0x1186a60000, g71 0x11b4000000 +
// 0x1186d80000). Registration requires extent + guest fmt + slot
// co-bound on a board_tex + non-panel-RT draw with that pshash --
// never address or shape alone (128x128 RGBA16F shape alone is
// common in scene binds). Inline registries cap 4 each, lock-free
// CAS claim like the companion/g177 registries; census stays
// live so pshash/slot drift is diagnosable, not silent.
inline constexpr uint64_t kPanelG71G62BoardPshash = 0xf6d59530ca065410ull;
[[nodiscard]] constexpr bool PanelTraceG71Candidate(uint32_t guest_fmt,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    int64_t  slot) noexcept {
	return guest_fmt == 71u && width == 128u && height == 128u &&
	       (slot == 2 || slot == 9);
}
[[nodiscard]] constexpr bool PanelTraceG62Candidate(uint32_t guest_fmt,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    int64_t  slot) noexcept {
	return guest_fmt == 62u && width == 64u && height == 4u && slot == 1;
}
[[nodiscard]] constexpr bool PanelTraceG71G62RegisterWanted(
    bool board_tex, bool has_nonpanel_rt, uint64_t ps_hash) noexcept {
	return board_tex && has_nonpanel_rt && ps_hash == kPanelG71G62BoardPshash;
}
struct PanelTraceAddrRegistry {
	static constexpr uint64_t kCap = 4;
	std::atomic<uint64_t>     addrs[kCap] {};
	std::atomic<uint64_t>     refused {0};
	bool Register(uint64_t addr, bool& is_new_out) noexcept {
		is_new_out = false;
		if (addr == 0) {
			return false;
		}
		for (uint64_t i = 0; i < kCap; i++) {
			if (addrs[i].load(std::memory_order_relaxed) == addr) {
				return true;
			}
		}
		for (uint64_t i = 0; i < kCap; i++) {
			uint64_t expected = 0;
			if (addrs[i].compare_exchange_strong(expected, addr,
			                                     std::memory_order_relaxed)) {
				is_new_out = true;
				return true;
			}
			if (expected == addr) {
				return true;
			}
		}
		refused.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	[[nodiscard]] bool Contains(uint64_t addr) const noexcept {
		if (addr == 0) {
			return false;
		}
		for (uint64_t i = 0; i < kCap; i++) {
			if (addrs[i].load(std::memory_order_relaxed) == addr) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] uint64_t Count() const noexcept {
		uint64_t count = 0;
		for (uint64_t i = 0; i < kCap; i++) {
			count += addrs[i].load(std::memory_order_relaxed) != 0 ? 1u : 0u;
		}
		return count;
	}
	[[nodiscard]] uint64_t Refused() const noexcept {
		return refused.load(std::memory_order_relaxed);
	}
};
inline PanelTraceAddrRegistry g_panel_g71_registry;
inline PanelTraceAddrRegistry g_panel_g62_registry;
inline bool PanelTraceRegisterG71(uint64_t addr, bool& is_new_out) noexcept {
	return g_panel_g71_registry.Register(addr, is_new_out);
}
[[nodiscard]] inline bool PanelTraceIsG71(uint64_t addr) noexcept {
	return g_panel_g71_registry.Contains(addr);
}
[[nodiscard]] inline uint64_t PanelTraceG71Count() noexcept {
	return g_panel_g71_registry.Count();
}
inline bool PanelTraceRegisterG62(uint64_t addr, bool& is_new_out) noexcept {
	return g_panel_g62_registry.Register(addr, is_new_out);
}
[[nodiscard]] inline bool PanelTraceIsG62(uint64_t addr) noexcept {
	return g_panel_g62_registry.Contains(addr);
}
[[nodiscard]] inline uint64_t PanelTraceG62Count() noexcept {
	return g_panel_g62_registry.Count();
}

// Board-composite g62 draw-request witness (#312 outfix348):
// #311 branch -- g62 (64x4 fmt62 s1, image_id 27:1, desc_type
// Texture in the draw tex list) produced ZERO cache lines in
// 150 min while board_composite draws sampled it, so its
// binding is resolved upstream of TextureCache::FindTexture
// (descriptor/view-cache memo) and never re-enters it at
// texture or storage bind. The draw TU provably sees g62 on
// every board_composite draw (register line + tex list); the
// cache TU provably enters FindTexture (g71/panel binds). So
// the draw TU bumps this counter at a bounded cadence on
// board_composite occurrences with a g62 entry, and the cache
// TU polls it at FindTexture entry (m_lock held), scans its
// slot images for the registered g62 address, refreshes and
// hashes/dumps it at the new bind_draw point through the
// unchanged g62 throttle/first-16/burst/mip0-copy machinery.
// Cadence: milestones 1,2,4,8,16,64,256,1024 board draws,
// then every 4096th (#311 board_composite dedup suppressed
// 6.14M, so ~1500 requests/session expected); serve cap 2048
// bounds cache-side scans whatever the draw rate. Inline
// atomics, no experiments.cpp change, push stays 3 files.
inline constexpr uint64_t kPanelG62DrawServeCap = 2048;
[[nodiscard]] constexpr bool PanelTraceG62DrawRequestDue(uint64_t occ) noexcept {
	if (occ == 0) {
		return false;
	}
	if (occ % 4096u == 0) {
		return true;
	}
	for (const uint64_t milestone: {1ull, 2ull, 4ull, 8ull, 16ull, 64ull, 256ull, 1024ull}) {
		if (occ == milestone) {
			return true;
		}
	}
	return false;
}
[[nodiscard]] constexpr bool PanelTraceG62DrawServeWanted(uint64_t requests,
                                                          uint64_t served) noexcept {
	return requests > served && served < kPanelG62DrawServeCap;
}
inline std::atomic<uint64_t> g_panel_g62_draw_requests {0};
// #313 branch-3 fix: #312 drawpoll served 1-16 all found=0
// while drawaudit named image_id 27:1, so the address+shape
// slot scan is dead for an unnamed reason (stored address /
// guest format / extent differing from the draw descriptor,
// or the image absent from the slot table). The draw TU now
// also publishes the g62 entry's image_id, packed
// (generation << 32 | index; TexEntry id_index/id_generation
// are uint32; 0 = none published), at request-due only
// (same cadence as the counter, never per draw) and outside
// the drawaudit cap, before the request bump. Ordering: the
// packed store is release, the counter bump acq_rel, and
// the cache side loads the counter then the packed id,
// acquire -- a count+payload pair needs it or a serve can
// run against a stale/zero id. Latest-wins if the id ever
// changes mid-session; drawpoll logs want_id so drift vs
// drawaudit is visible.
[[nodiscard]] constexpr uint64_t PanelTracePackG62DrawImageId(
    uint32_t index, uint32_t generation) noexcept {
	return (static_cast<uint64_t>(generation) << 32u) |
	       static_cast<uint64_t>(index);
}
[[nodiscard]] constexpr uint32_t PanelTraceG62DrawImageIdIndex(
    uint64_t packed) noexcept {
	return static_cast<uint32_t>(packed);
}
[[nodiscard]] constexpr uint32_t PanelTraceG62DrawImageIdGeneration(
    uint64_t packed) noexcept {
	return static_cast<uint32_t>(packed >> 32u);
}
inline std::atomic<uint64_t> g_panel_g62_draw_image_id {0};
inline void PanelTracePublishG62DrawImageId(uint32_t index,
                                            uint32_t generation) noexcept {
	g_panel_g62_draw_image_id.store(
	    PanelTracePackG62DrawImageId(index, generation),
	    std::memory_order_release);
}
[[nodiscard]] inline uint64_t PanelTraceG62DrawImageId() noexcept {
	return g_panel_g62_draw_image_id.load(std::memory_order_acquire);
}
inline uint64_t PanelTraceRequestG62Draw() noexcept {
	return g_panel_g62_draw_requests.fetch_add(1, std::memory_order_acq_rel) + 1;
}
[[nodiscard]] inline uint64_t PanelTraceG62DrawRequests() noexcept {
	return g_panel_g62_draw_requests.load(std::memory_order_acquire);
}

// Board episode publish (#307 composite census): #306 branch 6(e) --
// companion dumps landed but hold a halftone dot-grid, no leaders
// rows; panel acquitted #304. Names render, so the final board image
// is built from a surface neither dump holds. The draw TU censuses
// draws into the board_composite render target during accepted board
// episodes (all pixel textures, not just BC3/panel) plus an always-on
// crest tier. Episode state lives in the cache TU (trigger poll on
// board/companion bind_tex); on accept it publishes (episode, accept
// steady-clock ms) here and the draw TU reads the window
// accept..accept+10000 ms (= kBurstExpiryMs). Inline variables, not
// extern: no experiments.cpp change, push stays 3 files. Log-only;
// PanelTraceProbe bit 61 gates both sides, KYTY_PANELTRACE=0 kills it.
inline std::atomic<uint64_t> g_panel_episode_id {0};
inline std::atomic<int64_t>  g_panel_episode_accept_ms {-1};
inline void PanelTracePublishEpisode(uint64_t episode, int64_t accept_ms) noexcept {
	// #315: accept_ms first, episode id release -- a reader that
	// acquire-loads the new id is guaranteed the matching
	// accept_ms (the g62 episode force must never expire-mark a
	// new episode read against a stale accept_ms).
	g_panel_episode_accept_ms.store(accept_ms, std::memory_order_relaxed);
	g_panel_episode_id.store(episode, std::memory_order_release);
}
// #315: consistent (episode, accept_ms) snapshot, acquire pair
// with the release publish above.
inline void PanelTraceEpisodeSnapshot(uint64_t& episode_out,
                                      int64_t&  accept_ms_out) noexcept {
	episode_out   = g_panel_episode_id.load(std::memory_order_acquire);
	accept_ms_out = g_panel_episode_accept_ms.load(std::memory_order_relaxed);
}
// True inside the published episode window; episode_out always carries
// the last published episode (0 = none yet) so crest-tier lines outside
// a window still name the nearest episode.
[[nodiscard]] inline bool PanelTraceEpisodeWindow(int64_t now_ms,
                                                  uint64_t& episode_out) noexcept {
	int64_t accept_ms        = -1;
	PanelTraceEpisodeSnapshot(episode_out, accept_ms);
	return episode_out != 0 && accept_ms >= 0 && now_ms >= accept_ms &&
	       now_ms - accept_ms <= 10000;
}

// Force-magenta per-draw bisect (#329 outfix348): boards 196
// defective / 0 clean, #247 daily, cause unproven. #328 V1 was
// silent (config correct, fire=0/refuse=0, 832x112 extent never
// logged), which cannot separate "selector never landed" from
// "landed but not sampled" -- so V2 (same selector, same episode
// gate) is not walked. #329 arms magenta from boot (strips may
// render once and be reused), widens the RT selector to strip
// shape, and censuses near misses so silence is informative.
// Selector is env-keyed so variants need no rebuild:
// KYTY_MAGENTA_MODE 0=off 1=base 2=depth/stencil/scissor-off
// 3=cull-off 4=viewport-full (#330 arms),
// KYTY_MAGENTA_PS hex, KYTY_MAGENTA_RT WxH|strip|any,
// KYTY_MAGENTA_INDEX exact|>=N|any, KYTY_MAGENTA_ORDINAL all|N
// (per flip), KYTY_MAGENTA_GATE 0=ungated (default) 1=episode
// window, KYTY_MAGENTA_CENSUS 0=off 1=on (default),
// KYTY_MAGENTA_WITNESS 0=off 1=on (default, #330),
// KYTY_MAGENTA_SAMPLE_FORMAT decimal guest format (optional g
// prefix, e.g. 182) and/or KYTY_MAGENTA_SAMPLE_SIZE WxH (#331
// g182 crest paint): fire iff RT matches and any ps_img[k]
// sampled texture matches; PS (or PS=any) / INDEX default to
// wildcard only when unset with a sample selector set.
// KYTY_MAGENTA_PANELCENSUS 0=off (default) 1=on (#332 widened
// panel census: every draw into the 1440x1232 panel, any PS/VS,
// distinct-signature first-sight over ALL ps_img + table_images
// bindings; log-only, arm runs MODE=0 so nothing paints).
// KYTY_MAGENTA_WRITERCENSUS 0=off (default) 1=on (#333 widened
// writer census: every writer to 1440x1232/832x112/1440x112/
// 196x100 from session start -- draws, depth-copy, resolve,
// cache copy/clear/upload/materialize/refresh/storage/gpu-mark,
// refused lanes; rings dumped on episode publish; log-only).
// KYTY_MAGENTA_FRAMEWITNESS 0=off (default) 1=on (#334 geometry-
// selected frame witness: EVERY draw, no dedup, into 832x112 /
// 1440x112 / 1440x1232 / 196x100 / screen RT for one full frame
// per board episode, up to 3; compact records + raw buffer bytes
// to KYTY_MAGENTA_FRAMEWITNESS_FILE; log/dump only, MODE=0).
// #340: screen lane (3) records keep raw bytes + descriptor
// dump too (was header+binds only); kByteCap 96 -> 384 MiB.
// KYTY_MAGENTA_IOCENSUS 0=off (default) 1=on (#339 passive
// I/O + completion census: AMPR resolve/read/event failures,
// short reads, KernelOpen/KernelStat failures, submit
// queued/completed, plate-slot non-placeholder binds; capped
// printf detail + 60 s summary; log-only, nothing paints).
// #345: detail caps resolve/open 1024, read 512 deduped by
// class+path, path tables 2048, suppressed/path_overflow in
// the summary (#339 caps exhausted at boot, later unique
// failures unclassified).
// KYTY_MAGENTA_PLATESUB 0=off (default) 1=on (#337 plate
// substitution + g173 origin ledger: panel draws binding the
// g173 4x4 placeholder get opaque-magenta BC3 pattern bytes
// written to guest backing + host invalidate, rewrites
// counted; #336 proved the guest binds the placeholder into
// the sampled slot 1968/1968, so this tests whether the plate
// path reaches the screen at all).
// KYTY_MAGENTA_TEXSEEN 0=off (default) 1=on (#341 whole-
// session texture first-seen census: every prepared draw,
// vertex + pixel images/table_images, each NEW key (tex
// addr/format/extent, RT extent, ps/vs hash, stage/lane,
// board_active) to KYTY_MAGENTA_TEXSEEN_FILE; no hex,
// stdout config + 60 s summary only; log-only, MODE=0).
// KYTY_MAGENTA_FRAMECAP 0=off (default) 1=on (#342 visible-
// board frame capture: poll KYTY_MAGENTA_FRAMECAP_TRIGGER
// once per frame; on a new trigger appearance (harness
// LEADERS-F2 episode token) log EVERY prepared draw of the
// next 3 complete frames, no dedup, to
// KYTY_MAGENTA_FRAMECAP_FILE; cap 200000 lines + 64 MiB per
// capture, max 4 captures; stdout config + begin/end + 60 s
// summary only; log-only, MODE=0).
// KYTY_MAGENTA_PACKETCAP 0=off (default) 1=on (#343 packet
// disposition census in the framecap window: every guest
// draw packet into a board RT counted by disposition --
// prepared / refused subkind / depth-copy / resolve --
// non-prepared in-window packets one line each to
// KYTY_MAGENTA_PACKETCAP_FILE, cap 4096 lines/capture,
// counters exact past the cap; requires FRAMECAP=1).
// KYTY_MAGENTA_UICAP 0=off (default) 1=on (#343 UI quad
// capture: UI-ps draws into board extents append vertex
// descriptors + gathered drawn-vertex bytes + index bytes +
// VS/PS user_data + constant buffers to their framecap
// line, cap 1024 draws/capture + 16 KiB raw bytes/draw;
// requires FRAMECAP=1). KYTY_MAGENTA_UICAP_PS=<hex>
// overrides the UI ps (default ed2e822d43dfbb9c).
// KYTY_MAGENTA_TSCAN 0=off (default) 1=on (#346 reverse T#
// scan: square-BC 64..512 pixel-bind candidates in non-panel
// draws registered with address/format/T# words + one pixel
// dump for w<=256; at framecap capture end a side thread
// walks guest mappings matching the T# dword pattern for
// every candidate + placeholder/atlas controls + one fake
// base; KernelRead/Pread census ring + unresolved-stub
// per-name counts ride along; log-only, MODE=0, requires
// FRAMECAP=1 for the scan trigger).
// KYTY_MAGENTA_WWATCH 0=off (default) 1=on (#347 writer
// watch, Claude chat 7b017153: #346 reverse scan VOID on
// caps/churn, do not re-run pure scan with raised caps as
// primary. Learn the descriptor-ring cluster from UI-ps
// panel/strip desc table addresses, VirtualProtect up to 32
// ring pages PAGE_READONLY in bounded episodes, own VEH
// registered first logs writer RIP/regs/stack/source regs
// and single-steps to snapshot the written 32 B; tracker-
// owned pages are never restored RW (continue-search).
// Self-test scratch write at first arm; atlas-write control
// + placeholder writer are the verdict pair. Windows only;
// non-Windows prints unsupported and the gate cannot met.
// TSCAN rides as isolated passive rider with #346 cap fixes).
// KYTY_MAGENTA_BCAP 0=off (default) 1=on (#348 builder-
// source capture, Claude chat 392d04e2: #347 page-protect
// writer-watch VOID on tracker collision. DR0-DR3 execute
// breakpoints on the 4 confirmed guest store RIPs, every
// process thread incl. new ones, no code patch, no page-
// protection change, RF resume + TF snapshot; 5 s count-
// only pass then capture, hard rate cap disarms + voids.
// Last-write-per-destination ring; deepcap logo draws join
// exact slot addresses dc_desc_p_addr+sel*32. Windows
// only; mutually exclusive with WWATCH. WWATCH stays off).
// KYTY_MAGENTA_DEEPCAP 0=off (default) 1=on (#344 narrowed
// deep capture: UI-ps idx6 draws into strip 832x112 or panel
// 1440x1232 append EVERY buffer_source of every stage full
// untruncated hex with hash-verified per-capture dedup,
// VS/PS user_data + pointed 512 B descriptor tables, index
// values/vertex_offset, vb/attr descriptors; cap 512
// draws/capture, 128 KiB/source, 256 KiB unique raw/draw;
// requires FRAMECAP=1). #345 widens the index set to the
// logo-quad draws themselves: panel idx 6/24/30/42, strip
// idx 6/54/60/72/78/84/90/102 (idx6 = control).
// Code defaults
// keep the #328 icon-strip selector (ps ed2e822d, exact 832x112,
// index 6) except the gate; the arm sets its selector explicitly.
// Magenta counts only as a logo-shaped patch inside the logo
// slot; a row-wide flood is the icon quad acting as a mask/full-
// row quad (geometry/UV), not fragment proof.
struct MagentaConfig {
	uint32_t mode        = 1;
	uint64_t ps_hash     = 0xed2e822d43dfbb9cull;
	uint32_t rt_width    = 832;
	uint32_t rt_height   = 112;
	uint32_t rt_kind     = 0; // 0=exact WxH 1=strip shape 2=any
	int64_t  index_exact = 6;  // -1 = any
	int64_t  index_min   = 0;
	int64_t  ordinal     = -1; // -1 = every matching draw
	uint32_t gate        = 0;  // 0=ungated 1=episode window
	uint32_t census      = 1;
	uint32_t witness     = 1;
	uint32_t panel_census = 0;    // #332, default off
	uint32_t writer_census = 0;   // #333, default off
	uint32_t frame_witness = 0;   // #334, default off
	uint32_t plate_sub     = 0;   // #337, default off
	uint32_t tex_seen      = 0;   // #341, default off
	uint32_t frame_cap     = 0;   // #342, default off
	uint32_t packet_cap    = 0;   // #343, default off
	uint32_t ui_cap        = 0;   // #343, default off
	uint64_t ui_cap_ps     = 0xed2e822d43dfbb9cull; // #343 UI ps
	uint32_t deep_cap      = 0;   // #344, default off
	uint32_t tscan         = 0;   // #346, default off
	uint32_t wwatch        = 0;   // #347, default off
	uint32_t bcap          = 0;   // #348, default off
	bool     ps_any      = false; // PS=any, or sample selector + PS unset
	int64_t  sample_format = -1;  // -1 = no sampled-format selector
	uint32_t sample_width  = 0;   // 0 = no sampled-size selector
	uint32_t sample_height = 0;
	bool     parse_error = false;
};
[[nodiscard]] inline bool MagentaParseU64(const char* s, uint64_t& out,
                                          uint32_t base) noexcept {
	if (s == nullptr || *s == '\0') {
		return false;
	}
	if (base == 16 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
		s += 2;
		if (*s == '\0') {
			return false;
		}
	}
	uint64_t value = 0;
	for (; *s != '\0'; ++s) {
		uint32_t digit;
		if (*s >= '0' && *s <= '9') {
			digit = static_cast<uint32_t>(*s - '0');
		} else if (base == 16 && *s >= 'a' && *s <= 'f') {
			digit = static_cast<uint32_t>(*s - 'a') + 10u;
		} else if (base == 16 && *s >= 'A' && *s <= 'F') {
			digit = static_cast<uint32_t>(*s - 'A') + 10u;
		} else {
			return false;
		}
		if (digit >= base || value > (~uint64_t {0} - digit) / base) {
			return false;
		}
		value = value * base + digit;
	}
	out = value;
	return true;
}
[[nodiscard]] inline bool MagentaStrEq(const char* a, const char* b) noexcept {
	if (a == nullptr) {
		return false;
	}
	while (*a != '\0' && *a == *b) {
		++a;
		++b;
	}
	return *a == *b;
}
// Any malformed field fails safe: mode 0 + census 0 + parse_error,
// never a half-applied selector painting an unintended draw.
[[nodiscard]] inline MagentaConfig MagentaParseConfig(const char* mode_s,
                                                      const char* ps_s,
                                                      const char* rt_s,
                                                      const char* index_s,
                                                      const char* ordinal_s,
                                                      const char* gate_s,
                                                      const char* census_s,
                                                      const char* witness_s = nullptr,
                                                      const char* sample_format_s = nullptr,
                                                      const char* sample_size_s = nullptr,
                                                      const char* panelcensus_s = nullptr,
                                                      const char* writercensus_s = nullptr,
                                                      const char* framewitness_s = nullptr,
                                                      const char* platesub_s = nullptr,
                                                      const char* texseen_s = nullptr,
                                                      const char* framecap_s = nullptr,
                                                      const char* packetcap_s = nullptr,
                                                      const char* uicap_s = nullptr,
                                                      const char* uicapps_s = nullptr,
                                                      const char* deepcap_s = nullptr,
                                                      const char* tscan_s = nullptr,
                                                      const char* wwatch_s = nullptr,
                                                      const char* bcap_s = nullptr) noexcept {
	MagentaConfig cfg;
	uint64_t      value = 0;
	if (mode_s != nullptr) {
		if (!MagentaParseU64(mode_s, value, 10) || value > 4) {
			cfg.parse_error = true;
		} else {
			cfg.mode = static_cast<uint32_t>(value);
		}
	}
	if (ps_s != nullptr) {
		if (MagentaStrEq(ps_s, "any")) {
			cfg.ps_any = true;
		} else if (!MagentaParseU64(ps_s, value, 16) || value == 0) {
			cfg.parse_error = true;
		} else {
			cfg.ps_hash = value;
		}
	}
	if (rt_s != nullptr) {
		if (MagentaStrEq(rt_s, "strip")) {
			cfg.rt_kind = 1;
		} else if (MagentaStrEq(rt_s, "any")) {
			cfg.rt_kind = 2;
		} else {
			uint64_t w = 0;
			bool     ok = false;
			for (const char* p = rt_s; *p != '\0'; ++p) {
				if (*p == 'x' || *p == 'X') {
					char head[16] = {};
					const auto n  = static_cast<uint64_t>(p - rt_s);
					if (n != 0 && n < sizeof(head)) {
						for (uint64_t i = 0; i < n; i++) {
							head[i] = rt_s[i];
						}
						ok = MagentaParseU64(head, w, 10) &&
						     MagentaParseU64(p + 1, value, 10);
					}
					break;
				}
			}
			if (!ok || w == 0 || value == 0 || w > 16384 || value > 16384) {
				cfg.parse_error = true;
			} else {
				cfg.rt_kind   = 0;
				cfg.rt_width  = static_cast<uint32_t>(w);
				cfg.rt_height = static_cast<uint32_t>(value);
			}
		}
	}
	if (index_s != nullptr) {
		if (MagentaStrEq(index_s, "any")) {
			cfg.index_exact = -1;
			cfg.index_min   = 0;
		} else if (index_s[0] == '>' && index_s[1] == '=') {
			if (!MagentaParseU64(index_s + 2, value, 10) || value > 1000000) {
				cfg.parse_error = true;
			} else {
				cfg.index_exact = -1;
				cfg.index_min   = static_cast<int64_t>(value);
			}
		} else if (!MagentaParseU64(index_s, value, 10) || value > 1000000) {
			cfg.parse_error = true;
		} else {
			cfg.index_exact = static_cast<int64_t>(value);
			cfg.index_min   = 0;
		}
	}
	if (ordinal_s != nullptr) {
		if (MagentaStrEq(ordinal_s, "all")) {
			cfg.ordinal = -1;
		} else if (!MagentaParseU64(ordinal_s, value, 10) || value > 100000) {
			cfg.parse_error = true;
		} else {
			cfg.ordinal = static_cast<int64_t>(value);
		}
	}
	if (gate_s != nullptr) {
		if (!MagentaParseU64(gate_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.gate = static_cast<uint32_t>(value);
		}
	}
	if (census_s != nullptr) {
		if (!MagentaParseU64(census_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.census = static_cast<uint32_t>(value);
		}
	}
	if (witness_s != nullptr) {
		if (!MagentaParseU64(witness_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.witness = static_cast<uint32_t>(value);
		}
	}
	if (sample_format_s != nullptr) {
		const char* s = sample_format_s;
		if (*s == 'g' || *s == 'G') {
			++s;
		}
		if (!MagentaParseU64(s, value, 10) || value == 0 || value > 4095) {
			cfg.parse_error = true;
		} else {
			cfg.sample_format = static_cast<int64_t>(value);
		}
	}
	if (sample_size_s != nullptr) {
		uint64_t w = 0;
		bool     ok = false;
		for (const char* p = sample_size_s; *p != '\0'; ++p) {
			if (*p == 'x' || *p == 'X') {
				char head[16] = {};
				const auto n  = static_cast<uint64_t>(p - sample_size_s);
				if (n != 0 && n < sizeof(head)) {
					for (uint64_t i = 0; i < n; i++) {
						head[i] = sample_size_s[i];
					}
					ok = MagentaParseU64(head, w, 10) &&
					     MagentaParseU64(p + 1, value, 10);
				}
				break;
			}
		}
		if (!ok || w == 0 || value == 0 || w > 16384 || value > 16384) {
			cfg.parse_error = true;
		} else {
			cfg.sample_width  = static_cast<uint32_t>(w);
			cfg.sample_height = static_cast<uint32_t>(value);
		}
	}
	if (panelcensus_s != nullptr) {
		if (!MagentaParseU64(panelcensus_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.panel_census = static_cast<uint32_t>(value);
		}
	}
	if (writercensus_s != nullptr) {
		if (!MagentaParseU64(writercensus_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.writer_census = static_cast<uint32_t>(value);
		}
	}
	if (framewitness_s != nullptr) {
		if (!MagentaParseU64(framewitness_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.frame_witness = static_cast<uint32_t>(value);
		}
	}
	if (platesub_s != nullptr) {
		if (!MagentaParseU64(platesub_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.plate_sub = static_cast<uint32_t>(value);
		}
	}
	if (texseen_s != nullptr) {
		if (!MagentaParseU64(texseen_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.tex_seen = static_cast<uint32_t>(value);
		}
	}
	if (framecap_s != nullptr) {
		if (!MagentaParseU64(framecap_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.frame_cap = static_cast<uint32_t>(value);
		}
	}
	if (packetcap_s != nullptr) {
		if (!MagentaParseU64(packetcap_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.packet_cap = static_cast<uint32_t>(value);
		}
	}
	if (uicap_s != nullptr) {
		if (!MagentaParseU64(uicap_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.ui_cap = static_cast<uint32_t>(value);
		}
	}
	if (uicapps_s != nullptr) {
		if (!MagentaParseU64(uicapps_s, value, 16) || value == 0) {
			cfg.parse_error = true;
		} else {
			cfg.ui_cap_ps = value;
		}
	}
	if (deepcap_s != nullptr) {
		if (!MagentaParseU64(deepcap_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.deep_cap = static_cast<uint32_t>(value);
		}
	}
	if (tscan_s != nullptr) {
		if (!MagentaParseU64(tscan_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.tscan = static_cast<uint32_t>(value);
		}
	}
	if (wwatch_s != nullptr) {
		if (!MagentaParseU64(wwatch_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.wwatch = static_cast<uint32_t>(value);
		}
	}
	if (bcap_s != nullptr) {
		if (!MagentaParseU64(bcap_s, value, 10) || value > 1) {
			cfg.parse_error = true;
		} else {
			cfg.bcap = static_cast<uint32_t>(value);
		}
	}
	// BCAP + WWATCH both own EXCEPTION_SINGLE_STEP.
	if (cfg.bcap != 0 && cfg.wwatch != 0) {
		cfg.parse_error = true;
	}
	// Sample selector + PS/INDEX env unset = wildcard PS/index
	// (the g182 arm sets neither); explicit PS/INDEX is respected.
	if (cfg.sample_format >= 0 || cfg.sample_width != 0) {
		if (ps_s == nullptr) {
			cfg.ps_any = true;
		}
		if (index_s == nullptr) {
			cfg.index_exact = -1;
			cfg.index_min   = 0;
		}
	}
	if (cfg.parse_error) {
		cfg.mode         = 0;
		cfg.census       = 0;
		cfg.witness      = 0;
		cfg.panel_census  = 0;
		cfg.writer_census = 0;
		cfg.frame_witness = 0;
		cfg.plate_sub     = 0;
		cfg.tex_seen      = 0;
		cfg.frame_cap     = 0;
		cfg.packet_cap    = 0;
		cfg.ui_cap        = 0;
		cfg.deep_cap      = 0;
		cfg.tscan         = 0;
		cfg.wwatch        = 0;
		cfg.bcap          = 0;
	}
	return cfg;
}
// Strip shape: a leader-row-class surface (832x112) and the other
// logged strip extents (1024x64, 3904x128, 2864x128, 2048x128)
// match; the 1440x1232 canvas and scene RTs do not.
[[nodiscard]] inline constexpr bool MagentaRtStripShape(uint32_t rt_width,
                                                        uint32_t rt_height) noexcept {
	return rt_height != 0 && rt_height <= 256 &&
	       static_cast<uint64_t>(rt_width) >= 4ull * rt_height;
}
[[nodiscard]] inline constexpr bool MagentaRtMatches(const MagentaConfig& cfg,
                                                     uint32_t rt_width,
                                                     uint32_t rt_height) noexcept {
	if (cfg.rt_kind == 1) {
		return MagentaRtStripShape(rt_width, rt_height);
	}
	if (cfg.rt_kind == 2) {
		return true;
	}
	return rt_width == cfg.rt_width && rt_height == cfg.rt_height;
}
enum MagentaMatchResult : int {
	MagentaNo       = 0,
	MagentaYes      = 1,
	MagentaRefuseMrt = 2, // magenta FS writes location 0 only
};
[[nodiscard]] inline constexpr bool
MagentaSampleActive(const MagentaConfig& cfg) noexcept {
	return cfg.sample_format >= 0 || cfg.sample_width != 0;
}
// One ps_img[k] sampled texture vs the sample selector. Fields
// are binding.desc.info.guest_format / extent.width/height in
// the draw TU (same fields the census s4/s5 read uses).
[[nodiscard]] inline constexpr bool
MagentaSampleTexMatches(const MagentaConfig& cfg, uint32_t guest_format,
                        uint32_t width, uint32_t height) noexcept {
	if (cfg.sample_format >= 0 &&
	    static_cast<int64_t>(guest_format) != cfg.sample_format) {
		return false;
	}
	if (cfg.sample_width != 0 &&
	    (width != cfg.sample_width || height != cfg.sample_height)) {
		return false;
	}
	return MagentaSampleActive(cfg);
}
// #337 plate substitution core (pure, fixture-pinned). Panel
// draw = PS ed2e822d43dfbb9c into the 1440x1232 panel RT;
// plate texture = guest_format 173 (kBc3UNorm, gpu_defs.h) at
// 4x4. BC3 pattern block (16 B): alpha endpoints FF FF with
// all-zero 3-bit indices (every texel alpha = endpoint0 =
// 255), RGB565 endpoints 0xF81F/0xF81F with all-zero 2-bit
// indices (every texel = endpoint0 = R31 G0 B31 magenta) --
// all 16 texels opaque magenta, decoder-checked in fixture.
inline constexpr uint64_t kPlateSubPsHash   = 0xed2e822d43dfbb9cull;
inline constexpr uint32_t kPlateSubRtWidth  = 1440;
inline constexpr uint32_t kPlateSubRtHeight = 1232;
inline constexpr uint32_t kPlateSubFormat   = 173; // kBc3UNorm
inline constexpr uint64_t kPlateSubBytes    = 16;  // one BC3 block
inline constexpr uint8_t  kPlateSubPattern[16] = {
    0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x1f, 0xf8, 0x1f, 0xf8, 0x00, 0x00, 0x00, 0x00};
[[nodiscard]] inline constexpr bool PlateSubWanted(
    const MagentaConfig& cfg, uint64_t ps_hash, uint32_t rt_width,
    uint32_t rt_height) noexcept {
	return cfg.plate_sub != 0 && !cfg.parse_error &&
	       ps_hash == kPlateSubPsHash &&
	       rt_width == kPlateSubRtWidth &&
	       rt_height == kPlateSubRtHeight;
}
[[nodiscard]] inline constexpr bool PlateSubTexMatches(
    uint32_t guest_format, uint32_t width, uint32_t height,
    uint64_t size) noexcept {
	return guest_format == kPlateSubFormat && width == 4 &&
	       height == 4 && size >= kPlateSubBytes;
}
[[nodiscard]] inline constexpr bool PlateSubPatternMatches(
    const uint8_t* bytes) noexcept {
	if (bytes == nullptr) {
		return false;
	}
	for (uint64_t i = 0; i < kPlateSubBytes; i++) {
		if (bytes[i] != kPlateSubPattern[i]) {
			return false;
		}
	}
	return true;
}
// g173 origin ledger: counters always, detail capped. seen =
// plate bindings on wanted panel draws; substituted = pattern
// written + readback-verified + invalidated; rewritten =
// substitutions at an address already substituted once whose
// guest bytes no longer held the pattern (guest rewrote it
// between panel draws); already = pattern still in place;
// read_fail/write_fail/refused name instrument faults, never
// board evidence. Distinct addresses capped at 64 (overflow
// counted; substitution itself is never capped).
struct PlateSubState {
	static constexpr uint32_t kAddrCap   = 64;
	static constexpr uint32_t kDetailCap = 64;
	uint64_t addrs[kAddrCap] {};
	uint32_t addr_count    = 0;
	uint64_t addr_overflow = 0;
	uint64_t seen          = 0;
	uint64_t substituted   = 0;
	uint64_t rewritten     = 0;
	uint64_t already       = 0;
	uint64_t read_fail     = 0;
	uint64_t write_fail    = 0;
	uint64_t refused       = 0;
	uint32_t detail_logged = 0;
	int64_t  last_summary_ms = -1;
	// 1 = newly registered, 0 = already known, 2 = cap full.
	int RegisterAddr(uint64_t addr) noexcept {
		for (uint32_t i = 0; i < addr_count; i++) {
			if (addrs[i] == addr) {
				return 0;
			}
		}
		if (addr_count >= kAddrCap) {
			++addr_overflow;
			return 2;
		}
		addrs[addr_count++] = addr;
		return 1;
	}
	[[nodiscard]] bool KnownAddr(uint64_t addr) const noexcept {
		for (uint32_t i = 0; i < addr_count; i++) {
			if (addrs[i] == addr) {
				return true;
			}
		}
		return false;
	}
	// Detail line budget: first kDetailCap substitutions.
	bool OfferDetail() noexcept {
		if (detail_logged >= kDetailCap) {
			return false;
		}
		++detail_logged;
		return true;
	}
	void NoteSubstituted(bool was_rewrite) noexcept {
		++substituted;
		if (was_rewrite) {
			++rewritten;
		}
	}
	// Summary at most every 60 s; first call arms the clock.
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
// #338 plate force-upload + host readback core (pure,
// fixture-pinned). #337 was inconclusive: guest backing held
// the pattern all session, but the upload source
// (BufferCache::ObtainBufferForImage) may have served stale
// cached Buffer bytes -- already= proved guest memory only.
// Force predicate: env on, g173 4x4, LinearSize holding at
// least one BC3 block and at most kPlateForceMaxBytes (a 4x4
// BC3 linear image is 16 B per layer/level slice; 64 KiB is
// far above any sane plate shape and bounds the staging
// allocation). Pattern fill repeats the 16 B block over the
// whole staging buffer, partial tail included.
inline constexpr uint64_t kPlateForceMaxBytes = 65536;
[[nodiscard]] inline constexpr bool PlateForceUploadMatches(
    bool env_on, uint32_t guest_format, uint32_t width,
    uint32_t height, uint64_t linear_size) noexcept {
	return env_on && guest_format == kPlateSubFormat &&
	       width == 4 && height == 4 &&
	       linear_size >= kPlateSubBytes &&
	       linear_size <= kPlateForceMaxBytes;
}
inline bool PlateFillPattern(uint8_t* dst, uint64_t size) noexcept {
	if (dst == nullptr || size == 0) {
		return false;
	}
	for (uint64_t i = 0; i < size; i++) {
		dst[i] = kPlateSubPattern[i % kPlateSubBytes];
	}
	return true;
}
// Forced-upload ledger: counters always, detail capped.
// forced_uploads = uploads whose bytes were replaced by the
// pattern (gate needs >0); refused = g173 4x4 shape matches
// whose LinearSize was out of bounds (normal upload ran;
// instrument fault if it dominates). First 16 detail lines
// per class + 60 s summary.
struct PlateForceState {
	static constexpr uint32_t kDetailCap = 16;
	uint64_t forced_uploads = 0;
	uint64_t refused        = 0;
	uint32_t detail_logged  = 0;
	uint32_t refused_logged = 0;
	int64_t  last_summary_ms = -1;
	void NoteForced() noexcept { ++forced_uploads; }
	bool OfferDetail() noexcept {
		if (detail_logged >= kDetailCap) {
			return false;
		}
		++detail_logged;
		return true;
	}
	bool NoteRefused() noexcept {
		++refused;
		if (refused_logged >= kDetailCap) {
			return false;
		}
		++refused_logged;
		return true;
	}
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
// Host readback witness at the texture-bind point: first
// kFirstCap plate binds are read, then every kStride-th bind
// (change detection needs a read; logging is first-cap +
// on-hash-change, decided in the deferred host op via
// ShouldLog). #337 seen=12672 plate binds/session bounds
// reads at 8 + 12672/1024 = 21. Refusals (msaa, dirty,
// base_level != 0, map fail) are counted, never silent.
struct PlateHostReadbackState {
	static constexpr uint64_t kFirstCap = 8;
	static constexpr uint64_t kStride   = 1024;
	static constexpr uint32_t kSkipCap  = 16;
	uint64_t offers    = 0;
	uint64_t enqueued  = 0;
	uint64_t read_fail = 0;
	uint64_t refused   = 0;
	uint32_t skip_logged = 0;
	// True = enqueue a readback for this bind; enqueued is the
	// 1-based readback sequence number when true.
	bool Offer() noexcept {
		++offers;
		if (offers <= kFirstCap || offers % kStride == 0) {
			++enqueued;
			return true;
		}
		return false;
	}
	bool NoteSkip(bool is_read_fail) noexcept {
		if (is_read_fail) {
			++read_fail;
		} else {
			++refused;
		}
		if (skip_logged >= kSkipCap) {
			return false;
		}
		++skip_logged;
		return true;
	}
	[[nodiscard]] static constexpr bool ShouldLog(
	    uint64_t seq, uint64_t hash, uint64_t last_hash,
	    bool has_last) noexcept {
		return seq <= kFirstCap || !has_last || hash != last_hash;
	}
};
[[nodiscard]] inline constexpr bool PlateReadbackMatches(
    bool env_on, uint32_t guest_format, uint32_t width,
    uint32_t height, uint32_t base_level, uint32_t samples,
    uint32_t backing_samples, bool cpu_dirty,
    bool buffer_modified) noexcept {
	return env_on && guest_format == kPlateSubFormat &&
	       width == 4 && height == 4 && base_level == 0 &&
	       samples == 1 && backing_samples == 1 && !cpu_dirty &&
	       !buffer_modified;
}
// #339 passive I/O + completion census core (pure state,
// fixture-pinned; printing entry points below share one mutex
// across the AMPR, filesystem and draw TUs). #338 proved the
// plate path carries an opaque texture to the logo column, so
// the fault is upstream of the host image. An asset that never
// loads would explain the permanent placeholder: in libAmpr
// failures only reach LOGF and short reads are silent
// (ReadHostFileToGuest returns OK when the offset is past EOF
// or fewer bytes than requested were read). This census makes
// every such failure visible from boot, capped: event 50,
// slot 32 (missing sub-cap 8 so a flood of plate-less panel
// draws cannot starve a later non-placeholder line). Paths
// dedup on a 127-char truncation (longer paths sharing that
// prefix count as one). Slot rule: first g173 4x4 base on a
// plate-selector draw is the placeholder candidate; a
// different base, or a plate draw with no g173 4x4 binding,
// is a detail line. GPU-dirty T# state is not accessible at
// the draw hook in the staged source, so summaries print
// slot_dirty=na, never a guess. Env gate is exact "1" only;
// anything else is off.
// #345 detail dedup/reserve fix: #339 open_fail=628 with
// open_ok=2549 reads_ok=67910, but resolve/read/open detail
// caps and path tables were 200 and NoteOpen/NoteResolve
// checked the detail cap BEFORE registering the path, so the
// caps exhausted at boot and later unique failures were
// unclassified and uncounted (lane blind past boot); reads
// had no dedup at all. Now: resolve/open detail 1024 (above
// the #339 open_fail total, so every unique failing key logs
// even if all failures land at boot -- reserve by sizing),
// read detail 512 deduped by class+path (reads_ok volume
// stays summary-only), path tables 2048 entries (above the
// detail caps, so a suppressed unique still registers and
// its repeats dedup instead of inflating path_overflow),
// the path is
// registered before the detail-cap check, and unique
// first-seen failures suppressed by a cap are counted per
// lane (resolve/open/read_suppressed) with path_overflow in
// the 60 s summary, so a blind lane is visible, never
// silent. Detail lines carry t_ms + path; successes are
// summary-only (logging them would flood stdout).
[[nodiscard]] inline constexpr bool IoCensusEnvOn(
    const char* s) noexcept {
	return s != nullptr && s[0] == '1' && s[1] == '\0';
}
[[nodiscard]] inline bool IoCensusOn() noexcept {
	static const bool on =
	    IoCensusEnvOn(std::getenv("KYTY_MAGENTA_IOCENSUS"));
	return on;
}
[[nodiscard]] inline int64_t IoCensusNowMs() noexcept {
	return static_cast<int64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
}
enum IoCensusReadClass : uint32_t {
	IoReadOk    = 0,
	IoReadFail  = 1,
	IoReadShort = 2,
};
// Fail outranks short; size 0 / got 0 is ok; offset past EOF
// surfaces as result ok with got 0 < size, i.e. short.
[[nodiscard]] inline constexpr uint32_t IoCensusClassifyRead(
    int32_t result, uint64_t size, uint64_t got) noexcept {
	if (result != 0) {
		return IoReadFail;
	}
	return got < size ? IoReadShort : IoReadOk;
}
[[nodiscard]] inline constexpr bool IoCensusPlateDraw(
    uint64_t ps_hash, uint32_t rt_width,
    uint32_t rt_height) noexcept {
	return ps_hash == kPlateSubPsHash &&
	       rt_width == kPlateSubRtWidth &&
	       rt_height == kPlateSubRtHeight;
}
struct IoCensusState {
	static constexpr uint32_t kResolveDetailCap = 1024;
	static constexpr uint32_t kReadDetailCap    = 512;
	static constexpr uint32_t kOpenDetailCap    = 1024;
	static constexpr uint32_t kEventDetailCap   = 50;
	static constexpr uint32_t kSlotDetailCap    = 32;
	static constexpr uint32_t kSlotMissingCap   = 8;
	static constexpr uint32_t kPathCap          = 2048;
	static constexpr uint32_t kPathLen          = 128;
	static constexpr uint32_t kSlotAddrCap      = 32;
	uint64_t resolve_ok          = 0;
	uint64_t resolve_fail        = 0;
	uint64_t submits_queued      = 0;
	uint64_t submits_completed   = 0;
	uint64_t submits_rejected    = 0;
	uint64_t reads_ok            = 0;
	uint64_t reads_fail          = 0;
	uint64_t reads_short         = 0;
	uint64_t open_ok             = 0;
	uint64_t open_fail           = 0;
	uint64_t event_ok            = 0;
	uint64_t event_fail          = 0;
	uint64_t slot_seen           = 0;
	uint64_t slot_binds          = 0;
	uint64_t slot_nonplaceholder = 0;
	uint64_t slot_missing        = 0;
	uint64_t slot_placeholder    = 0;
	uint64_t path_overflow       = 0;
	uint64_t resolve_suppressed  = 0; // #345 unique, cap-full
	uint64_t read_suppressed     = 0;
	uint64_t open_suppressed     = 0;
	uint64_t slot_addr_overflow  = 0;
	uint64_t summaries           = 0;
	uint32_t resolve_logged      = 0;
	uint32_t read_logged         = 0;
	uint32_t open_logged         = 0;
	uint32_t event_logged        = 0;
	uint32_t slot_logged         = 0;
	uint32_t slot_missing_logged = 0;
	uint32_t resolve_path_count  = 0;
	uint32_t read_path_count     = 0; // #345 read dedup table
	uint32_t open_path_count     = 0;
	uint32_t slot_addr_count     = 0;
	int64_t  last_summary_ms     = -1;
	char     resolve_paths[kPathCap][kPathLen] {};
	char     read_paths[kPathCap][kPathLen] {};
	char     open_paths[kPathCap][kPathLen] {};
	uint64_t slot_addrs[kSlotAddrCap] {};
	// Truncated compare: stored holds at most kPathLen-1 chars.
	static bool PathEq(const char* stored,
	                   const char* path) noexcept {
		if (path == nullptr) {
			path = "<null>";
		}
		uint32_t i = 0;
		for (; i + 1 < kPathLen && stored[i] != '\0' &&
		       path[i] != '\0';
		     i++) {
			if (stored[i] != path[i]) {
				return false;
			}
		}
		return stored[i] == '\0' &&
		       (path[i] == '\0' || i + 1 >= kPathLen);
	}
	static void PathCopy(char* dst, const char* path) noexcept {
		if (path == nullptr) {
			path = "<null>";
		}
		uint32_t i = 0;
		for (; i + 1 < kPathLen && path[i] != '\0'; i++) {
			dst[i] = path[i];
		}
		dst[i] = '\0';
	}
	// True = first sight, stored. False = duplicate or full.
	bool OfferPath(char table[][kPathLen], uint32_t& count,
	               const char* path) noexcept {
		for (uint32_t i = 0; i < count; i++) {
			if (PathEq(table[i], path)) {
				return false;
			}
		}
		if (count >= kPathCap) {
			++path_overflow;
			return false;
		}
		PathCopy(table[count++], path);
		return true;
	}
	// Note* return true when the caller should print detail.
	bool NoteResolve(bool ok, const char* path) noexcept {
		if (ok) {
			++resolve_ok;
			return false;
		}
		++resolve_fail;
		// #345: register first; a unique path suppressed by
		// the detail cap is counted, never silently dropped.
		if (!OfferPath(resolve_paths, resolve_path_count, path)) {
			return false; // duplicate or table full (counted)
		}
		if (resolve_logged >= kResolveDetailCap) {
			++resolve_suppressed;
			return false;
		}
		++resolve_logged;
		return true;
	}
	// #345: deduped by class+path (was: first 200 failures,
	// no dedup, so a boot flood starved every later path).
	bool NoteRead(int32_t result, uint64_t size, uint64_t got,
	              const char* path) noexcept {
		const uint32_t cls =
		    IoCensusClassifyRead(result, size, got);
		if (cls == IoReadOk) {
			++reads_ok;
			return false;
		}
		if (cls == IoReadFail) {
			++reads_fail;
		} else {
			++reads_short;
		}
		char key[kPathLen] {};
		key[0] = cls == IoReadFail ? 'f' : 's';
		key[1] = ':';
		PathCopy(key + 2, path);
		if (!OfferPath(read_paths, read_path_count, key)) {
			return false; // duplicate or table full (counted)
		}
		if (read_logged >= kReadDetailCap) {
			++read_suppressed;
			return false;
		}
		++read_logged;
		return true;
	}
	// key carries the lane ("open:<path>" / "stat:<path>") so
	// the same path failing both lanes logs twice.
	bool NoteOpen(bool ok, const char* key) noexcept {
		if (ok) {
			++open_ok;
			return false;
		}
		++open_fail;
		if (!OfferPath(open_paths, open_path_count, key)) {
			return false; // duplicate or table full (counted)
		}
		if (open_logged >= kOpenDetailCap) {
			++open_suppressed;
			return false;
		}
		++open_logged;
		return true;
	}
	bool NoteEvent(bool ok) noexcept {
		if (ok) {
			++event_ok;
			return false;
		}
		++event_fail;
		if (event_logged >= kEventDetailCap) {
			return false;
		}
		++event_logged;
		return true;
	}
	void NoteSubmitQueued() noexcept { ++submits_queued; }
	void NoteSubmitCompleted() noexcept { ++submits_completed; }
	void NoteSubmitRejected() noexcept { ++submits_rejected; }
	// 0 = silent, 1 = first placeholder, 2 = non-placeholder,
	// 3 = plate draw with no g173 4x4 binding.
	uint32_t NoteSlot(bool has_plate, uint64_t addr) noexcept {
		++slot_seen;
		if (!has_plate) {
			++slot_missing;
			if (slot_logged >= kSlotDetailCap ||
			    slot_missing_logged >= kSlotMissingCap) {
				return 0;
			}
			++slot_logged;
			++slot_missing_logged;
			return 3;
		}
		++slot_binds;
		if (slot_placeholder == 0) {
			slot_placeholder = addr;
			if (slot_logged >= kSlotDetailCap) {
				return 0;
			}
			++slot_logged;
			return 1;
		}
		if (addr == slot_placeholder) {
			return 0;
		}
		++slot_nonplaceholder;
		for (uint32_t i = 0; i < slot_addr_count; i++) {
			if (slot_addrs[i] == addr) {
				return 0;
			}
		}
		if (slot_addr_count >= kSlotAddrCap) {
			++slot_addr_overflow;
		} else {
			slot_addrs[slot_addr_count++] = addr;
		}
		if (slot_logged >= kSlotDetailCap) {
			return 0;
		}
		++slot_logged;
		return 2;
	}
	[[nodiscard]] uint32_t DetailTotal() const noexcept {
		return resolve_logged + read_logged + open_logged +
		       event_logged + slot_logged;
	}
	// First call prints at once (gate-check), then every 60 s.
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			++summaries;
			return true;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			++summaries;
			return true;
		}
		return false;
	}
};
inline IoCensusState g_io_census;
inline std::mutex    g_io_census_mutex;
// Caller holds g_io_census_mutex.
// #346 ring/stub accessors (defined with the TScan core
// below; declared here for the io-summary line).
uint64_t IoReadRingTotal() noexcept;
uint32_t IoReadRingKept() noexcept;
uint64_t IoReadRingSuppressed() noexcept;
uint64_t StubCensusTotal() noexcept;
uint32_t StubCensusNames() noexcept;
uint64_t StubCensusOverflow() noexcept;
inline bool IoCensusMaybeSummaryLocked(int64_t now_ms) {
	if (!g_io_census.SummaryDue(now_ms)) {
		return false;
	}
	const auto& s = g_io_census;
	std::printf(
	    "NHL27MAGENTA io-summary t_ms=%lld resolve_ok=%llu "
	    "resolve_fail=%llu submits_queued=%llu "
	    "submits_completed=%llu submits_rejected=%llu "
	    "reads_ok=%llu reads_fail=%llu reads_short=%llu "
	    "open_ok=%llu open_fail=%llu event_ok=%llu "
	    "event_fail=%llu slot_seen=%llu slot_binds=%llu "
	    "slot_nonplaceholder=%llu slot_missing=%llu "
	    "slot_dirty=na placeholder=0x%llx detail=%u "
	    "resolve_suppressed=%llu read_suppressed=%llu "
	    "open_suppressed=%llu path_overflow=%llu "
	    "kread_total=%llu kread_kept=%u kread_suppressed=%llu "
	    "stub_total=%llu stub_names=%u stub_overflow=%llu "
	    "summaries=%llu\n",
	    static_cast<long long>(now_ms),
	    static_cast<unsigned long long>(s.resolve_ok),
	    static_cast<unsigned long long>(s.resolve_fail),
	    static_cast<unsigned long long>(s.submits_queued),
	    static_cast<unsigned long long>(s.submits_completed),
	    static_cast<unsigned long long>(s.submits_rejected),
	    static_cast<unsigned long long>(s.reads_ok),
	    static_cast<unsigned long long>(s.reads_fail),
	    static_cast<unsigned long long>(s.reads_short),
	    static_cast<unsigned long long>(s.open_ok),
	    static_cast<unsigned long long>(s.open_fail),
	    static_cast<unsigned long long>(s.event_ok),
	    static_cast<unsigned long long>(s.event_fail),
	    static_cast<unsigned long long>(s.slot_seen),
	    static_cast<unsigned long long>(s.slot_binds),
	    static_cast<unsigned long long>(s.slot_nonplaceholder),
	    static_cast<unsigned long long>(s.slot_missing),
    static_cast<unsigned long long>(s.slot_placeholder),
	    s.DetailTotal(),
	    static_cast<unsigned long long>(s.resolve_suppressed),
	    static_cast<unsigned long long>(s.read_suppressed),
	    static_cast<unsigned long long>(s.open_suppressed),
	    static_cast<unsigned long long>(s.path_overflow),
	    static_cast<unsigned long long>(IoReadRingTotal()),
	    IoReadRingKept(),
	    static_cast<unsigned long long>(
	        IoReadRingSuppressed()),
	    static_cast<unsigned long long>(StubCensusTotal()),
	    StubCensusNames(),
	    static_cast<unsigned long long>(StubCensusOverflow()),
	    static_cast<unsigned long long>(s.summaries));
	return true;
}
inline void IoCensusResolve(bool ok, const char* path,
                            int32_t code) {
	if (!IoCensusOn()) {
		return;
	}
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	bool printed = false;
	if (g_io_census.NoteResolve(ok, path)) {
		std::printf(
		    "NHL27MAGENTA io-resolve t_ms=%lld path=%s "
		    "code=%d resolve_ok=%llu resolve_fail=%llu\n",
		    static_cast<long long>(now_ms),
		    path != nullptr ? path : "<null>", code,
		    static_cast<unsigned long long>(
		        g_io_census.resolve_ok),
		    static_cast<unsigned long long>(
		        g_io_census.resolve_fail));
		printed = true;
	}
	printed = IoCensusMaybeSummaryLocked(now_ms) || printed;
	if (printed) {
		std::fflush(stdout);
	}
}
inline void IoCensusRead(const char* path, uint32_t file_id,
                         uint64_t offset, uint64_t size,
                         uint64_t got, int32_t result) {
	if (!IoCensusOn()) {
		return;
	}
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	bool printed = false;
	if (g_io_census.NoteRead(result, size, got, path)) {
		std::printf(
		    "NHL27MAGENTA io-read t_ms=%lld path=%s "
		    "file_id=0x%08x offset=%llu size=%llu got=%llu "
		    "code=%d class=%s reads_ok=%llu reads_fail=%llu "
		    "reads_short=%llu\n",
		    static_cast<long long>(now_ms),
		    path != nullptr ? path : "<null>", file_id,
		    static_cast<unsigned long long>(offset),
		    static_cast<unsigned long long>(size),
		    static_cast<unsigned long long>(got), result,
		    result != 0 ? "fail" : "short",
		    static_cast<unsigned long long>(
		        g_io_census.reads_ok),
		    static_cast<unsigned long long>(
		        g_io_census.reads_fail),
		    static_cast<unsigned long long>(
		        g_io_census.reads_short));
		printed = true;
	}
	printed = IoCensusMaybeSummaryLocked(now_ms) || printed;
	if (printed) {
		std::fflush(stdout);
	}
}
inline void IoCensusOpenStat(const char* kind, bool ok,
                             const char* path, int32_t code) {
	if (!IoCensusOn()) {
		return;
	}
	char key[IoCensusState::kPathLen] {};
	std::snprintf(key, sizeof(key), "%s:%s",
	              kind != nullptr ? kind : "?",
	              path != nullptr ? path : "<null>");
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	bool printed = false;
	if (g_io_census.NoteOpen(ok, key)) {
		std::printf(
		    "NHL27MAGENTA io-open t_ms=%lld kind=%s path=%s "
		    "code=%d open_ok=%llu open_fail=%llu\n",
		    static_cast<long long>(now_ms),
		    kind != nullptr ? kind : "?",
		    path != nullptr ? path : "<null>", code,
		    static_cast<unsigned long long>(
		        g_io_census.open_ok),
		    static_cast<unsigned long long>(
		        g_io_census.open_fail));
		printed = true;
	}
	printed = IoCensusMaybeSummaryLocked(now_ms) || printed;
	if (printed) {
		std::fflush(stdout);
	}
}
inline void IoCensusEvent(bool ok, uint64_t eq, int32_t id,
                          int32_t code) {
	if (!IoCensusOn()) {
		return;
	}
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	bool printed = false;
	if (g_io_census.NoteEvent(ok)) {
		std::printf(
		    "NHL27MAGENTA io-event t_ms=%lld eq=0x%llx "
		    "id=%d code=%d event_ok=%llu event_fail=%llu\n",
		    static_cast<long long>(now_ms),
		    static_cast<unsigned long long>(eq), id, code,
		    static_cast<unsigned long long>(
		        g_io_census.event_ok),
		    static_cast<unsigned long long>(
		        g_io_census.event_fail));
		printed = true;
	}
	printed = IoCensusMaybeSummaryLocked(now_ms) || printed;
	if (printed) {
		std::fflush(stdout);
	}
}
inline void IoCensusSubmitQueued() {
	if (!IoCensusOn()) {
		return;
	}
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	g_io_census.NoteSubmitQueued();
	if (IoCensusMaybeSummaryLocked(now_ms)) {
		std::fflush(stdout);
	}
}
inline void IoCensusSubmitCompleted() {
	if (!IoCensusOn()) {
		return;
	}
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	g_io_census.NoteSubmitCompleted();
	if (IoCensusMaybeSummaryLocked(now_ms)) {
		std::fflush(stdout);
	}
}
inline void IoCensusSubmitRejected() {
	if (!IoCensusOn()) {
		return;
	}
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	g_io_census.NoteSubmitRejected();
	if (IoCensusMaybeSummaryLocked(now_ms)) {
		std::fflush(stdout);
	}
}
inline void IoCensusSlot(bool has_plate, uint64_t addr,
                         uint64_t slot, uint32_t guest_format,
                         uint32_t width, uint32_t height,
                         uint64_t tick) {
	if (!IoCensusOn()) {
		return;
	}
	const int64_t now_ms = IoCensusNowMs();
	std::scoped_lock lock(g_io_census_mutex);
	const uint32_t verdict = g_io_census.NoteSlot(has_plate, addr);
	bool printed = false;
	if (verdict != 0) {
		std::printf(
		    "NHL27MAGENTA io-slot-%s t_ms=%lld addr=0x%llx "
		    "slot=%llu format=%u extent=%ux%u tick=%llu "
		    "placeholder=0x%llx slot_seen=%llu "
		    "slot_nonplaceholder=%llu slot_missing=%llu\n",
		    verdict == 1   ? "first"
		    : verdict == 2 ? "nonplaceholder"
		                   : "missing",
		    static_cast<long long>(now_ms),
		    static_cast<unsigned long long>(addr),
		    static_cast<unsigned long long>(slot),
		    guest_format, width, height,
		    static_cast<unsigned long long>(tick),
		    static_cast<unsigned long long>(
		        g_io_census.slot_placeholder),
		    static_cast<unsigned long long>(
		        g_io_census.slot_seen),
		    static_cast<unsigned long long>(
		        g_io_census.slot_nonplaceholder),
		    static_cast<unsigned long long>(
		        g_io_census.slot_missing));
		printed = true;
	}
	printed = IoCensusMaybeSummaryLocked(now_ms) || printed;
	if (printed) {
		std::fflush(stdout);
	}
}
[[nodiscard]] inline MagentaMatchResult
MagentaMatch(const MagentaConfig& cfg, uint64_t ps_hash, uint32_t rt_width,
             uint32_t rt_height, uint32_t index_count,
             uint32_t color_count) noexcept {
	// Sample selector needs the ps_img scan: MagentaMatchWithSample
	// is the only firing path then, never this bare predicate.
	if (MagentaSampleActive(cfg)) {
		return MagentaNo;
	}
	if (cfg.mode == 0 || (!cfg.ps_any && ps_hash != cfg.ps_hash) ||
	    !MagentaRtMatches(cfg, rt_width, rt_height)) {
		return MagentaNo;
	}
	if (cfg.index_exact >= 0 &&
	    static_cast<int64_t>(index_count) != cfg.index_exact) {
		return MagentaNo;
	}
	if (static_cast<int64_t>(index_count) < cfg.index_min) {
		return MagentaNo;
	}
	if (color_count != 1) {
		return MagentaRefuseMrt;
	}
	return MagentaYes;
}
// #331 g182 crest paint: MagentaMatch plus the sampled-texture
// condition. sample_found = any ps_img[k] matched
// MagentaSampleTexMatches (draw TU scans pixel->images; the
// table_images lane is not scanned). Index/PS follow cfg, which
// defaults them to wildcard when unset with a sample selector.
[[nodiscard]] inline MagentaMatchResult
MagentaMatchWithSample(const MagentaConfig& cfg, uint64_t ps_hash,
                       uint32_t rt_width, uint32_t rt_height,
                       uint32_t index_count, uint32_t color_count,
                       bool sample_found) noexcept {
	if (cfg.mode == 0 || !MagentaSampleActive(cfg) || !sample_found ||
	    (!cfg.ps_any && ps_hash != cfg.ps_hash) ||
	    !MagentaRtMatches(cfg, rt_width, rt_height)) {
		return MagentaNo;
	}
	if (cfg.index_exact >= 0 &&
	    static_cast<int64_t>(index_count) != cfg.index_exact) {
		return MagentaNo;
	}
	if (static_cast<int64_t>(index_count) < cfg.index_min) {
		return MagentaNo;
	}
	if (color_count != 1) {
		return MagentaRefuseMrt;
	}
	return MagentaYes;
}
// Draw-state summary for the g182-fire log line, filled by the
// draw TU only when a sample selector is active (registers are
// not read on the carried selector path).
struct MagentaDrawState {
	uint64_t rt_addr      = 0;
	uint64_t rt_size      = 0;
	uint32_t rt_format    = 0;
	float    viewport_x   = 0;
	float    viewport_y   = 0;
	float    viewport_w   = 0;
	float    viewport_h   = 0;
	int32_t  scissor_left   = 0;
	int32_t  scissor_top    = 0;
	int32_t  scissor_right  = 0;
	int32_t  scissor_bottom = 0;
	bool     blend_enable = false;
	uint32_t blend_src    = 0;
	uint32_t blend_dst    = 0;
	uint32_t blend_comb   = 0;
	bool     cull_front   = false;
	bool     cull_back    = false;
	uint32_t rt_mask      = 0; // #334: GetRenderTargetMask
	uint32_t shader_mask  = 0; // #334: m_cbShaderMask
};
// g182-fire detail log bound: first 384 fires in full, then one
// summary per 1000. Painting is never capped, only the detail
// lines; total always counted. Replaces the generic fire line
// when a sample selector is active, so the two caps never stack.
struct MagentaSampleFireLogState {
	static constexpr uint32_t kLogCap = 384;
	// Guest-backing content hash read bound per logged fire
	// (64x64 BC7 = 4096 B; larger textures hash a prefix and
	// log hash_trunc=1). Identity comparison across draws,
	// not a decode: guest backing may be tiled.
	static constexpr uint64_t kHashCapBytes = 16384;
	uint64_t                  total         = 0;
	uint32_t                  logged        = 0;
	// Returns 1 = log detail, 2 = log summary, 0 = silent.
	int Offer() noexcept {
		++total;
		if (logged < kLogCap) {
			++logged;
			return 1;
		}
		return total % 1000 == 0 ? 2 : 0;
	}
};
// Near-miss census predicate: the two candidate shaders at any
// RT/index, or any shader into a strip-shape RT. Independent of
// the magenta selector, so a silent selector still leaves a
// record of where the candidate draws actually landed.
[[nodiscard]] inline constexpr bool MagentaCensusPs(uint64_t ps_hash) noexcept {
	return ps_hash == 0xed2e822d43dfbb9cull ||
	       ps_hash == 0x479bc5498f8672fcull;
}
[[nodiscard]] inline constexpr bool MagentaCensusWanted(uint64_t ps_hash,
                                                        uint32_t rt_width,
                                                        uint32_t rt_height) noexcept {
	return MagentaCensusPs(ps_hash) ||
	       MagentaRtStripShape(rt_width, rt_height);
}
struct MagentaCensusKey {
	uint64_t ps_hash     = 0;
	uint32_t rt_width    = 0;
	uint32_t rt_height   = 0;
	uint32_t index_count = 0;
	uint32_t color_count = 0;
	[[nodiscard]] bool operator==(const MagentaCensusKey& o) const noexcept {
		return ps_hash == o.ps_hash && rt_width == o.rt_width &&
		       rt_height == o.rt_height && index_count == o.index_count &&
		       color_count == o.color_count;
	}
};
// First-sight census state. Two key classes with separate caps
// (256 + 256 = 512): strip-shape draws from menus/gameplay can
// fill their half without evicting candidate-ps keys, which are
// the board-relevant record. Overflow counts offers whose key
// could not be stored; per-key counts keep repeat volume.
// Linear scan over at most 512 keys per wanted draw; common keys
// are inserted first and hit early.
struct MagentaCensusState {
	static constexpr uint32_t kPsKeyCap    = 256;
	static constexpr uint32_t kStripKeyCap = 256;
	static constexpr uint32_t kKeyCap      = kPsKeyCap + kStripKeyCap;
	MagentaCensusKey          keys[kKeyCap] {};
	uint64_t                  counts[kKeyCap] {};
	uint32_t                  key_count   = 0;
	uint32_t                  ps_keys     = 0;
	uint32_t                  strip_keys  = 0;
	uint64_t                  total       = 0;
	uint64_t                  overflow    = 0;
	int64_t                   last_summary_ms = -1;
	// Returns 1 = first sight stored (log it), 0 = known key
	// (count incremented), 2 = overflow (not stored).
	int Offer(const MagentaCensusKey& key, bool ps_class,
	          uint64_t& count_out) noexcept {
		++total;
		for (uint32_t i = 0; i < key_count; i++) {
			if (keys[i] == key) {
				count_out = ++counts[i];
				return 0;
			}
		}
		uint32_t& class_keys = ps_class ? ps_keys : strip_keys;
		const uint32_t cap   = ps_class ? kPsKeyCap : kStripKeyCap;
		if (class_keys >= cap) {
			++overflow;
			count_out = 0;
			return 2;
		}
		keys[key_count]   = key;
		counts[key_count] = 1;
		++key_count;
		++class_keys;
		count_out = 1;
		return 1;
	}
	// Summary at most every 60 s; first call arms the clock.
	// Call once per census-wanted draw.
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
// Ungated fire logging bound: first 256 fires logged in full,
// then one summary line per 1000 fires. Total always counted, so
// board-window activity stays provable after the cap binds.
struct MagentaFireLogState {
	static constexpr uint32_t kLogCap = 256;
	uint64_t                  total   = 0;
	uint32_t                  logged  = 0;
	// Returns 1 = log this fire, 2 = log a summary, 0 = silent.
	int Offer() noexcept {
		++total;
		if (logged < kLogCap) {
			++logged;
			return 1;
		}
		return total % 1000 == 0 ? 2 : 0;
	}
};
// Ordinal within one flip: resets when the episode id OR the flip
// key moves, so ordinal N names the Nth matching draw of EACH
// frame and fires every frame, not once per episode window. The
// flip key is the scheduler tick the draw TU passes in (advances
// per submit). Ungated (#329 default) the TU passes episode=0
// constant, so the flip alone drives the reset; gated it passes
// the live episode id. A frame split across submits restarts the
// ordinal mid-frame, which only affects single-ordinal
// isolation, never ordinal=all.
struct MagentaOrdinalTracker {
	uint64_t episode = 0;
	uint64_t flip    = 0;
	uint64_t seen    = 0;
	// Returns this draw's ordinal; fire = selected by cfg.ordinal.
	uint64_t Offer(uint64_t episode_in, uint64_t flip_in,
	               int64_t ordinal_wanted, bool& fire) noexcept {
		if (episode_in != episode || flip_in != flip) {
			episode = episode_in;
			flip    = flip_in;
			seen    = 0;
		}
		const uint64_t ordinal = seen++;
		fire = ordinal_wanted < 0 ||
		       ordinal == static_cast<uint64_t>(ordinal_wanted);
		return ordinal;
	}
};
// Pipeline-variant flag: set by the draw TU around its
// GetGraphicsPipeline call for a selected draw only, read by the
// pipeline cache (key mutation) and shader stage creation (module
// swap) on the same execution thread. Never left set. thread_local
// (Claude review 2026-12-24): a process-global flag could leak into
// a concurrent draw thread's pipeline creation and paint an
// unselected draw, or clear under this thread mid-call.
inline thread_local uint32_t g_magenta_pipeline_mode = 0;
inline void MagentaSetPipeline(uint32_t mode) noexcept {
	g_magenta_pipeline_mode = mode;
}
[[nodiscard]] inline bool MagentaPipelineActive() noexcept {
	return g_magenta_pipeline_mode != 0;
}
[[nodiscard]] inline bool MagentaPipelineCullOff() noexcept {
	return g_magenta_pipeline_mode == 3;
}
// Sentinel pipeline-key ps id: magenta pipelines never share a cache
// entry with the real shader, in either direction.
[[nodiscard]] inline constexpr uint64_t MagentaKeyPsId(uint64_t ps_id) noexcept {
	return ps_id ^ 0x9e3779b97f4a7c15ull;
}
// Blend off + all-channel write mask for every attachment slot.
inline void MagentaForceBlendOff(bool* blend_enable, uint32_t* color_mask,
                                 uint32_t slots) noexcept {
	for (uint32_t i = 0; i < slots; i++) {
		blend_enable[i] = false;
		color_mask[i]   = 0xfu;
	}
}

// Icon-quad witness (#330 outfix348): assuming #329r2 MODE=2 blank
// (depth/stencil/scissor acquitted; fragment already acquitted by
// r1), the icon quad fails pre-fragment or is overwritten or
// lands outside the sampled region/address/layer. Pure state for
// the draw/cache TU witness: every bound is a cap, not a rate.
// State lines: first 32 icon/text draws + 16 per new episode,
// session cap 96. Sequence lines (draws into a registered strip
// address): cap 384. Composite lines (draws sampling a strip):
// cap 96. Clear/upload lines: cap 64. Strip content hashes:
// cap 256 (#331), >=500 ms apart (first per address exempt). Summary
// <=1/60 s. read_fail counts every refused guest/host read; a
// refused read is never an acquittal.
struct MagentaWitnessState {
	static constexpr uint32_t kStateCap     = 96;
	static constexpr uint32_t kStateFirst   = 32;
	static constexpr uint32_t kStatePerEp   = 16;
	static constexpr uint32_t kSeqCap       = 384;
	static constexpr uint32_t kCompositeCap = 96;
	static constexpr uint32_t kClearCap     = 64;
	static constexpr uint32_t kHashCap      = 256; // #331 Claude Dec25
	uint64_t icon_total      = 0;
	uint64_t text_total      = 0;
	uint64_t strip_total     = 0;
	uint64_t composite_total = 0;
	uint64_t clear_total     = 0;
	uint64_t upload_total    = 0;
	uint64_t hash_total      = 0;
	uint64_t read_fail       = 0;
	uint64_t suppressed      = 0;
	uint64_t seq             = 0;
	uint64_t last_icon_seq   = 0;
	uint32_t state_logged    = 0;
	uint32_t seq_logged      = 0;
	uint32_t composite_logged = 0;
	uint32_t clear_logged    = 0;
	uint32_t hash_logged     = 0;
	uint64_t state_episode   = 0;
	uint32_t state_ep_logged = 0;
	int64_t  last_summary_ms = -1;
	int64_t  last_hash_ms    = -1000000;
	// kind: 0=icon 1=text 2=strip-rt 3=composite. Returns the
	// sequence number for this witness draw (all kinds share it,
	// so icon->text->composite ordering is one timeline).
	uint64_t NoteDraw(uint32_t kind) noexcept {
		++seq;
		if (kind == 0) {
			++icon_total;
			last_icon_seq = seq;
		} else if (kind == 1) {
			++text_total;
		} else if (kind == 2) {
			++strip_total;
		} else {
			++composite_total;
		}
		return seq;
	}
	[[nodiscard]] bool OfferState(uint64_t episode) noexcept {
		if (episode != state_episode) {
			state_episode   = episode;
			state_ep_logged = 0;
		}
		const bool wanted =
		    state_logged < kStateFirst ||
		    (episode != 0 && state_ep_logged < kStatePerEp);
		if (!wanted || state_logged >= kStateCap) {
			++suppressed;
			return false;
		}
		++state_logged;
		++state_ep_logged;
		return true;
	}
	[[nodiscard]] bool OfferSeq(uint32_t kind) noexcept {
		if (kind == 3) {
			if (composite_logged >= kCompositeCap) {
				++suppressed;
				return false;
			}
			++composite_logged;
			return true;
		}
		if (seq_logged >= kSeqCap) {
			++suppressed;
			return false;
		}
		++seq_logged;
		return true;
	}
	[[nodiscard]] bool OfferClear(bool upload) noexcept {
		if (upload) {
			++upload_total;
		} else {
			++clear_total;
		}
		if (clear_logged >= kClearCap) {
			++suppressed;
			return false;
		}
		++clear_logged;
		return true;
	}
	[[nodiscard]] bool OfferHash(int64_t now_ms, bool first_for_addr) noexcept {
		++hash_total;
		if (hash_logged >= kHashCap ||
		    (!first_for_addr && now_ms - last_hash_ms < 500)) {
			++suppressed;
			return false;
		}
		++hash_logged;
		last_hash_ms = now_ms;
		return true;
	}
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
// Registered strip guest addresses (icon/text RTs), shared draw TU
// -> cache TU. Populated only when witness is on, so the cache
// hooks are inert otherwise. #331 (Claude Dec25): cap 64 (was 8 --
// a session with >8 strip addresses silently lost witness coverage
// for the rest); when full, round-robin eviction of the oldest
// slot, evictions and overflow counted and reported in
// witness-summary, never silent.
inline constexpr uint32_t kMagentaStripCap = 64;
inline std::atomic<uint64_t> g_magenta_strip_addrs[kMagentaStripCap] {};
inline std::atomic<uint64_t> g_magenta_strip_overflow {0};
inline std::atomic<uint64_t> g_magenta_strip_evict {0};
inline std::atomic<uint32_t> g_magenta_strip_evict_next {0};
// Returns 1 = newly registered, 0 = known, 2 = refused (addr 0),
// 3 = registered by evicting the oldest slot.
inline int MagentaRegisterStrip(uint64_t addr) noexcept {
	if (addr == 0) {
		g_magenta_strip_overflow.fetch_add(1, std::memory_order_relaxed);
		return 2;
	}
	for (auto& slot: g_magenta_strip_addrs) {
		const uint64_t cur = slot.load(std::memory_order_acquire);
		if (cur == addr) {
			return 0;
		}
		if (cur == 0) {
			uint64_t expected = 0;
			if (slot.compare_exchange_strong(expected, addr,
			                                 std::memory_order_acq_rel)) {
				return 1;
			}
			if (expected == addr) {
				return 0;
			}
		}
	}
	// Full: evict round-robin. A concurrent register of the same
	// addr may win the slot first; re-check before counting.
	const uint32_t victim = g_magenta_strip_evict_next.fetch_add(
	                            1, std::memory_order_relaxed) %
	                        kMagentaStripCap;
	uint64_t expected = g_magenta_strip_addrs[victim].load(
	    std::memory_order_acquire);
	if (expected == addr) {
		return 0;
	}
	if (!g_magenta_strip_addrs[victim].compare_exchange_strong(
	        expected, addr, std::memory_order_acq_rel)) {
		if (expected == addr) {
			return 0;
		}
		g_magenta_strip_overflow.fetch_add(1, std::memory_order_relaxed);
		return 2;
	}
	g_magenta_strip_evict.fetch_add(1, std::memory_order_relaxed);
	return 3;
}
[[nodiscard]] inline bool MagentaStripKnown(uint64_t addr) noexcept {
	if (addr == 0) {
		return false;
	}
	for (auto& slot: g_magenta_strip_addrs) {
		if (slot.load(std::memory_order_acquire) == addr) {
			return true;
		}
	}
	return false;
}
[[nodiscard]] inline uint32_t MagentaStripCount() noexcept {
	uint32_t n = 0;
	for (auto& slot: g_magenta_strip_addrs) {
		n += slot.load(std::memory_order_acquire) != 0 ? 1u : 0u;
	}
	return n;
}
[[nodiscard]] inline uint64_t MagentaBytesHash(const uint8_t* data,
                                               uint64_t size) noexcept {
	uint64_t hash = 0xcbf29ce484222325ull;
	for (uint64_t i = 0; i < size; i++) {
		hash ^= data[i];
		hash *= 0x100000001b3ull;
	}
	return hash;
}
// Magenta texel census over RGBA8 dwords (linear host copy).
// Magenta (1,0,1,1) is 0xffff00ff in either R/B order, so the
// exact count is channel-order proof; near = R,B>200, G<55,
// A>200 (same both orders). Full scan, no sampling: a sampled
// count's worst-case miss is the logo quad itself.
inline void MagentaTexelCensus(const uint8_t* data, uint64_t size,
                               uint64_t& exact, uint64_t& near_magenta,
                               uint64_t& nonzero) noexcept {
	exact = near_magenta = nonzero = 0;
	if (data == nullptr) {
		return;
	}
	for (uint64_t i = 0; i + 4 <= size; i += 4) {
		uint32_t dword = 0;
		for (uint32_t b = 0; b < 4; b++) {
			dword |= static_cast<uint32_t>(data[i + b]) << (8u * b);
		}
		if (dword != 0) {
			++nonzero;
		}
		if (dword == 0xffff00ffu) {
			++exact;
		}
		const uint32_t c0 = dword & 0xffu;
		const uint32_t c1 = (dword >> 8u) & 0xffu;
		const uint32_t c2 = (dword >> 16u) & 0xffu;
		const uint32_t c3 = (dword >> 24u) & 0xffu;
		if (c0 > 200 && c1 < 55 && c2 > 200 && c3 > 200) {
			++near_magenta;
		}
	}
}
// #331 (Claude Dec25): census + exact-magenta bounding box over a
// width-wide linear copy (layers stacked: y = layer*height + row
// falls out of the flat index). bbox = x0,y0,x1,y1 inclusive;
// all -1 when exact == 0. A landed icon quad shows a logo-sized
// box at the slot; a row-wide box is the mask quad.
inline void MagentaTexelCensusBox(const uint8_t* data, uint64_t size,
                                  uint32_t width, uint64_t& exact,
                                  uint64_t& near_magenta, uint64_t& nonzero,
                                  int32_t& x0, int32_t& y0, int32_t& x1,
                                  int32_t& y1) noexcept {
	exact = near_magenta = nonzero = 0;
	x0 = y0 = x1 = y1 = -1;
	if (data == nullptr || width == 0) {
		return;
	}
	for (uint64_t i = 0; i + 4 <= size; i += 4) {
		uint32_t dword = 0;
		for (uint32_t b = 0; b < 4; b++) {
			dword |= static_cast<uint32_t>(data[i + b]) << (8u * b);
		}
		if (dword != 0) {
			++nonzero;
		}
		if (dword == 0xffff00ffu) {
			++exact;
			const int32_t x = static_cast<int32_t>((i / 4) % width);
			const int32_t y = static_cast<int32_t>((i / 4) / width);
			if (x0 < 0 || x < x0) {
				x0 = x;
			}
			if (y0 < 0 || y < y0) {
				y0 = y;
			}
			if (x > x1) {
				x1 = x;
			}
			if (y > y1) {
				y1 = y;
			}
		}
		const uint32_t c0 = dword & 0xffu;
		const uint32_t c1 = (dword >> 8u) & 0xffu;
		const uint32_t c2 = (dword >> 16u) & 0xffu;
		const uint32_t c3 = (dword >> 24u) & 0xffu;
		if (c0 > 200 && c1 < 55 && c2 > 200 && c3 > 200) {
			++near_magenta;
		}
	}
}
// Distinct values among the first n index dwords (degenerate
// index buffer = 1). n is tiny (icon index_count = 6).
[[nodiscard]] inline uint32_t MagentaDistinctCount(const uint32_t* values,
                                                   uint32_t n) noexcept {
	uint32_t distinct = 0;
	for (uint32_t i = 0; i < n; i++) {
		bool seen = false;
		for (uint32_t j = 0; j < i; j++) {
			seen = seen || values[j] == values[i];
		}
		distinct += seen ? 0u : 1u;
	}
	return distinct;
}

// Widened panel census (#332 outfix348): #331 proved the g182
// slot-5 sample is one shared row layer (single addr/hash every
// row/team/episode), not the crest. This core dedups EVERY draw
// into the 1440x1232 panel by signature -- ps, vs, index,
// instances, colors, ps_active, and every ps_img/table_images
// binding (lane/slot/root/bound/addr/size/format/extent/layer/
// level) -- so a crest candidate in any slot or lane, a null or
// zero binding on playing rows, or the absence of any crest-like
// binding at all is in the record. Content hash is NOT in the
// signature (hashing every binding of every panel draw is the
// flood); the draw TU hashes bindings (<=16 KiB prefix) only on
// logged first-sight/detail lines, and the per-episode detail
// window (first 32 panel draws of an episode, session cap 384)
// shows same-addr content variation across rows. First-sight cap
// 512 distinct signatures, overflow counted, summary <=1/60 s:
// every bound is a cap, not a rate. bindings_hash covers ALL
// bindings even past the stored 32, so truncation cannot merge
// distinct signatures silently (trunc flag still logs).
struct PanelCensusBinding {
	uint32_t lane  = 0; // 0 = ps_img, 1 = table_images
	uint32_t slot  = 0;
	int64_t  root  = -1; // table root, -1 = ps_img / unknown
	bool     bound = false;
	uint64_t addr  = 0;
	uint64_t size  = 0;
	uint32_t fmt   = 0;
	uint32_t width  = 0;
	uint32_t height = 0;
	uint32_t layer  = 0;
	uint32_t level  = 0;
	[[nodiscard]] bool operator==(const PanelCensusBinding& o) const noexcept {
		return lane == o.lane && slot == o.slot && root == o.root &&
		       bound == o.bound && addr == o.addr && size == o.size &&
		       fmt == o.fmt && width == o.width && height == o.height &&
		       layer == o.layer && level == o.level;
	}
};
[[nodiscard]] inline constexpr uint64_t
PanelCensusHashStep(uint64_t hash, uint64_t value) noexcept {
	hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
	return hash;
}
[[nodiscard]] inline constexpr uint64_t
PanelCensusHashBinding(uint64_t hash, const PanelCensusBinding& b) noexcept {
	hash = PanelCensusHashStep(hash, b.lane);
	hash = PanelCensusHashStep(hash, b.slot);
	hash = PanelCensusHashStep(hash, static_cast<uint64_t>(b.root + 2));
	hash = PanelCensusHashStep(hash, b.bound ? 1u : 0u);
	hash = PanelCensusHashStep(hash, b.addr);
	hash = PanelCensusHashStep(hash, b.size);
	hash = PanelCensusHashStep(hash, b.fmt);
	hash = PanelCensusHashStep(hash, b.width);
	hash = PanelCensusHashStep(hash, b.height);
	hash = PanelCensusHashStep(hash, b.layer);
	hash = PanelCensusHashStep(hash, b.level);
	return hash;
}
// claudefix332 seen-address set: first_for_addr only when the
// address is unknown AND a free slot can record it. A full set
// must not grant first treatment forever (500 ms gap bypass,
// cap burn -- Claude Dec25, cell cap 4 / strip cap 64).
template <uint32_t Cap>
struct SeenAddrSet {
	uint64_t addrs[Cap] {};
	uint64_t overflow = 0;
	[[nodiscard]] bool Known(uint64_t addr) const noexcept {
		for (uint64_t seen: addrs) {
			if (seen == addr && addr != 0) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] bool HasFree() const noexcept {
		for (uint64_t seen: addrs) {
			if (seen == 0) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] bool FirstForAddr(uint64_t addr) const noexcept {
		return addr != 0 && !Known(addr) && HasFree();
	}
	bool Record(uint64_t addr) noexcept {
		if (Known(addr)) {
			return true;
		}
		for (uint64_t& seen: addrs) {
			if (seen == 0) {
				seen = addr;
				return true;
			}
		}
		++overflow;
		return false;
	}
};
struct PanelCensusKey {
	static constexpr uint32_t kMaxBindings = 32;
	uint64_t ps_hash       = 0;
	uint64_t vs_hash       = 0;
	uint32_t index_count   = 0;
	uint32_t instance_count = 0;
	uint32_t color_count   = 0;
	bool     ps_active     = false;
	// Geometry (claudefix332): quantized viewport, scissor,
	// blend, cull -- same bindings at a different placement /
	// state are a different signature, not a dedup merge.
	int32_t  vp_x = 0, vp_y = 0, vp_w = 0, vp_h = 0;
	int32_t  sc_l = 0, sc_t = 0, sc_r = 0, sc_b = 0;
	bool     blend_enable = false;
	uint32_t blend_src = 0, blend_dst = 0, blend_comb = 0;
	bool     cull_front = false, cull_back = false;
	uint32_t binding_count = 0; // stored, <= kMaxBindings
	bool     bindings_trunc = false;
	uint64_t bindings_hash = 0; // over ALL bindings, stored or not
	PanelCensusBinding bindings[kMaxBindings] {};
	[[nodiscard]] bool operator==(const PanelCensusKey& o) const noexcept {
		if (ps_hash != o.ps_hash || vs_hash != o.vs_hash ||
		    index_count != o.index_count ||
		    instance_count != o.instance_count ||
		    color_count != o.color_count || ps_active != o.ps_active ||
		    vp_x != o.vp_x || vp_y != o.vp_y || vp_w != o.vp_w ||
		    vp_h != o.vp_h || sc_l != o.sc_l || sc_t != o.sc_t ||
		    sc_r != o.sc_r || sc_b != o.sc_b ||
		    blend_enable != o.blend_enable || blend_src != o.blend_src ||
		    blend_dst != o.blend_dst || blend_comb != o.blend_comb ||
		    cull_front != o.cull_front || cull_back != o.cull_back ||
		    binding_count != o.binding_count ||
		    bindings_trunc != o.bindings_trunc ||
		    bindings_hash != o.bindings_hash) {
			return false;
		}
		for (uint32_t i = 0; i < binding_count; i++) {
			if (!(bindings[i] == o.bindings[i])) {
				return false;
			}
		}
		return true;
	}
};
[[nodiscard]] inline constexpr bool PanelCensusRtMatches(uint32_t rt_width,
                                                         uint32_t rt_height) noexcept {
	return rt_width == 1440 && rt_height == 1232;
}
// Bounded content hash for logged bindings: FNV over the bytes
// read (<=16 KiB prefix, draw TU) plus an all-zero flag over
// exactly those bytes. A refused/short read is hash_ok=0 in the
// log, never an acquittal; guest backing may be tiled/stale.
[[nodiscard]] inline uint64_t PanelCensusBytesHashZero(const uint8_t* data,
                                                       uint64_t size,
                                                       bool& all_zero) noexcept {
	all_zero = data != nullptr && size != 0;
	if (data != nullptr) {
		for (uint64_t i = 0; i < size; i++) {
			all_zero = all_zero && data[i] == 0;
		}
	}
	if (data == nullptr || size == 0) {
		return 0xcbf29ce484222325ull;
	}
	return MagentaBytesHash(data, size);
}
struct PanelCensusState {
	static constexpr uint32_t kSigCap           = 512;
	// claudefix332 budget reserve: menus must not burn the caps
	// before the first board episode. Pre-episode (episode==0,
	// none published yet) only a baseline slice is spendable;
	// full caps unlock once an episode exists.
	static constexpr uint32_t kPreSigCap        = 64;
	static constexpr uint32_t kPreSkipLogCap    = 8;
	static constexpr uint32_t kDetailPerEpisode = 32;
	static constexpr uint32_t kDetailCap        = 384;
	static constexpr uint32_t kSkipLogCap       = 32;
	static constexpr uint32_t kRtCap            = 8;
	static constexpr uint64_t kHashCapBytes     = 16384;
	PanelCensusKey keys[kSigCap] {};
	uint64_t       counts[kSigCap] {};
	uint32_t       key_count      = 0;
	uint64_t       total          = 0;
	uint64_t       overflow       = 0;
	uint32_t       detail_logged  = 0;
	uint64_t       last_episode   = 0;
	uint64_t       episode_pos    = 0;
	uint64_t       skipped_total  = 0;
	uint64_t       pre_episode    = 0; // draws before first episode
	bool           armed          = false; // an episode has published
	uint32_t       skip_logged    = 0;
	uint64_t       rt_addrs[kRtCap] {};
	uint32_t       rt_count       = 0;
	uint64_t       rt_overflow    = 0;
	int64_t        last_summary_ms = -1;
	// Returns 1 = first sight stored (log it), 0 = known signature
	// (count incremented), 2 = overflow (not stored). detail_out
	// marks the per-episode detail window for non-first draws
	// (overflow draws included: when the cap binds, the detail
	// window is the remaining binding record).
	int Offer(const PanelCensusKey& key, uint64_t episode,
	          uint64_t& count_out, bool& detail_out) noexcept {
		++total;
		if (episode != 0) {
			armed = true;
		} else {
			++pre_episode;
		}
		if (episode != last_episode) {
			last_episode = episode;
			episode_pos  = 0;
		}
		const uint64_t pos = episode_pos++;
		int            result = 2;
		count_out = 0;
		for (uint32_t i = 0; i < key_count; i++) {
			if (keys[i] == key) {
				count_out = ++counts[i];
				result    = 0;
				break;
			}
		}
		if (result == 2 &&
		    key_count < (armed ? kSigCap : kPreSigCap)) {
			keys[key_count]   = key;
			counts[key_count] = 1;
			++key_count;
			count_out = 1;
			result    = 1;
		} else if (result == 2) {
			++overflow;
		}
		// Detail budget is episode-only (claudefix332): menu draws
		// (episode 0) never spend it.
		detail_out = armed && episode != 0 && result != 1 &&
		             pos < kDetailPerEpisode &&
		             detail_logged < kDetailCap;
		if (detail_out) {
			++detail_logged;
		}
		return result;
	}
	// Known panel RT addresses (GPU-written overlap flag): the
	// panel buffers this census has seen draws into, cap 8.
	// Strip RTs are covered by MagentaStripKnown in the draw TU.
	void RegisterRt(uint64_t addr) noexcept {
		if (addr == 0 || RtKnown(addr)) {
			return;
		}
		if (rt_count < kRtCap) {
			rt_addrs[rt_count++] = addr;
		} else {
			++rt_overflow;
		}
	}
	[[nodiscard]] bool RtKnown(uint64_t addr) const noexcept {
		for (uint32_t i = 0; i < rt_count; i++) {
			if (rt_addrs[i] == addr) {
				return true;
			}
		}
		return false;
	}
	// Skipped/refused panel draws (draw-TU lanes): total always
	// counted, first kSkipLogCap logged.
	bool NoteSkip() noexcept {
		++skipped_total;
		if (skip_logged < (armed ? kSkipLogCap : kPreSkipLogCap)) {
			++skip_logged;
			return true;
		}
		return false;
	}
	// Summary at most every 60 s; first call arms the clock.
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
// Panel cell-grid readback (#332): the 1440x1232 panel as a
// 12x11 grid of 120x112 cells (exact division; a cell is about
// one leader row tall, the logo column falls in the left cells
// without assuming its exact panel x). The cache TU downloads
// the host panel copy at bind_tex/pre_clear/bind_rt (capped,
// >=500 ms apart -- never per draw, never a GPU sync in the
// draw path) and this watch logs which cells changed since the
// last check of the same panel address. Change between points
// names the region a draw/clear actually touched; no change in
// the logo-column cells across a board episode is itself a
// branch. Per-draw cell attribution is NOT claimed.
struct PanelCellWatch {
	static constexpr uint32_t kCols    = 12;
	static constexpr uint32_t kRows    = 11;
	static constexpr uint32_t kCells   = kCols * kRows;
	static constexpr uint32_t kAddrCap = 4;
	static constexpr uint32_t kCellW   = 1440 / kCols; // 120
	static constexpr uint32_t kCellH   = 1232 / kRows; // 112
	uint64_t addrs[kAddrCap] {};
	uint64_t prev[kAddrCap][kCells] {};
	bool     seen[kAddrCap] {};
	uint64_t overflow = 0;
	// Returns 1 = first check of this address (all cells listed),
	// 0 = known address (changed cells listed), 2 = address cap
	// overflow (nothing listed, counted).
	int Offer(uint64_t addr, const uint64_t* hashes, uint32_t* changed,
	          uint32_t& changed_count) noexcept {
		changed_count = 0;
		uint32_t slot = kAddrCap;
		for (uint32_t i = 0; i < kAddrCap; i++) {
			if (addrs[i] == addr) {
				slot = i;
				break;
			}
			if (addrs[i] == 0 && slot == kAddrCap) {
				slot = i;
			}
		}
		if (slot == kAddrCap) {
			++overflow;
			return 2;
		}
		const bool first = !seen[slot];
		addrs[slot]      = addr;
		for (uint32_t c = 0; c < kCells; c++) {
			if (first || prev[slot][c] != hashes[c]) {
				changed[changed_count++] = c;
			}
			prev[slot][c] = hashes[c];
		}
		seen[slot] = true;
		return first ? 1 : 0;
	}
};
// Cell hashes + nonzero-texel counts over a linear RGBA8 host
// copy of the panel (1440x1232x4 bytes exactly, else false).
[[nodiscard]] inline bool PanelCellHashes(const uint8_t* data, uint64_t size,
                                          uint64_t* hashes,
                                          uint64_t* nonzero) noexcept {
	constexpr uint64_t kBytes = 1440ull * 1232ull * 4ull;
	if (data == nullptr || size != kBytes) {
		return false;
	}
	for (uint32_t r = 0; r < PanelCellWatch::kRows; r++) {
		for (uint32_t c = 0; c < PanelCellWatch::kCols; c++) {
			uint64_t hash = 0xcbf29ce484222325ull;
			uint64_t nz   = 0;
			for (uint32_t y = 0; y < PanelCellWatch::kCellH; y++) {
				const uint8_t* row =
				    data + ((static_cast<uint64_t>(r * PanelCellWatch::kCellH + y) *
				             1440ull) +
				            c * PanelCellWatch::kCellW) *
				               4ull;
				for (uint32_t x = 0; x < PanelCellWatch::kCellW * 4u; x++) {
					hash ^= row[x];
					hash *= 0x100000001b3ull;
				}
				for (uint32_t x = 0; x < PanelCellWatch::kCellW; x++) {
					uint32_t dword = 0;
					for (uint32_t b = 0; b < 4; b++) {
						dword |= static_cast<uint32_t>(row[x * 4u + b]) << (8u * b);
					}
					nz += dword != 0 ? 1u : 0u;
				}
			}
			const uint32_t cell = r * PanelCellWatch::kCols + c;
			hashes[cell]        = hash;
			nonzero[cell]       = nz;
		}
	}
	return true;
}
// Cell-check log bound: cap 96 checks/session, >=500 ms apart
// (first check of an address exempt). Each check is one host
// panel download (7.1 MB) in the cache TU, deferred hash.
struct PanelCellLogState {
	static constexpr uint32_t kCap = 96;
	static constexpr uint32_t kPreCap = 16; // claudefix332 reserve
	uint32_t logged  = 0;
	int64_t  last_ms = -1;
	bool Offer(int64_t now_ms, bool first_for_addr,
	           bool armed = true) noexcept {
		if (logged >= (armed ? kCap : kPreCap)) {
			return false;
		}
		if (!first_for_addr && last_ms >= 0 && now_ms - last_ms < 500) {
			return false;
		}
		last_ms = now_ms;
		++logged;
		return true;
	}
};

// Widened writer census (#333 outfix348): #332 panel census saw
// only shared layers (246 distinct, no crest candidate, no
// table_images lane, null/z1 none) and its 962 overflow accrued
// entirely pre-episode -- pre-episode construction of the strip
// surfaces was the hole. This core records EVERY writer to the
// four board extents (1440x1232 panel, 832x112, 1440x112,
// 196x100) from session start, before any episode trigger:
// draws (all ps_img + table_images bindings, geometry, indirect
// args), depth-copy, resolve, cache copy/copy-mip/clear/upload/
// initialize/materialize/refresh/storage-bind/gpu-mark, and
// refused draw lanes reachable in the draw TU. Signature table
// is lane-partitioned (panel 512 / 832 384 / 1440x112 320 /
// 196x100 192 / non-draw+refused 128 = 1536) with NO pre-episode
// sub-cap, so menus cannot burn a sparse lane's table and the
// #332 overflow mode cannot recur silently: overflow is counted
// per partition. First-sight immediate logging is partitioned
// (256/192/160/96/64 = 768, pre-episode at most 256); every
// first sight (logged or not) is retained in a first-sight ring
// and refused/non-draw/overflow events in an event ring, both
// dumped oldest-first on board-episode publish (<=384 lines per
// episode, <=768/session, truncation counted, pending entries
// stay for the next dump). Per-episode detail: first 8 draws
// per lane, session cap 128. Summary <=1/60 s. Content hash is
// NOT in the signature; the draw TU hashes bindings (<=16 KiB
// prefix) only on logged lines, as #332. storage_bind/gpu_mark
// are write INTENT, not proof of write. Compute dispatch, the
// blit helper, guest CPU/DMA writes and CP-predicated draws have
// no hook in the staged files: silence there acquits nothing.
enum WriterKind : uint32_t {
	WriterDraw         = 0,
	WriterDepthCopy    = 1,
	WriterResolve      = 2,
	WriterCopy         = 3,
	WriterCopyMip      = 4,
	WriterClear        = 5,
	WriterUpload       = 6,
	WriterInitialize   = 7,
	WriterMaterialize  = 8,
	WriterRefresh      = 9,
	WriterStorageBind  = 10,
	WriterGpuMark      = 11,
	WriterRefused      = 12,
	WriterKindCount    = 13,
};
[[nodiscard]] inline const char* WriterKindName(uint32_t kind) noexcept {
	static const char* names[WriterKindCount] = {
	    "draw",     "depth_copy", "resolve",  "copy",    "copy_mip",
	    "clear",    "upload",     "initialize", "materialize", "refresh",
	    "storage_bind", "gpu_mark", "refused"};
	return kind < WriterKindCount ? names[kind] : "?";
}
// Refused subkinds (WriterRefused subkind field).
enum WriterRefusedSub : uint32_t {
	WriterRefusedZeroIndex        = 0,
	WriterRefusedZeroAuto         = 1,
	WriterRefusedMeshZero         = 2,
	WriterRefusedDbgSkip          = 3,
	WriterRefusedInvalidVs        = 4,
	WriterRefusedTopology         = 5,
	WriterRefusedPrepareFail      = 6,
	WriterRefusedRectList         = 7,
	WriterRefusedMetadataConsumed = 8,
	WriterRefusedDepthCopyConsumed = 9,
	WriterRefusedEmitNull         = 10,
	WriterRefusedIndirect         = 11,
};
[[nodiscard]] inline const char* WriterRefusedName(uint32_t sub) noexcept {
	static const char* names[] = {
	    "zero_index", "zero_auto", "mesh_zero", "dbg_skip",
	    "invalid_vs", "topology", "prepare_fail", "rect_list",
	    "metadata_consumed", "depthcopy_consumed", "emit_null",
	    "indirect_refused"};
	return sub < 12 ? names[sub] : "?";
}
// Extent lane: 0 panel, 1 832x112, 2 1440x112, 3 196x100, -1 other.
[[nodiscard]] inline constexpr int32_t WriterExtentLane(uint32_t w,
                                                        uint32_t h) noexcept {
	if (w == 1440 && h == 1232) {
		return 0;
	}
	if (w == 832 && h == 112) {
		return 1;
	}
	if (w == 1440 && h == 112) {
		return 2;
	}
	if (w == 196 && h == 100) {
		return 3;
	}
	return -1;
}
struct WriterCensusKey {
	static constexpr uint32_t kMaxBindings = 32;
	uint32_t kind    = 0;
	uint32_t subkind = 0; // refused sub / copy_out=1 / resolve_same=1
	int32_t  lane    = -1;
	uint64_t dst_addr = 0;
	uint64_t dst_size = 0;
	uint32_t dst_fmt  = 0;
	uint32_t dst_w    = 0;
	uint32_t dst_h    = 0;
	uint64_t src_addr = 0;
	uint64_t src_size = 0;
	uint32_t src_fmt  = 0;
	uint32_t src_w    = 0;
	uint32_t src_h    = 0;
	uint32_t mip = 0, layer = 0;
	uint64_t clear_class = 0;
	uint64_t path        = 0;
	uint64_t ps_hash = 0;
	uint64_t vs_hash = 0;
	uint32_t index_count    = 0;
	uint32_t instance_count = 0;
	uint32_t first_instance = 0;
	int32_t  vertex_offset  = 0;
	uint32_t first_vertex   = 0;
	bool     indexed        = false;
	bool     indirect       = false;
	uint64_t indirect_args  = 0;
	uint64_t indirect_count_addr = 0;
	uint32_t indirect_stride     = 0;
	uint32_t indirect_max_count  = 0;
	bool     indirect_indexed    = false;
	uint32_t color_count = 0;
	bool     ps_active   = false;
	int32_t  vp_x = 0, vp_y = 0, vp_w = 0, vp_h = 0;
	int32_t  sc_l = 0, sc_t = 0, sc_r = 0, sc_b = 0;
	bool     blend_enable = false;
	uint32_t blend_src = 0, blend_dst = 0, blend_comb = 0;
	bool     cull_front = false, cull_back = false;
	uint32_t binding_count  = 0;
	bool     bindings_trunc = false;
	uint64_t bindings_hash  = 0;
	PanelCensusBinding bindings[kMaxBindings] {};
	[[nodiscard]] bool operator==(const WriterCensusKey& o) const noexcept {
		if (kind != o.kind || subkind != o.subkind || lane != o.lane ||
		    dst_addr != o.dst_addr || dst_size != o.dst_size ||
		    dst_fmt != o.dst_fmt || dst_w != o.dst_w || dst_h != o.dst_h ||
		    src_addr != o.src_addr || src_size != o.src_size ||
		    src_fmt != o.src_fmt || src_w != o.src_w || src_h != o.src_h ||
		    mip != o.mip || layer != o.layer ||
		    clear_class != o.clear_class || path != o.path ||
		    ps_hash != o.ps_hash || vs_hash != o.vs_hash ||
		    index_count != o.index_count ||
		    instance_count != o.instance_count ||
		    first_instance != o.first_instance ||
		    vertex_offset != o.vertex_offset ||
		    first_vertex != o.first_vertex || indexed != o.indexed ||
		    indirect != o.indirect || indirect_args != o.indirect_args ||
		    indirect_count_addr != o.indirect_count_addr ||
		    indirect_stride != o.indirect_stride ||
		    indirect_max_count != o.indirect_max_count ||
		    indirect_indexed != o.indirect_indexed ||
		    color_count != o.color_count || ps_active != o.ps_active ||
		    vp_x != o.vp_x || vp_y != o.vp_y || vp_w != o.vp_w ||
		    vp_h != o.vp_h || sc_l != o.sc_l || sc_t != o.sc_t ||
		    sc_r != o.sc_r || sc_b != o.sc_b ||
		    blend_enable != o.blend_enable || blend_src != o.blend_src ||
		    blend_dst != o.blend_dst || blend_comb != o.blend_comb ||
		    cull_front != o.cull_front || cull_back != o.cull_back ||
		    binding_count != o.binding_count ||
		    bindings_trunc != o.bindings_trunc ||
		    bindings_hash != o.bindings_hash) {
			return false;
		}
		for (uint32_t i = 0; i < binding_count; i++) {
			if (!(bindings[i] == o.bindings[i])) {
				return false;
			}
		}
		return true;
	}
};
struct WriterRingEntry {
	uint64_t seq       = 0;
	uint64_t tick      = 0;
	uint64_t episode   = 0;
	uint64_t sig_count = 0;
	bool     logged    = false; // already printed immediately
	WriterCensusKey key {};
};
// Bounded ring, oldest-first dump cursor by seq. Wrap eviction of
// an undumped, unlogged entry is counted (evicted_undumped),
// never silent.
template <uint32_t Cap>
struct WriterRing {
	WriterRingEntry entries[Cap] {};
	uint32_t head  = 0; // next write slot
	uint32_t count = 0;
	uint64_t pushed           = 0;
	uint64_t wrapped          = 0;
	uint64_t evicted_undumped = 0;
	uint64_t dump_cursor_seq  = 0;
	uint64_t dumped           = 0;
	uint64_t skipped_logged   = 0;
	void Push(const WriterRingEntry& entry) noexcept {
		if (count == Cap) {
			const WriterRingEntry& old = entries[head];
			if (old.seq > dump_cursor_seq && !old.logged) {
				++evicted_undumped;
			}
			++wrapped;
		} else {
			++count;
		}
		entries[head] = entry;
		head          = (head + 1) % Cap;
		++pushed;
	}
	[[nodiscard]] const WriterRingEntry* OldestPending() const noexcept {
		const uint32_t start = (head + Cap - count) % Cap;
		for (uint32_t i = 0; i < count; i++) {
			const WriterRingEntry& e = entries[(start + i) % Cap];
			if (e.seq > dump_cursor_seq) {
				return &e;
			}
		}
		return nullptr;
	}
	// Advance cursor past logged entries (counted as skipped);
	// returns the next unlogged pending entry or nullptr.
	const WriterRingEntry* NextUnlogged() noexcept {
		for (;;) {
			const WriterRingEntry* e = OldestPending();
			if (e == nullptr) {
				return nullptr;
			}
			if (!e->logged) {
				return e;
			}
			dump_cursor_seq = e->seq;
			++skipped_logged;
		}
	}
	void MarkDumped(uint64_t seq) noexcept {
		dump_cursor_seq = seq;
		++dumped;
	}
	[[nodiscard]] uint64_t PendingUnlogged() const noexcept {
		uint64_t n        = 0;
		const uint32_t start = (head + Cap - count) % Cap;
		for (uint32_t i = 0; i < count; i++) {
			const WriterRingEntry& e = entries[(start + i) % Cap];
			if (e.seq > dump_cursor_seq && !e.logged) {
				++n;
			}
		}
		return n;
	}
};
struct WriterCensusState {
	static constexpr uint32_t kSigCap       = 1536;
	static constexpr uint32_t kPartCount    = 5; // 4 lanes + non-draw
	static constexpr uint32_t kPartCap[kPartCount]     = {512, 384, 320, 192, 128};
	static constexpr uint32_t kFirstLogPart[kPartCount] = {256, 192, 160, 96, 64};
	static constexpr uint32_t kFirstLogCap  = 768;
	static constexpr uint32_t kPreFirstLogCap = 256;
	static constexpr uint32_t kDetailPerLaneEpisode = 8;
	static constexpr uint32_t kDetailCap    = 128;
	static constexpr uint32_t kDumpPerEpisode = 384;
	static constexpr uint32_t kDumpCap      = 768;
	static constexpr uint32_t kRtCap        = 256;
	static constexpr uint32_t kOverflowRingPerPart = 32;
	static constexpr uint64_t kHashCapBytes = 16384;
	WriterCensusKey keys[kSigCap] {};
	uint64_t        counts[kSigCap] {};
	uint64_t        last_episode_seen[kSigCap] {};
	uint32_t        key_count = 0;
	uint32_t        part_count[kPartCount] {};
	uint64_t        part_overflow[kPartCount] {};
	uint32_t        first_logged_part[kPartCount] {};
	uint32_t        overflow_ring_pushed[kPartCount] {};
	uint64_t        total = 0;
	uint64_t        seq_counter = 0;
	uint64_t        lane_total[4] {};
	uint64_t        kind_total[WriterKindCount] {};
	uint64_t        refused_total   = 0;
	uint64_t        refused_unknown = 0; // lane unknown (addr unseen)
	uint32_t        first_logged    = 0;
	uint32_t        pre_first_logged = 0;
	uint32_t        detail_logged   = 0;
	uint64_t        detail_episode  = 0;
	uint32_t        ep_lane_pos[4] {};
	bool            armed           = false;
	uint64_t        last_episode    = 0;
	uint64_t        dump_episode    = 0;
	uint32_t        dump_budget     = 0;
	uint64_t        dump_trunc      = 0; // pending beyond per-episode cap
	uint64_t        rt_addrs[kRtCap] {};
	int32_t         rt_lanes[kRtCap] {};
	uint32_t        rt_count    = 0;
	uint64_t        rt_overflow = 0;
	int64_t         last_summary_ms = -1;
	WriterRing<1664> first_ring; // every first sight, logged or not
	WriterRing<512>  event_ring; // refused/non-draw/overflow events
	static constexpr uint32_t Partition(const WriterCensusKey& key) noexcept {
		return key.kind == WriterDraw && key.lane >= 0
		           ? static_cast<uint32_t>(key.lane)
		           : 4u;
	}
	void RegisterRt(uint64_t addr, int32_t lane) noexcept {
		if (addr == 0 || lane < 0 || RtLane(addr) >= 0) {
			return;
		}
		if (rt_count < kRtCap) {
			rt_addrs[rt_count] = addr;
			rt_lanes[rt_count] = lane;
			++rt_count;
		} else {
			++rt_overflow;
		}
	}
	[[nodiscard]] int32_t RtLane(uint64_t addr) const noexcept {
		for (uint32_t i = 0; i < rt_count; i++) {
			if (rt_addrs[i] == addr) {
				return rt_lanes[i];
			}
		}
		return -1;
	}
	// Episode publish: arm the ring dump for this episode.
	// Returns true once per new nonzero episode.
	bool BeginDump(uint64_t episode) noexcept {
		if (episode == 0 || episode == dump_episode) {
			return false;
		}
		dump_episode = episode;
		armed        = true;
		const uint64_t dumped_total =
		    first_ring.dumped + event_ring.dumped;
		const uint32_t session_left =
		    dumped_total < kDumpCap
		        ? static_cast<uint32_t>(kDumpCap - dumped_total)
		        : 0;
		dump_budget = session_left < kDumpPerEpisode ? session_left
		                                             : kDumpPerEpisode;
		const uint64_t pending = first_ring.PendingUnlogged() +
		                         event_ring.PendingUnlogged();
		if (pending > dump_budget) {
			dump_trunc += pending - dump_budget;
		}
		return true;
	}
	// Next ring entry to print (oldest seq across both rings),
	// within the episode dump budget. Advances the cursor.
	bool NextDump(WriterRingEntry& out) noexcept {
		if (dump_budget == 0) {
			return false;
		}
		const WriterRingEntry* a = first_ring.NextUnlogged();
		const WriterRingEntry* b = event_ring.NextUnlogged();
		if (a == nullptr && b == nullptr) {
			return false;
		}
		if (b == nullptr || (a != nullptr && a->seq < b->seq)) {
			out = *a;
			first_ring.MarkDumped(a->seq);
		} else {
			out = *b;
			event_ring.MarkDumped(b->seq);
		}
		--dump_budget;
		return true;
	}
	// Returns 1 = first sight stored, 0 = known, 2 = overflow.
	// log_out: print first-sight line now. detail_out: print
	// per-episode detail line. seq_out: this offer's seq.
	int Offer(const WriterCensusKey& key, uint64_t episode,
	          uint64_t tick, uint64_t& count_out, bool& log_out,
	          bool& detail_out, uint64_t& seq_out) noexcept {
		++total;
		seq_out = ++seq_counter;
		log_out = false;
		detail_out = false;
		count_out = 0;
		if (key.lane >= 0 && key.lane < 4) {
			++lane_total[key.lane];
		}
		if (key.kind < WriterKindCount) {
			++kind_total[key.kind];
		}
		if (key.kind == WriterRefused) {
			++refused_total;
			if (key.lane < 0) {
				++refused_unknown;
			}
		}
		if (episode != 0) {
			armed = true;
		}
		if (episode != detail_episode) {
			detail_episode = episode;
			for (uint32_t& pos : ep_lane_pos) {
				pos = 0;
			}
		}
		uint32_t lane_pos = 0xffffffffu;
		if (key.kind == WriterDraw && episode != 0 && key.lane >= 0 &&
		    key.lane < 4) {
			lane_pos = ep_lane_pos[key.lane]++;
		}
		const uint32_t part = Partition(key);
		int            result = 2;
		uint32_t       found  = kSigCap;
		for (uint32_t i = 0; i < key_count; i++) {
			if (keys[i] == key) {
				found = i;
				break;
			}
		}
		if (found != kSigCap) {
			count_out = ++counts[found];
			result    = 0;
		} else if (part_count[part] < kPartCap[part] &&
		           key_count < kSigCap) {
			keys[key_count]   = key;
			counts[key_count] = 1;
			found             = key_count;
			++key_count;
			++part_count[part];
			count_out = 1;
			result    = 1;
			if (first_logged_part[part] < kFirstLogPart[part] &&
			    first_logged < kFirstLogCap &&
			    (episode != 0 || pre_first_logged < kPreFirstLogCap)) {
				log_out = true;
				++first_logged_part[part];
				++first_logged;
				if (episode == 0) {
					++pre_first_logged;
				}
			}
			WriterRingEntry entry;
			entry.seq = seq_out;
			entry.tick = tick;
			entry.episode = episode;
			entry.sig_count = 1;
			entry.logged = log_out;
			entry.key = key;
			first_ring.Push(entry);
		} else {
			++part_overflow[part];
			if (overflow_ring_pushed[part] < kOverflowRingPerPart) {
				++overflow_ring_pushed[part];
				WriterRingEntry entry;
				entry.seq = seq_out;
				entry.tick = tick;
				entry.episode = episode;
				entry.sig_count = 0;
				entry.logged = false;
				entry.key = key;
				event_ring.Push(entry);
			}
		}
		const bool first_in_episode =
		    found != kSigCap && episode != 0 &&
		    last_episode_seen[found] != episode;
		if (found != kSigCap && episode != 0) {
			last_episode_seen[found] = episode;
		}
		// Event ring: refused occurrences, non-draw first-in-
		// episode occurrences. First sights already in first_ring.
		if (result != 1 &&
		    (key.kind == WriterRefused ||
		     (key.kind != WriterDraw && first_in_episode))) {
			WriterRingEntry entry;
			entry.seq = seq_out;
			entry.tick = tick;
			entry.episode = episode;
			entry.sig_count = count_out;
			entry.logged = false;
			entry.key = key;
			event_ring.Push(entry);
		}
		detail_out = result != 1 && lane_pos < kDetailPerLaneEpisode &&
		             detail_logged < kDetailCap;
		if (detail_out) {
			++detail_logged;
		}
		if (episode != 0) {
			last_episode = episode;
		}
		return result;
	}
	[[nodiscard]] uint64_t OverflowTotal() const noexcept {
		uint64_t n = 0;
		for (uint64_t v : part_overflow) {
			n += v;
		}
		return n;
	}
	bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
// Shared by draw TU + cache TU; both lock the mutex around
// Offer + printing so lines never interleave.
inline WriterCensusState g_writer_census;
inline std::mutex        g_writer_census_mutex;

// Burst-triggered frame witness (#335 outfix348, supersedes the
// #334 episode/frame selection): #333 proved only shared layers
// are ever bound into the board surfaces in hooked lanes;
// census/dedup cannot say which quad covers the logo slot. #334
// captured the frame after board-episode publish and got board=0
// in all 6 captures: episode publish is harness-triggered after
// the board is already on screen, so the redraw burst is past and
// later frames composite the cached panel with zero board-lane
// redraws. This core therefore triggers on the burst itself: the
// first board-lane draw after a quiet gap starts a capture that
// records EVERY board-lane draw (no dedup) plus screen-lane
// composite/present draws, ending on a quiet gap or caps. Only a
// burst with >= kQualifyBoard board draws counts toward the 3
// captures (complete=1); smaller bursts end complete=0 and do not
// consume a slot, attempts capped so menu UI cannot exhaust the
// session. Rider counters (fed by the draw TU): refused draws by
// lane (prepare_fail split out). Predicated discards and guest
// compute dispatch have NO hook in the staged files:
// predicated_hooked/compute_hooked stay 0 and silence there
// acquits nothing.
// #336: #335 plate quads sample the 4x4 null placeholder
// 442/442 while the icon sits unselected at T0; the draw TU now
// also dumps the raw guest PS descriptor table (384 B at the
// ps user_data pointer) for board-lane draws, and screen-lane
// draws drop raw bytes (header+binds only) so the byte cap
// stops truncating board draws. Selection/cap rules are pure
// helpers below, fixture-pinned.
// #340 element census: #339 ruled out visible I/O failures and
// the #336 board/panel decode found no crest quad, so the
// remaining surface is the screen lane -- but its records had
// no bytes to decode. Screen-lane records now keep raw
// idx/vb/cb bytes + the 384 B descriptor dump like board
// lanes, and kByteCap rises 96 -> 384 MiB (volume sim on the
// #336 sample: worst capture ~245 MiB projected at board-mean
// screen record cost). Record selection is unchanged: screen
// lane records present-marker draws only (sampling 1440x1232
// / 832x112 / 1024x512); a screen element sampling none of
// those is still not recorded, stated as a scope caveat.
// Slot rectangle, from evidence (REPORT.md reconciliation):
// screen 3840x2160 logo/abbrev column x[2015,2305), name column
// x[2305,3193], 10 rows y[541,1350) pitch 80.9 (#330r2 bbox).
// Panel (1440x1232) and strip (832x112) slot rects are NOT
// pinned by prior evidence; the band census below + dumped quad
// geometry pin them from this run's own data.
inline constexpr int32_t kFrameSlotScreenX0 = 2015;
inline constexpr int32_t kFrameSlotScreenX1 = 2305;
inline constexpr int32_t kFrameSlotScreenY0 = 541;
inline constexpr int32_t kFrameSlotScreenY1 = 1350;
inline constexpr int32_t kFrameNameScreenX1 = 3193;
inline constexpr uint32_t kFrameSlotRows    = 10;
// Per-row slot rect on screen; row pitch 809/10 px exactly.
inline void FrameWitnessSlotRowRect(uint32_t row, int32_t& x0,
                                    int32_t& y0, int32_t& x1,
                                    int32_t& y1) noexcept {
	x0 = kFrameSlotScreenX0;
	x1 = kFrameSlotScreenX1;
	y0 = kFrameSlotScreenY0 +
	     static_cast<int32_t>(row * 809u / 10u);
	y1 = kFrameSlotScreenY0 +
	     static_cast<int32_t>((row + 1u) * 809u / 10u);
}
// Lane: 0=832x112 1=1440x112 2=1440x1232 panel 3=screen/present
// (>=1280x720, not a board extent) 4=196x100, -1 other. Screen
// is extent-selected: no flip-buffer registry is reachable in
// the staged TUs (PresentDiag is outside them), so scene/post
// RTs >=1280x720 are included and named by extent/addr; the
// present draw is identified offline by its panel/strip sample.
[[nodiscard]] inline constexpr int32_t FrameWitnessLane(
    uint32_t w, uint32_t h) noexcept {
	if (w == 832 && h == 112) {
		return 0;
	}
	if (w == 1440 && h == 112) {
		return 1;
	}
	if (w == 1440 && h == 1232) {
		return 2;
	}
	if (w == 196 && h == 100) {
		return 4;
	}
	if (w >= 1280 && h >= 720) {
		return 3;
	}
	return -1;
}
[[nodiscard]] inline constexpr bool FrameWitnessBoardLane(
    int32_t lane) noexcept {
	return lane == 0 || lane == 1 || lane == 2 || lane == 4;
}
// #336 descriptor dump, #340 widened to the screen lane:
// board lanes + lane 3. 384 B covers the PS descriptor table
// the shader S_LOADs off s0 (image T# T0..T5 at +0..+160,
// buffer desc +192, samplers +208, const +304). For non-ed2e
// screen PSes the same 384 B at ps user_data[0..1] is dumped
// raw; offline decode must not assume the ed2e T# layout
// there (binds already name the sampled textures).
inline constexpr uint64_t kFrameWitnessDescBytes = 384;
[[nodiscard]] inline constexpr bool FrameWitnessDescDump(
    int32_t lane) noexcept {
	return FrameWitnessBoardLane(lane) || lane == 3;
}
// #336 byte budget, #340 widened to the screen lane: raw
// idx/vb/cb bytes for board lanes + lane 3 (screen-lane
// present markers were header+binds only; they flooded the
// #335 byte cap, so #340 raises the cap instead -- see
// kByteCap). Buffers <=16 KiB dump whole (cbv1 record array
// 8512/8736 B in #335, records >=37 lost at 4 KiB); larger
// buffers keep a 4 KiB prefix (blanket 16 KiB would
// re-truncate the capture, volume-sim pinned).
[[nodiscard]] inline constexpr bool FrameWitnessWantBytes(
    int32_t lane) noexcept {
	return FrameWitnessBoardLane(lane) || lane == 3;
}
[[nodiscard]] inline constexpr uint64_t FrameWitnessBufferHexCap(
    uint64_t size) noexcept {
	return size <= 16384 ? 16384 : 4096;
}
// PS descriptor-table guest address from user_data[0..1]
// (s0/s1); 0 when the stage carries fewer than 2 dwords.
[[nodiscard]] inline constexpr uint64_t FrameWitnessDescAddr(
    uint32_t lo, uint32_t hi, uint64_t count) noexcept {
	return count >= 2
	           ? (static_cast<uint64_t>(hi) << 32u) | lo
	           : 0;
}
// Quad-vs-slot coverage for offline decode, fixture-pinned:
// 0 none, 1 partial, 2 full (quad contains slot), 3 degenerate.
[[nodiscard]] inline constexpr int32_t FrameWitnessCoverage(
    int32_t qx0, int32_t qy0, int32_t qx1, int32_t qy1, int32_t sx0,
    int32_t sy0, int32_t sx1, int32_t sy1) noexcept {
	if (qx1 <= qx0 || qy1 <= qy0) {
		return 3;
	}
	if (qx1 <= sx0 || qx0 >= sx1 || qy1 <= sy0 || qy0 >= sy1) {
		return 0;
	}
	if (qx0 <= sx0 && qy0 <= sy0 && qx1 >= sx1 && qy1 >= sy1) {
		return 2;
	}
	return 1;
}
// Readback column-band census over a linear RGBA8 copy: nonzero
// texels per of 12 equal column bands + nonzero bbox. Abbrev
// rows put nonzero texels in the slot column, so the band
// profile pins the panel/strip slot x-range from the data.
inline constexpr uint32_t kFrameBandCount = 12;
inline void FrameWitnessBandCensus(const uint8_t* data,
                                   uint64_t size, uint32_t width,
                                   uint64_t bands[kFrameBandCount],
                                   uint64_t& nonzero, int32_t& x0,
                                   int32_t& y0, int32_t& x1,
                                   int32_t& y1) noexcept {
	for (uint32_t i = 0; i < kFrameBandCount; i++) {
		bands[i] = 0;
	}
	nonzero = 0;
	x0 = y0 = x1 = y1 = -1;
	if (data == nullptr || width == 0) {
		return;
	}
	for (uint64_t i = 0; i + 4 <= size; i += 4) {
		uint32_t dword = 0;
		for (uint32_t b = 0; b < 4; b++) {
			dword |= static_cast<uint32_t>(data[i + b]) << (8u * b);
		}
		if (dword == 0) {
			continue;
		}
		++nonzero;
		const uint32_t px = static_cast<uint32_t>((i / 4) % width);
		const uint32_t py = static_cast<uint32_t>((i / 4) / width);
		uint32_t       band = px * kFrameBandCount / width;
		if (band >= kFrameBandCount) {
			band = kFrameBandCount - 1;
		}
		++bands[band];
		if (x0 < 0 || static_cast<int32_t>(px) < x0) {
			x0 = static_cast<int32_t>(px);
		}
		if (y0 < 0 || static_cast<int32_t>(py) < y0) {
			y0 = static_cast<int32_t>(py);
		}
		if (static_cast<int32_t>(px) > x1) {
			x1 = static_cast<int32_t>(px);
		}
		if (static_cast<int32_t>(py) > y1) {
			y1 = static_cast<int32_t>(py);
		}
	}
}
struct FrameWitnessState {
	static constexpr uint32_t kMaxDraws     = 16000;
	static constexpr uint32_t kMaxCaptures  = 3;
	static constexpr uint32_t kMaxAttempts  = 12;
	static constexpr uint64_t kQualifyBoard = 500;
	static constexpr int64_t  kQuietStartMs = 2000;
	static constexpr int64_t  kQuietEndMs   = 750;
	static constexpr int64_t  kCaptureMs    = 10000;
	static constexpr uint64_t kByteCap      = 384ull << 20; // #340
	// phase: 0 idle (watching for burst onset), 2 capturing
	uint32_t phase          = 0;
	uint64_t seen_episode   = 0;
	uint64_t episode        = 0;
	uint32_t captures_done  = 0;
	uint32_t attempts       = 0;
	int64_t  capture_start_ms = 0;
	int64_t  last_board_ms    = -1;
	int64_t  capture_frame  = -1;
	uint32_t ordinal        = 0;
	uint64_t board_draws    = 0;
	uint64_t screen_draws   = 0;
	uint64_t overflow       = 0;
	uint64_t bytes_written  = 0;
	uint64_t bytes_skipped  = 0;
	uint64_t read_fail      = 0;
	uint64_t file_fail      = 0;
	uint64_t present_markers = 0;
	uint64_t desc_dumps      = 0; // #336 board desc dumps ok
	uint64_t desc_fail       = 0; // #336 board desc dumps failed
	// Rider counters. Index lane+1.
	uint64_t refused_by_lane[6] {};
	uint64_t prepare_fail   = 0;
	uint32_t predicated_hooked = 0; // no hook in staged files
	uint32_t compute_hooked    = 0; // no hook in staged files
	int64_t  last_summary_ms   = -1;
	// One draw offer (every colour draw). Sets begin/record/end/
	// complete for the caller; record means dump this draw
	// (ordinal_out is the caller-visible ordinal). complete on
	// end means the burst qualified (>= kQualifyBoard board
	// draws) and consumed one of the kMaxCaptures slots.
	void Offer(uint64_t episode_in, int64_t now_ms,
               int64_t frame_num, int32_t lane, bool present_marker,
               bool& begin, bool& record, bool& end,
               bool& complete, uint32_t& ordinal_out) noexcept {
		begin = record = end = complete = false;
		ordinal_out = 0;
		const bool board = FrameWitnessBoardLane(lane);
		if (phase == 0) {
			if (!board) {
				return;
			}
			const bool quiet = last_board_ms < 0 ||
			                   now_ms - last_board_ms >= kQuietStartMs;
			last_board_ms = now_ms;
			if (!quiet || captures_done >= kMaxCaptures ||
			    attempts >= kMaxAttempts) {
				return;
			}
			seen_episode     = episode_in;
			episode          = episode_in;
			phase            = 2;
			++attempts;
			capture_start_ms = now_ms;
			capture_frame    = frame_num;
			ordinal          = 0;
			board_draws      = 0;
			screen_draws     = 0;
			overflow         = 0;
			bytes_written    = 0;
			bytes_skipped    = 0;
			present_markers  = 0;
			desc_dumps       = 0;
			desc_fail        = 0;
			begin            = true;
			// fall through: record this draw below
		} else {
			const bool quiet_end =
			    !board && last_board_ms >= 0 &&
			    now_ms - last_board_ms > kQuietEndMs;
			if (quiet_end ||
			    now_ms - capture_start_ms > kCaptureMs) {
				end      = true;
				complete = board_draws >= kQualifyBoard;
				if (complete) {
					++captures_done;
				}
				phase = 0;
				if (board) {
					last_board_ms = now_ms;
				}
				return;
			}
			if (board) {
				last_board_ms = now_ms;
			}
		}
		if (present_marker) {
			++present_markers;
		}
		// Record board-lane draws and composite/present screen
		// draws only; other screen draws are scene volume the
		// #334 dump proved useless (277 MB, board=0).
		if (!board && !(lane == 3 && present_marker)) {
			return;
		}
		if (ordinal >= kMaxDraws) {
			++overflow;
			return;
		}
		ordinal_out = ordinal++;
		record      = true;
		if (board) {
			++board_draws;
		} else {
			++screen_draws;
		}
	}
	// #336 byte-cap accounting: true = line fits and is
	// counted written; false = counted bytes_skipped, caller
	// must not emit the line. Cap itself unchanged.
	bool NoteLine(uint64_t line_bytes) noexcept {
		if (bytes_written + line_bytes > kByteCap) {
			bytes_skipped += line_bytes;
			return false;
		}
		bytes_written += line_bytes;
		return true;
	}
	void NoteDesc(bool ok) noexcept {
		if (ok) {
			++desc_dumps;
		} else {
			++desc_fail;
		}
	}
	void NoteRefused(int32_t lane, bool is_prepare_fail) noexcept {
		const uint32_t idx =
		    lane < 0 ? 0u : static_cast<uint32_t>(lane) + 1u;
		if (idx < 6) {
			++refused_by_lane[idx];
		}
		if (is_prepare_fail) {
			++prepare_fail;
		}
	}
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
inline FrameWitnessState g_frame_witness;
inline std::mutex        g_frame_witness_mutex;

// Whole-session texture first-seen census (#341 outfix348):
// #340's screen lane recorded present-marker draws only
// (sampling 1440x1232 / 832x112 / 1024x512 in pixel images),
// so a direct crest overlay sampling none of those was
// excluded by construction and "only plate" cannot acquit
// the screen. This census has no lane/marker/episode
// trigger: the draw TU offers every bound texture of every
// prepared draw (vertex span + pixel, images + table_images)
// and each NEW key is logged once to a file. Key = tex
// addr/format/extent + RT extent (colour target 0) + ps/vs
// hash + stage (0 vertex, 1 pixel) + lane (0 images,
// 1 table_images) + board_active; stage/lane/vs are in the
// key so a vertex/table first sight cannot hide the pixel/
// images sighting the crest question turns on. Layer/level/
// slot/root/tex size are provenance on the line, not key
// fields. board_active: a board-lane RT draw (1440x1232 /
// 832x112 / 1440x112 / 196x100 on ANY colour target) or a
// present-marker composite draw (sampling 1440x1232 /
// 832x112 / 1440x112 / 1024x512 in pixel images OR
// table_images -- #340's marker omitted 1440x112 and the
// table lane) refreshed the board clock within
// kBoardWindowMs. Panel draws repeat every frame during a
// board burst (#340 captures span 34-37 frames) and the
// composite repeats every frame the board is on screen, so
// refresh cadence is far inside the 3000 ms window; the
// window is far inside hub<->game transition times, and
// each line carries ms_since_board so decode can re-
// threshold. The key carries board_active, so one texture
// logs once inactive and once active. Fixed open-addressing
// table (no allocation, no <unordered_set> in this header):
// kTableSlots = 2x kKeyCap bounds load at 1/2. NEVER stack-
// allocate TexSeenState (the table is ~6 MiB); the draw TU
// owns the inline global below under g_texseen_mutex (the
// g_frame_witness pattern: Offer + file write + summary
// under one lock, one lock per draw). Binding is not
// sampling: a descriptor the shader never reads still logs;
// RT/PS on the line is the follow-up discriminator. Address
// reuse with identical key fields is invisible by design.
[[nodiscard]] inline constexpr bool TexSeenBoardRt(
    uint32_t w, uint32_t h) noexcept {
	return (w == 1440 && h == 1232) || (w == 832 && h == 112) ||
	       (w == 1440 && h == 112) || (w == 196 && h == 100);
}
[[nodiscard]] inline constexpr bool TexSeenPresentMarkerTex(
    uint32_t w, uint32_t h) noexcept {
	return (w == 1440 && h == 1232) || (w == 832 && h == 112) ||
	       (w == 1440 && h == 112) || (w == 1024 && h == 512);
}
struct TexSeenKey {
	uint64_t addr         = 0;
	uint64_t ps_hash      = 0;
	uint64_t vs_hash      = 0;
	uint32_t fmt          = 0;
	uint32_t width        = 0;
	uint32_t height       = 0;
	uint32_t rt_width     = 0;
	uint32_t rt_height    = 0;
	uint32_t stage        = 0; // 0 vertex, 1 pixel
	uint32_t lane         = 0; // 0 images, 1 table_images
	bool     board_active = false;
	[[nodiscard]] bool operator==(const TexSeenKey& o) const noexcept {
		return addr == o.addr && ps_hash == o.ps_hash &&
		       vs_hash == o.vs_hash && fmt == o.fmt &&
		       width == o.width && height == o.height &&
		       rt_width == o.rt_width && rt_height == o.rt_height &&
		       stage == o.stage && lane == o.lane &&
		       board_active == o.board_active;
	}
};
struct TexSeenState {
	static constexpr uint32_t kKeyCap        = 65536;
	static constexpr uint32_t kTableSlots    = 131072;
	static constexpr int64_t  kBoardWindowMs = 3000;
	TexSeenKey slots[kTableSlots] {};
	bool       occupied[kTableSlots] {};
	uint32_t   key_count         = 0;
	uint32_t   board_active_keys = 0;
	uint64_t   draws             = 0;
	uint64_t   bindings          = 0;
	uint64_t   overflow          = 0; // new-key offers past cap
	uint64_t   null_addr         = 0; // bound, addr == 0 offers
	uint64_t   refresh_board     = 0;
	uint64_t   refresh_present   = 0;
	uint64_t   file_fail         = 0;
	int64_t    last_board_ms     = -1;
	int64_t    last_summary_ms   = -1;
	// Board-clock refresh, called before the draw's bindings
	// are offered so a board/composite draw's own textures
	// are board_active=1.
	void NoteRefresh(int64_t now_ms, bool board_rt,
	                 bool present_marker) noexcept {
		if (board_rt) {
			++refresh_board;
		}
		if (present_marker) {
			++refresh_present;
		}
		if (board_rt || present_marker) {
			last_board_ms = now_ms;
		}
	}
	[[nodiscard]] bool BoardActive(int64_t now_ms) const noexcept {
		return last_board_ms >= 0 && now_ms >= last_board_ms &&
		       now_ms - last_board_ms <= kBoardWindowMs;
	}
	[[nodiscard]] int64_t MsSinceBoard(int64_t now_ms) const noexcept {
		return last_board_ms < 0 ? -1 : now_ms - last_board_ms;
	}
	[[nodiscard]] static uint64_t Hash(const TexSeenKey& k) noexcept {
		uint64_t h = 0xcbf29ce484222325ull;
		const auto mix = [&h](uint64_t v) {
			h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
		};
		mix(k.addr);
		mix(k.ps_hash);
		mix(k.vs_hash);
		mix((static_cast<uint64_t>(k.fmt) << 32u) | k.width);
		mix((static_cast<uint64_t>(k.height) << 32u) | k.rt_width);
		mix((static_cast<uint64_t>(k.rt_height) << 32u) |
		    (static_cast<uint64_t>(k.stage) << 8u) |
		    (static_cast<uint64_t>(k.lane) << 4u) |
		    (k.board_active ? 1ull : 0ull));
		return h;
	}
	// Returns 1 = new key stored (log it), 0 = known key,
	// 2 = overflow (cap reached, not stored; every such
	// offer counted, so overflow>0 voids absence claims).
	int Offer(const TexSeenKey& key) noexcept {
		uint32_t idx = static_cast<uint32_t>(Hash(key)) &
		               (kTableSlots - 1u);
		for (uint32_t probe = 0; probe < kTableSlots; probe++) {
			if (!occupied[idx]) {
				if (key_count >= kKeyCap) {
					++overflow;
					return 2;
				}
				occupied[idx] = true;
				slots[idx]    = key;
				++key_count;
				if (key.board_active) {
					++board_active_keys;
				}
				return 1;
			}
			if (slots[idx] == key) {
				return 0;
			}
			idx = (idx + 1u) & (kTableSlots - 1u);
		}
		++overflow; // table full (unreachable at load <= 1/2)
		return 2;
	}
	// Summary at most every 60 s; first call arms the clock.
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
inline TexSeenState g_texseen;
inline std::mutex   g_texseen_mutex;

// Visible-board frame capture (#342 outfix348): #341's census
// is VOID (board_active saturated by the present-marker
// refresh; key churn overflow 70M), and Claude (chat 82918398)
// ruled out a slim-key census #342: a ps outside the key
// dedups away, no window fixes the cached-panel composite,
// and a generic UI ps can draw both scorebug and overlay.
// Instead: trigger while the defective board is on screen and
// log EVERY prepared draw of the next complete frames with
// NO dedup, then intersect with the logo slots offline. The
// harness v108 already writes the episode trigger file
// (episodedump303.trigger: epoch-ms token, label LEADERS-F2,
// count) on board detection, overwriting it with a fresh
// token per episode; the arm points
// KYTY_MAGENTA_FRAMECAP_TRIGGER at that file, so no harness
// change is needed. The draw TU polls it at most once per
// frame (first draw of a new frame number): one fopen + a
// <=128-byte read + FNV hash per frame (~60/s against ~5800
// draws/frame measured in #341; idle cost per draw is one
// config check + one frame-number compare). A new appearance
// is: file present with a content hash different from the
// last observed, or present after an observed absence
// (delete/recreate also works). The first poll baselines any
// pre-existing file without triggering (stale defense; the
// arm also clears the file). On a new appearance the capture
// is pending until the frame number changes, then records
// kFrames complete frames [start, start+kFrames) and ends at
// the first draw of frame start+kFrames (not recorded), so a
// partial frame is never captured; a frame-number jump or
// reset ends the capture early and the end line + decoder
// frame list show it. One capture per appearance: an
// appearance during a capture (or while pending) is counted
// (triggers_during) and does not queue; the next episode's
// fresh token re-triggers. Caps: kLineCap lines and kByteCap
// bytes per capture (overflow counted, draws past either cap
// are not written, so overflow>0 voids absence claims), at
// most kMaxCaptures captures per session (further
// appearances refused + counted). Pure state here; the draw
// TU owns file I/O under g_framecap_mutex (the g_texseen
// pattern: one lock per recorded draw, one per frame idle).
struct FrameCapState {
	static constexpr int64_t  kFrames      = 3;
	static constexpr uint32_t kMaxCaptures = 4;
	static constexpr uint32_t kLineCap     = 200000;
	static constexpr uint64_t kByteCap     = 64ull << 20;
	static constexpr int      kNone        = 0;
	static constexpr int      kBegin       = 1;
	static constexpr int      kRecord      = 2;
	static constexpr int      kEnd         = 4;
	bool     baselined       = false;
	bool     trigger_latched = false;
	uint64_t last_trigger_hash = 0;
	bool     pending         = false;
	bool     capturing       = false;
	int64_t  pending_frame   = -1;
	int64_t  start_frame     = -1;
	int64_t  last_poll_frame = -1;
	uint32_t capture_id      = 0; // current/last capture, 1-based
	uint32_t captures_started = 0;
	uint32_t captures_done    = 0;
	uint64_t polls            = 0;
	uint64_t triggers         = 0; // new appearances accepted+refused
	uint64_t triggers_during  = 0; // appearance while pending/capturing
	uint64_t refused_cap      = 0; // appearance past kMaxCaptures
	uint64_t draws_recorded   = 0; // draws offered while capturing
	uint64_t lines            = 0;
	uint64_t bytes            = 0;
	uint64_t overflow         = 0; // draws past line/byte cap
	uint64_t binds            = 0; // bound textures logged
	uint64_t file_fail        = 0; // dump-file open failures
	uint64_t file_fail_draws  = 0; // draws with no dump file
	uint32_t lines_this       = 0;
	uint64_t bytes_this       = 0;
	uint64_t draws_this       = 0;
	uint64_t overflow_this    = 0;
	int64_t  last_summary_ms  = -1;
	// One trigger-file poll (draw TU: at most once per frame).
	// Returns true iff this appearance arms a pending capture.
	bool NoteTrigger(bool present, uint64_t content_hash,
	                 int64_t frame) noexcept {
		++polls;
		last_poll_frame = frame;
		if (!baselined) {
			baselined         = true;
			trigger_latched   = present;
			last_trigger_hash = content_hash;
			return false;
		}
		if (!present) {
			trigger_latched = false;
			return false;
		}
		if (trigger_latched && content_hash == last_trigger_hash) {
			return false;
		}
		trigger_latched   = true;
		last_trigger_hash = content_hash;
		++triggers;
		if (pending || capturing) {
			++triggers_during;
			return false;
		}
		if (captures_started >= kMaxCaptures) {
			++refused_cap;
			return false;
		}
		pending       = true;
		pending_frame = frame;
		return true;
	}
	// Per-draw frame gate. kBegin|kRecord on the first draw of
	// the first captured frame, kRecord inside the capture,
	// kEnd on the first draw past it (not recorded), else
	// kNone. A pending capture starts only on a frame change,
	// so the trigger frame itself (partial) is never recorded.
	int NoteDrawFrame(int64_t frame) noexcept {
		if (pending && frame != pending_frame) {
			pending         = false;
			capturing       = true;
			start_frame     = frame;
			capture_id      = ++captures_started;
			lines_this      = 0;
			bytes_this      = 0;
			draws_this      = 0;
			overflow_this   = 0;
			return kBegin | kRecord;
		}
		if (capturing) {
			if (frame < start_frame ||
			    frame >= start_frame + kFrames) {
				capturing = false;
				++captures_done;
				return kEnd;
			}
			return kRecord;
		}
		return kNone;
	}
	// One recorded draw's line: true = write it, false = past
	// the line or byte cap (counted overflow; the draw still
	// counts in draws_this/draws_recorded so the end line
	// shows exactly how much was dropped).
	bool NoteLine(uint64_t line_bytes) noexcept {
		++draws_this;
		++draws_recorded;
		if (lines_this >= kLineCap ||
		    bytes_this + line_bytes > kByteCap) {
			++overflow_this;
			++overflow;
			return false;
		}
		++lines_this;
		++lines;
		bytes_this += line_bytes;
		bytes += line_bytes;
		return true;
	}
	// Summary at most every 60 s; first call arms the clock.
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
inline FrameCapState g_framecap;
inline std::mutex    g_framecap_mutex;

// Packet disposition census + UI quad capture (#343
// outfix348): #342 proved the board lane binds no per-team
// crest (98 UI draws/frame, icon idx6 binds the same g175
// 64x64 every row), and #335/#336/#338 already proved a
// plate quad is emitted, covers the slot and binds the g173
// placeholder in the guest descriptor -- so the open
// packet-level question is whether a SECOND slot quad is
// ever emitted and refused/predicated/zero-counted before
// the prepared-draw hook. This core counts every reachable
// guest draw packet into a board RT during the framecap
// window by disposition: prepared (FrameCapDraw), refused
// subkinds 0..11 (WriterCensusRefused sites: zero_index,
// zero_auto, mesh_zero, dbg_skip, invalid_vs, topology,
// prepare_fail, rect_list, metadata_consumed,
// depthcopy_consumed, emit_null, indirect_refused),
// depth-copy and resolve successes (WriterCensusSimple).
// Lanes: 0 panel 1440x1232, 1 strip 832x112, 2 1440x112,
// 3 196x100, 4 3840x1080, 5 unknown extent (register extent
// 0x0 and dst addr not a known board RT), 6 other known
// extent. Unknown-extent packets whose dst addr matches a
// board RT registered by a prepared draw take that lane.
// Window attribution is by frame number: in-window is
// [start, start+3) while capturing, or pending_frame+1
// while pending (refused packets of the first capture frame
// can precede its first prepared draw; capture counters
// reset when pending is first observed, not at begin).
// Packets in the pending (trigger) frame count in a
// separate pending bucket -- that frame is partial and
// never part of a capture. Packets with a frame inside the
// last completed window but arriving after it closed count
// as late. Everything else is outside (session counters
// still exact, so the summary proves the hooks are live).
// Non-prepared in-window packets in lanes 0..5 get one file
// line each, cap kLineCap/capture, overflow counted;
// counters are exact past the line cap. Prepared packets
// are counted only -- their framecap draw line is the
// record, and the decoder reconciles the counts. NOT
// reachable in the staged files, stated: CP-predicated
// discards and guest compute dispatch have no hook
// (predicated_hooked/compute_hooked stay 0), blit/cache
// copy-clear-upload lanes are not window-scoped, ps hash is
// 0 at pre-prepare refusal sites (shader not resolved yet),
// indirect executed counts are unknown (one packet counted
// once), and a packet that never reaches
// DrawIndex/DrawAuto/DrawAutoIndirect is invisible here.
// Pure state; the draw TU owns file I/O under
// g_packetcap_mutex (lock order framecap -> packetcap).
[[nodiscard]] inline constexpr int32_t UiCapRtLane(uint32_t w,
                                                   uint32_t h) noexcept {
	if (w == 1440 && h == 1232) {
		return 0;
	}
	if (w == 832 && h == 112) {
		return 1;
	}
	if (w == 1440 && h == 112) {
		return 2;
	}
	if (w == 196 && h == 100) {
		return 3;
	}
	if (w == 3840 && h == 1080) {
		return 4;
	}
	return -1;
}
[[nodiscard]] inline constexpr bool UiCapWanted(const MagentaConfig& cfg,
                                                uint64_t ps_hash, uint32_t w,
                                                uint32_t h) noexcept {
	return cfg.ui_cap != 0 && cfg.frame_cap != 0 && !cfg.parse_error &&
	       ps_hash == cfg.ui_cap_ps && UiCapRtLane(w, h) >= 0;
}
enum PacketDisp : uint32_t {
	PacketPrepared    = 0,
	PacketRefusedBase = 1, // + WriterRefusedSub 0..11
	PacketDepthCopy   = 13,
	PacketResolve     = 14,
	PacketResolveSame = 15,
	PacketDispCount   = 16,
};
[[nodiscard]] inline const char* PacketDispName(uint32_t disp) noexcept {
	if (disp == PacketPrepared) {
		return "prepared";
	}
	if (disp >= PacketRefusedBase && disp < PacketDepthCopy) {
		return WriterRefusedName(disp - PacketRefusedBase);
	}
	if (disp == PacketDepthCopy) {
		return "depth_copy";
	}
	if (disp == PacketResolve) {
		return "resolve";
	}
	if (disp == PacketResolveSame) {
		return "resolve_same";
	}
	return "?";
}
struct PacketCapState {
	static constexpr uint32_t kLanes   = 7; // 0..4 board, 5 unknown, 6 other
	static constexpr uint32_t kLineCap = 4096;
	static constexpr uint32_t kRtCap   = 256;
	bool     pending       = false;
	bool     capturing     = false;
	int64_t  pending_frame = -1;
	int64_t  start_frame   = -1;
	int64_t  last_start    = -1;
	uint32_t capture_id    = 0;
	uint64_t session[PacketDispCount][kLanes] {};
	uint64_t capture[PacketDispCount][kLanes] {};
	uint64_t pending_bucket[PacketDispCount][kLanes] {};
	uint64_t outside            = 0;
	uint64_t late               = 0;
	uint64_t lines_this         = 0;
	uint64_t lines              = 0;
	uint64_t line_overflow_this = 0;
	uint64_t line_overflow      = 0;
	uint64_t file_fail          = 0;
	uint64_t rt_addrs[kRtCap] {};
	int32_t  rt_lanes[kRtCap] {};
	uint32_t rt_count      = 0;
	uint64_t rt_overflow   = 0;
	int64_t  last_summary_ms = -1;
	// FrameCapDraw mirrors its window here on every call that
	// reaches it (first draw of each frame idle, every draw
	// while pending/capturing). Capture counters reset when
	// pending is first observed so refused packets of the
	// first capture frame, which can precede its first
	// prepared draw, are not wiped at begin.
	void NoteWindow(bool p, bool c, int64_t pf, int64_t sf,
	                uint32_t cap) noexcept {
		if (p && !pending) {
			for (auto& row: capture) {
				for (auto& v: row) {
					v = 0;
				}
			}
			lines_this         = 0;
			line_overflow_this = 0;
			capture_id         = cap;
		}
		if (!c && capturing) {
			last_start = start_frame;
		}
		pending       = p;
		capturing     = c;
		pending_frame = pf;
		start_frame   = sf;
		if (c) {
			capture_id = cap;
		}
	}
	void RegisterRt(uint64_t addr, int32_t lane) noexcept {
		if (addr == 0 || lane < 0 || lane > 4) {
			return;
		}
		for (uint32_t i = 0; i < rt_count; i++) {
			if (rt_addrs[i] == addr) {
				rt_lanes[i] = lane;
				return;
			}
		}
		if (rt_count >= kRtCap) {
			++rt_overflow;
			return;
		}
		rt_addrs[rt_count] = addr;
		rt_lanes[rt_count] = lane;
		++rt_count;
	}
	[[nodiscard]] int32_t LaneFor(uint64_t addr, uint32_t w,
	                              uint32_t h) const noexcept {
		const int32_t lane = UiCapRtLane(w, h);
		if (lane >= 0) {
			return lane;
		}
		if (w == 0 && h == 0) {
			for (uint32_t i = 0; i < rt_count; i++) {
				if (rt_addrs[i] == addr && addr != 0) {
					return rt_lanes[i];
				}
			}
			return 5; // unknown extent, unknown addr
		}
		return 6; // known non-board extent
	}
	// One packet. Returns 1 = in-window, write a file line;
	// 2 = in-window counted, no line (prepared, other lane,
	// or line cap); 3 = pending-frame bucket; 4 = late;
	// 0 = outside. Session counters are always exact.
	int Offer(uint32_t disp, int64_t frame, uint64_t addr, uint32_t w,
	          uint32_t h, int32_t& lane_out) noexcept {
		if (disp >= PacketDispCount) {
			disp = PacketPrepared;
		}
		const int32_t lane = LaneFor(addr, w, h);
		lane_out           = lane;
		if (disp == PacketPrepared) {
			RegisterRt(addr, lane);
		}
		++session[disp][lane];
		const bool in_window =
		    (capturing && frame >= start_frame &&
		     frame < start_frame + FrameCapState::kFrames) ||
		    (pending && frame == pending_frame + 1);
		if (in_window) {
			++capture[disp][lane];
			if (disp != PacketPrepared && lane <= 5) {
				if (lines_this < kLineCap) {
					++lines_this;
					++lines;
					return 1;
				}
				++line_overflow_this;
				++line_overflow;
			}
			return 2;
		}
		if (pending && frame == pending_frame) {
			++pending_bucket[disp][lane];
			return 3;
		}
		if (last_start >= 0 && frame >= last_start &&
		    frame < last_start + FrameCapState::kFrames) {
			++late;
			return 4;
		}
		++outside;
		return 0;
	}
	[[nodiscard]] uint64_t CaptureSum(uint32_t disp_lo, uint32_t disp_hi,
	                                  int32_t lane_hi) const noexcept {
		uint64_t total = 0;
		for (uint32_t d = disp_lo; d <= disp_hi && d < PacketDispCount;
		     d++) {
			for (int32_t l = 0; l <= lane_hi && l < 7; l++) {
				total += capture[d][l];
			}
		}
		return total;
	}
	[[nodiscard]] bool SummaryDue(int64_t now_ms) noexcept {
		if (last_summary_ms < 0) {
			last_summary_ms = now_ms;
			return false;
		}
		if (now_ms - last_summary_ms >= 60000) {
			last_summary_ms = now_ms;
			return true;
		}
		return false;
	}
};
inline PacketCapState g_packetcap;
inline std::mutex     g_packetcap_mutex;
// UI quad capture counters (#343): guarded by
// g_framecap_mutex (only FrameCapDraw touches it). Caps:
// kDrawCap UI draws per capture (real #342 max 208/capture,
// 98/frame), kRawBytesPerDraw gathered vertex + index +
// constant-buffer raw bytes per draw (hex is 2x on the
// line); overflow/truncation/read failures counted, never
// silent.
struct UiCapState {
	static constexpr uint32_t kDrawCap         = 1024;
	static constexpr uint64_t kRawBytesPerDraw = 16384;
	uint32_t draws_this    = 0;
	uint32_t overflow_this = 0;
	uint64_t draws         = 0;
	uint64_t overflow      = 0;
	uint64_t raw_bytes     = 0;
	uint64_t read_fail     = 0;
	uint64_t trunc_draws   = 0;
	void     BeginCapture() noexcept {
		draws_this    = 0;
		overflow_this = 0;
	}
	bool NoteDraw() noexcept {
		if (draws_this >= kDrawCap) {
			++overflow_this;
			++overflow;
			return false;
		}
		++draws_this;
		++draws;
		return true;
	}
	void NoteBytes(uint64_t bytes, uint32_t fails, bool trunc) noexcept {
		raw_bytes += bytes;
		read_fail += fails;
		if (trunc) {
			++trunc_draws;
		}
	}
};
inline UiCapState g_uicap;
// Drawn-vertex set for one UI draw: distinct vertex ids in
// first-use order (index values + vertex_offset, restart
// markers excluded and counted), cap kMax with trunc flag.
struct UiCapVertices {
	static constexpr uint32_t kMax = 256;
	uint32_t vids[kMax] {};
	uint32_t count   = 0;
	uint32_t restart = 0;
	bool     trunc   = false;
	int64_t  min_vid = -1;
	int64_t  max_vid = -1;
	void     Add(int64_t vid) noexcept {
		if (vid < 0) {
			trunc = true;
			return;
		}
		if (min_vid < 0 || vid < min_vid) {
			min_vid = vid;
		}
		if (vid > max_vid) {
			max_vid = vid;
		}
		for (uint32_t i = 0; i < count; i++) {
			if (vids[i] == static_cast<uint32_t>(vid)) {
				return;
			}
		}
		if (count >= kMax) {
			trunc = true;
			return;
		}
		vids[count++] = static_cast<uint32_t>(vid);
	}
};
[[nodiscard]] inline UiCapVertices UiCapParseIndices(
    const uint8_t* data, uint64_t size, uint32_t elem, uint32_t count,
    int32_t vertex_offset) noexcept {
	UiCapVertices out;
	if (data == nullptr || elem == 0 || elem > 4) {
		out.trunc = count != 0;
		return out;
	}
	const uint32_t restart_mark =
	    elem == 1 ? 0xffu : elem == 2 ? 0xffffu : 0xffffffffu;
	for (uint32_t i = 0; i < count; i++) {
		const uint64_t off = static_cast<uint64_t>(i) * elem;
		if (off + elem > size) {
			out.trunc = true;
			break;
		}
		uint32_t value = 0;
		for (uint32_t b = 0; b < elem; b++) {
			value |= static_cast<uint32_t>(data[off + b]) << (8u * b);
		}
		if (value == restart_mark) {
			++out.restart;
			continue;
		}
		out.Add(static_cast<int64_t>(value) + vertex_offset);
	}
	return out;
}
[[nodiscard]] inline UiCapVertices UiCapSequentialVertices(
    uint32_t first, uint32_t count) noexcept {
	UiCapVertices out;
	for (uint32_t i = 0; i < count; i++) {
		out.Add(static_cast<int64_t>(first) + i);
	}
	return out;
}

// Narrowed deep capture (#344 outfix348, widened #345): #343 proved the
// strip icon idx6 draw binds p0i3=g173 placeholder on every
// row and p0i4=g173 (not the 2048 atlas) on exactly the
// playing-team rows, but uicap truncated cbv1 sz8624 / cbv2
// sz43904 at 2048 B and ui_vb/ui_attr/ui_verts were empty
// (buffers_num=resources_num=0 -- the VS vertex-pulls from
// buffer_sources; index values are (slot<<16)|corner,
// vertex_offset=0, elem=4). Binding is not sampling: the
// discriminator is the full constant/descriptor state of
// the idx6 draws plus the PS guest disassembly (arm also
// sets KYTY_DBG_DUMP_SHADERS for PS+VS; dump fires at
// compile time on a live run only). Deepcap appends to the
// framecap line ONLY for UI-ps draws into strip 832x112
// (lane 1) or panel 1440x1232 (lane 0). #344 took idx6
// only; #345 widens to the logo-quad draws themselves --
// panel idx 6/24/30/42, strip idx 6/54/60/72/78/84/90/102
// (idx6 kept as control) -- because #344's PS/VS disasm
// proved the playing-row logo quad is sel1 (descriptor
// offset32 = p0i4) in those batched/panel draws, while
// descriptor hex existed only for idx6. Per-draw fields are
// unchanged, so the sel1 T# is hex-verified on the logo
// draw itself (user_data + descriptor table + index values
// + record table in buffer_sources). Binds are the parsed
// guest T# (binding.desc.info); no resolver substitution
// exists in the staged tree (platesub is env-gated, off),
// so no fallback flag is emitted.
// Per draw: EVERY buffer_source of EVERY vertex stage +
// pixel (uicap capped first-8/stage, first VS only), full
// hex, per-source cap kSourceCap (128 KiB = 2.9x the real
// 43904 max) and per-draw unique-raw cap kRawPerDraw;
// over-cap sources emit header only + trunc bit, never a
// silent prefix. Dedup is hash-verified per capture: same
// addr+size+FNV-1a hash -> dup_of=<id> (the full hex is in
// this capture under that id, so decode is still complete
// and a content change at the same addr re-dumps).
// VS/PS user_data full (kUserCap dwords; real 2) plus the
// pointed descriptor table kDescBytes=512 B full hex per
// stage (covers the #336 384 B PS layout T0..T5 +0..160,
// buffer +192, samplers +208, const +304, with headroom;
// raw dwords are the guest descriptors for all p slots).
// Index addr/elem/bytes/values + vertex_offset/first_vertex
// explicit; vb/attr descriptors explicit (zero counts are
// evidence of vertex pull), gathered vertex records if
// buffers ever appear. Trunc bits on the line: 1 indirect,
// 2 source over cap/budget (header only), 4 index/vid cap,
// 8 user/shader dword cap, 16 descriptor table short/read
// fail, 32 dedup registry overflow (hex still emitted),
// 64 source read fail (header only). Counters exact,
// overflow/read_fail/trunc never silent. Pure state; the
// draw TU owns guest reads (chunked 8 KiB -- the frame-
// witness 16 KiB thread_local buffer must never see a
// 43904 B read) under g_framecap_mutex.
// #345 widened index set per lane (real #344 capture 2:
// panel 24/30/42 + strip 54/60/72/78/84/90/102 are the
// logo-quad/batched draws, idx6 the control; 100 added
// draws/capture, 218 total vs kDrawCap 512).
[[nodiscard]] inline constexpr bool DeepCapIndexWanted(
    int32_t lane, uint32_t index_count) noexcept {
	if (lane == 0) { // panel 1440x1232
		return index_count == 6 || index_count == 24 ||
		       index_count == 30 || index_count == 42;
	}
	if (lane == 1) { // strip 832x112
		return index_count == 6 || index_count == 54 ||
		       index_count == 60 || index_count == 72 ||
		       index_count == 78 || index_count == 84 ||
		       index_count == 90 || index_count == 102;
	}
	return false;
}
[[nodiscard]] inline constexpr bool DeepCapWanted(
    const MagentaConfig& cfg, uint64_t ps_hash, uint32_t w,
    uint32_t h, uint32_t index_count) noexcept {
	const int32_t lane = UiCapRtLane(w, h);
	return cfg.deep_cap != 0 && cfg.frame_cap != 0 &&
	       !cfg.parse_error && ps_hash == cfg.ui_cap_ps &&
	       DeepCapIndexWanted(lane, index_count);
}
[[nodiscard]] inline constexpr uint64_t DeepCapHashBytes(
    const uint8_t* data, uint64_t size, uint64_t hash) noexcept {
	for (uint64_t i = 0; i < size; i++) {
		hash ^= data[i];
		hash *= 0x100000001b3ull;
	}
	return hash;
}
inline constexpr uint64_t kDeepCapHashSeed = 0xcbf29ce484222325ull;
// Index value split (#343 strip/panel idx6: (slot<<16)|corner,
// corner 0..3, vertex_offset=0). Decoder/fixture pinned.
[[nodiscard]] inline constexpr uint32_t DeepCapIndexHi(
    uint32_t value) noexcept {
	return value >> 16u;
}
[[nodiscard]] inline constexpr uint32_t DeepCapIndexLo(
    uint32_t value) noexcept {
	return value & 0xffffu;
}
struct DeepCapState {
	static constexpr uint32_t kDrawCap    = 512;
	static constexpr uint64_t kSourceCap  = 131072;
	static constexpr uint64_t kRawPerDraw = 262144;
	static constexpr uint64_t kDescBytes  = 512;
	static constexpr uint32_t kUserCap    = 256;
	static constexpr uint32_t kIndexCap   = 128; // #345: idx102
	static constexpr uint32_t kRegistryCap = 1024;
	uint32_t draws_this    = 0;
	uint32_t overflow_this = 0;
	uint64_t draws         = 0;
	uint64_t overflow      = 0;
	uint64_t raw_bytes     = 0; // unique hex raw bytes emitted
	uint64_t read_bytes    = 0; // guest bytes read (incl. dup checks)
	uint64_t read_fail     = 0;
	uint64_t trunc_draws   = 0;
	uint64_t dedup_hits    = 0;
	uint64_t registry_overflow = 0;
	uint64_t reg_addr[kRegistryCap] {};
	uint64_t reg_size[kRegistryCap] {};
	uint64_t reg_hash[kRegistryCap] {};
	uint32_t reg_count = 0;
	void     BeginCapture() noexcept {
		draws_this    = 0;
		overflow_this = 0;
		reg_count     = 0;
	}
	bool NoteDraw() noexcept {
		if (draws_this >= kDrawCap) {
			++overflow_this;
			++overflow;
			return false;
		}
		++draws_this;
		++draws;
		return true;
	}
	// Register one fully-read source. Returns the capture-
	// local id (>0) and sets dup=true when an identical
	// addr+size+hash source already dumped its hex in this
	// capture; returns 0 when the registry is full (caller
	// still emits hex, trunc bit 32) or size is over cap
	// (caller emits header only, trunc bit 2 -- checked
	// before reading, so this is defense in depth).
	uint32_t RegisterSource(uint64_t addr, uint64_t size,
	                        uint64_t hash, bool& dup) noexcept {
		dup = false;
		if (size > kSourceCap) {
			return 0;
		}
		for (uint32_t i = 0; i < reg_count; i++) {
			if (reg_addr[i] == addr && reg_size[i] == size &&
			    reg_hash[i] == hash) {
				dup = true;
				++dedup_hits;
				return i + 1;
			}
		}
		if (reg_count >= kRegistryCap) {
			++registry_overflow;
			return 0;
		}
		reg_addr[reg_count] = addr;
		reg_size[reg_count] = size;
		reg_hash[reg_count] = hash;
		++reg_count;
		return reg_count;
	}
	void NoteBytes(uint64_t raw, uint64_t read, uint32_t fails,
	               bool trunc) noexcept {
		raw_bytes += raw;
		read_bytes += read;
		read_fail += fails;
		if (trunc) {
			++trunc_draws;
		}
	}
};
inline DeepCapState g_deepcap;

// Reverse T# scan core (#346 outfix348, Claude outcome E
// after #345): #345 proved the guest descriptor table itself
// holds the g173 placeholder for the playing-row logo quad;
// it did not show whether a crest T# exists anywhere else in
// guest memory. This core registers square-BC 64..512 pixel
// binds from non-panel draws (HUD/scene crest candidates),
// then the draw TU scans guest mappings at board-capture end
// for the T# dword pattern of every candidate base plus
// placeholder/atlas controls and one fake base. Pure state,
// fixture-pinned; printing/threads live in renderDraw.cpp.
// Volume (real #345 framecap 9 frames): 346 distinct
// non-panel square-BC 64..512 (151.5 MiB by sz), 99 at
// w<=256 -- a 256-texture registry overflows by construction,
// so the registry cap is 4096 and pixel dumps (one level,
// <=64 KiB each, 32 MiB total) cover w<=256 only; 512s are
// address/format/T#-only (skipped512 counted, never silent).
[[nodiscard]] inline constexpr bool TScanBcFormat(
    uint32_t fmt) noexcept {
	return fmt == 169 || fmt == 170 || fmt == 173 ||
	       fmt == 174 || fmt == 175 || fmt == 177 ||
	       fmt == 181 || fmt == 182;
}
[[nodiscard]] inline constexpr bool TScanCandidate(
    uint32_t fmt, uint32_t w, uint32_t h,
    uint32_t rt_w, uint32_t rt_h) noexcept {
	const bool panel = (rt_w == 1440 && rt_h == 1232) ||
	                   (rt_w == 832 && rt_h == 112);
	return !panel && TScanBcFormat(fmt) && w == h &&
	       w >= 64 && w <= 512;
}
// T# dword pattern (Claude): dw0 = base>>8, dw1 low byte =
// base>>40, dw3 top nibble 9 (image descriptor type).
[[nodiscard]] inline constexpr bool TScanMatch(
    uint64_t base, uint32_t dw0, uint32_t dw1,
    uint32_t dw3) noexcept {
	return dw0 == static_cast<uint32_t>(base >> 8u) &&
	       (dw1 & 0xffu) ==
	           static_cast<uint32_t>(base >> 40u) &&
	       (dw3 >> 28u) == 9u;
}
inline constexpr uint64_t kTScanFakeBase = 0x1dead0000000ull;
struct TScanState {
	// #347 rider fixes (real #346 session: registry 4096
	// full, 1906388 overflow offers each printed a cand
	// line = 401 MB tscan file; hit cap 32/base exhausted,
	// hit_overflow=18206 at capture 1). Registry 16384,
	// cand line only for new candidates (overflow counted,
	// periodic summary in TU), hit logging uncapped (per-
	// base counts in summary), rank fields recorded (bind
	// count, first/last ms, first RT) -- rank, not filter.
	// Pixel cap stays 32 MiB w<=256: session sim (REPORT)
	// shows 1973 distinct 512s, full-mip0 dumps would be
	// ~0.5 GiB raw / 1 GiB hex -- budget NOT proven.
	static constexpr uint32_t kCap        = 16384;
	static constexpr uint64_t kPixelCap   = 32ull << 20;
	static constexpr uint32_t kPixelPer   = 65536;
	static constexpr uint32_t kPlaceholderCap = 256;
	uint64_t addr[kCap] {};
	uint32_t fmt[kCap] {};
	uint32_t extent[kCap] {};
	uint64_t size[kCap] {};
	uint32_t hits[kCap] {};
	uint32_t binds[kCap] {};
	int64_t  first_ms[kCap] {};
	int64_t  last_ms[kCap] {};
	uint32_t first_rt_w[kCap] {};
	uint32_t first_rt_h[kCap] {};
	uint32_t count          = 0;
	uint64_t overflow       = 0;
	uint64_t pixel_bytes    = 0;
	uint64_t pixel_overflow = 0;
	uint64_t skipped512     = 0;
	uint64_t placeholder    = 0;
	// Board placeholder specifically: first 4x4 bind seen
	// in a panel/strip RT (#346 first-seen placeholder
	// 0x11a0301000 != board placeholder 0x11bd57e000).
	uint64_t board_placeholder = 0;
	uint64_t placeholders[kPlaceholderCap] {};
	uint32_t placeholder_hits_each[kPlaceholderCap] {};
	uint32_t placeholder_count    = 0;
	uint64_t placeholder_overflow = 0;
	uint64_t atlas          = 0;
	uint32_t placeholder_hits = 0;
	uint32_t atlas_hits       = 0;
	uint32_t fake_hits        = 0;
	uint64_t hit_overflow     = 0; // #347: stays 0 (uncapped)
	// Record one distinct 4x4 base. board=true when bound
	// in panel/strip RT. 0 dup, 1 new, 2 overflow.
	uint32_t NotePlaceholder(uint64_t base, bool board) noexcept {
		if (base == 0) {
			return 0;
		}
		if (placeholder == 0) {
			placeholder = base;
		}
		if (board && board_placeholder == 0) {
			board_placeholder = base;
		}
		for (uint32_t i = 0; i < placeholder_count; i++) {
			if (placeholders[i] == base) {
				return 0;
			}
		}
		if (placeholder_count >= kPlaceholderCap) {
			++placeholder_overflow;
			return 2;
		}
		placeholders[placeholder_count] = base;
		placeholder_hits_each[placeholder_count] = 0;
		++placeholder_count;
		return 1;
	}
	// 0 dup, 1 new, 2 new pixel budget spent, 3 overflow.
	uint32_t Offer(uint64_t a, uint32_t f, uint32_t w,
	               uint64_t sz, int64_t now_ms = 0,
	               uint32_t rt_w = 0, uint32_t rt_h = 0) noexcept {
		for (uint32_t i = 0; i < count; i++) {
			if (addr[i] == a && fmt[i] == f &&
			    extent[i] == w) {
				++binds[i];
				last_ms[i] = now_ms;
				return 0;
			}
		}
		if (count >= kCap) {
			++overflow;
			return 3;
		}
		addr[count]       = a;
		fmt[count]        = f;
		extent[count]     = w;
		size[count]       = sz;
		hits[count]       = 0;
		binds[count]      = 1;
		first_ms[count]   = now_ms;
		last_ms[count]    = now_ms;
		first_rt_w[count] = rt_w;
		first_rt_h[count] = rt_h;
		++count;
		if (w > 256) {
			++skipped512;
			return 1;
		}
		const uint64_t want =
		    sz < kPixelPer ? sz : kPixelPer;
		if (pixel_bytes + want > kPixelCap) {
			++pixel_overflow;
			return 2;
		}
		pixel_bytes += want;
		return 1;
	}
	// #347: uncapped hit logging; per-base count exact.
	bool NoteHit(uint32_t idx) noexcept {
		if (idx >= count) {
			return false;
		}
		++hits[idx];
		return true;
	}
};
// KernelRead/Pread census ring (#346 rider): every read from
// boot (time, interned path, offset, size, result), cap
// 200k records + 2048 paths; past cap suppressed counted.
// Sequential KernelRead offset unknown at wrapper (-1).
struct IoReadRing {
	static constexpr uint32_t kCap     = 200000;
	static constexpr uint32_t kPathCap = 2048;
	static constexpr uint32_t kPathLen = 128;
	struct Rec {
		int64_t  t_ms;
		int64_t  offset;
		uint64_t size;
		int64_t  result;
		uint32_t path_id;
		uint32_t kind;
	};
	Rec      recs[kCap] {};
	char     paths[kPathCap][kPathLen] {};
	uint32_t path_count = 0;
	uint32_t count      = 0;
	uint64_t total      = 0;
	uint64_t suppressed = 0;
	uint64_t path_overflow = 0;
	uint32_t Intern(const char* path) noexcept {
		if (path == nullptr) {
			path = "<null>";
		}
		for (uint32_t i = 0; i < path_count; i++) {
			if (IoCensusState::PathEq(paths[i], path)) {
				return i;
			}
		}
		if (path_count >= kPathCap) {
			++path_overflow;
			return 0xffffffffu;
		}
		IoCensusState::PathCopy(paths[path_count], path);
		return path_count++;
	}
	void Note(int64_t t_ms, const char* path, int64_t offset,
	          uint64_t size, int64_t result,
	          uint32_t kind) noexcept {
		++total;
		if (count >= kCap) {
			++suppressed;
			return;
		}
		recs[count] = {t_ms, offset, size, result,
		               Intern(path), kind};
		++count;
	}
};
// Unresolved-stub census (#346 rider): per-name count +
// first/last; runtimeLinker prints first 1024 calls only.
struct StubCensus {
	static constexpr uint32_t kCap     = 512;
	static constexpr uint32_t kNameLen = 128;
	char     names[kCap][kNameLen] {};
	uint64_t counts[kCap] {};
	int64_t  first_ms[kCap] {};
	int64_t  last_ms[kCap] {};
	uint32_t count    = 0;
	uint64_t total    = 0;
	uint64_t overflow = 0;
	void Note(const char* name, int64_t t_ms) noexcept {
		++total;
		if (name == nullptr) {
			name = "<null>";
		}
		for (uint32_t i = 0; i < count; i++) {
			if (IoCensusState::PathEq(names[i], name)) {
				++counts[i];
				last_ms[i] = t_ms;
				return;
			}
		}
		if (count >= kCap) {
			++overflow;
			return;
		}
		IoCensusState::PathCopy(names[count], name);
		counts[count]   = 1;
		first_ms[count] = t_ms;
		last_ms[count]  = t_ms;
		++count;
	}
};
inline IoReadRing  g_io_read_ring;
inline StubCensus  g_stub_census;
inline uint64_t IoReadRingTotal() noexcept {
	return g_io_read_ring.total;
}
inline uint32_t IoReadRingKept() noexcept {
	return g_io_read_ring.count;
}
inline uint64_t IoReadRingSuppressed() noexcept {
	return g_io_read_ring.suppressed;
}
inline uint64_t StubCensusTotal() noexcept {
	return g_stub_census.total;
}
inline uint32_t StubCensusNames() noexcept {
	return g_stub_census.count;
}
inline uint64_t StubCensusOverflow() noexcept {
	return g_stub_census.overflow;
}
inline TScanState  g_tscan;
inline std::mutex  g_tscan_mutex;
[[nodiscard]] inline bool TScanOn() noexcept {
	static const bool on =
	    IoCensusEnvOn(std::getenv("KYTY_MAGENTA_TSCAN"));
	return on;
}
inline void IoCensusKernelRead(const char* path,
                               int64_t offset, uint64_t size,
                               int64_t result, uint32_t kind) {
	if (!TScanOn()) {
		return;
	}
	std::lock_guard lock {g_io_census_mutex};
	g_io_read_ring.Note(IoCensusNowMs(), path, offset, size,
	                    result, kind);
}
inline void StubCensusNote(const char* name) {
	if (!TScanOn()) {
		return;
	}
	std::lock_guard lock {g_io_census_mutex};
	g_stub_census.Note(name, IoCensusNowMs());
}

// Writer-watch core (#347 outfix348, Claude chat 7b017153):
// #346 reverse scan VOID (registry/pixel/hit caps, session
// churn 8.5x the 9-frame sim); raising caps is not the
// discriminator. Primary: catch who WRITES the placeholder
// T# into the playing-row descriptor slot, compared with
// who writes the atlas T# into a non-playing-row slot.
// Descriptor tables stride 0x170 descending (#346 deepcap:
// 137 tables in 3 frames, clusters span 0x7000-0xfd40, no
// address repeats in a capture, multiple clusters over a
// session). Guest VA is identity-mapped to host VA
// (memoryAddressSpace MapView at vaddr), so VirtualProtect
// on the ring pages faults the guest/host writer thread.
// Pure state + decisions here (fixture-pinned); VEH /
// VirtualProtect / printing live in renderDraw.cpp.
//
// Arm discipline (fps/nav risk bounded): arm only on a
// UI-ps panel/strip draw whose PS user_data descriptor
// table address is learned (ring learned / panel composite
// seen), at most kPageCap=32 pages around the recent
// cluster minimum (descending allocator: future tables go
// below the minimum; margin 0x8000 below + 0x10000 above),
// window kWindowMs=90 s, at most kEpisodeCap=6 episodes,
// >=5 s between episodes, re-arm on new cluster or when
// the learned table leaves the armed range (<=64 re-arms
// per episode). Fault caps: kFaultCap=8192 logged faults
// per session, kPageFaultCap=128 per page then that page
// is left RW (saturated, counted). Overflow/saturation is
// counted and voids the WWATCH gate, never silent; a
// positive writer ID caught before overflow is still
// readable evidence (decoder prints both). No write seen
// or control fail = VOID, not evidence.
//
// Tracker collision: the GPU memory tracker also protects
// pages PAGE_READONLY and its fault handler marks CPU-
// dirty (PageManager is private to RenderContext, not
// reachable from renderDraw; original protection is read
// with VirtualQuery at arm time instead). Only pages that
// are MEM_COMMIT + PAGE_READWRITE at arm are owned. A
// fault on a page we do not own, or whose current
// protection is not the RO we set, is logged + counted
// tracker_collision and returned CONTINUE_SEARCH so the
// existing handler resolves it -- never restore RW over a
// tracker watch. For owned pages, after the single-step
// snapshot the TU calls LibKernel::Memory::HandleGpuFault
// (the same entry the existing VEH uses) so CPU-dirty
// marking is preserved, then re-protects RO only if the
// page is writable again; if it stays RO the tracker owns
// it now and we stop owning it.
[[nodiscard]] inline constexpr uint64_t WWatchAlignDown(
    uint64_t addr, uint64_t align) noexcept {
	return addr & ~(align - 1);
}
// Arm range around the cluster minimum: 32 pages total,
// 0x8000 below the minimum (descending tables), rest above.
inline constexpr uint32_t kWWatchPageCap   = 32;
inline constexpr uint64_t kWWatchPageBytes = 4096;
[[nodiscard]] inline constexpr uint64_t WWatchArmStart(
    uint64_t cluster_min) noexcept {
	const uint64_t below =
	    cluster_min > 0x8000 ? cluster_min - 0x8000 : 0;
	return WWatchAlignDown(below, kWWatchPageBytes);
}
[[nodiscard]] inline constexpr uint64_t WWatchArmEnd(
    uint64_t cluster_min) noexcept {
	return WWatchArmStart(cluster_min) +
	       kWWatchPageCap * kWWatchPageBytes;
}
// Page ownership states.
inline constexpr uint32_t kWWatchPageUnowned   = 0;
inline constexpr uint32_t kWWatchPageOwnedRo   = 1;
inline constexpr uint32_t kWWatchPageTracker   = 2;
inline constexpr uint32_t kWWatchPageSaturated = 3;
inline constexpr uint32_t kWWatchPageSkipProt  = 4;
// Current-protection classes (TU maps VirtualQuery Protect
// + State onto these; fixture-pinned decision below).
inline constexpr uint32_t kWWatchProtUnknown  = 0;
inline constexpr uint32_t kWWatchProtRw       = 1;
inline constexpr uint32_t kWWatchProtRo       = 2;
inline constexpr uint32_t kWWatchProtNoAccess = 3;
// Fault action: 0 continue-search (not ours / tracker),
// 1 own it: restore RW + TF single-step + snapshot.
[[nodiscard]] inline constexpr uint32_t WWatchFaultAction(
    uint32_t page_state, uint32_t cur_prot) noexcept {
	if (page_state != kWWatchPageOwnedRo) {
		return 0;
	}
	// We set RO; anything else means someone else (tracker
	// release / remap) changed it -- do not touch.
	return cur_prot == kWWatchProtRo ? 1u : 0u;
}
// After single-step + HandleGpuFault: 1 re-protect RO (still
// ours), 0 stop owning (tracker kept it RO / remapped).
[[nodiscard]] inline constexpr uint32_t WWatchAfterStepAction(
    uint32_t cur_prot) noexcept {
	return cur_prot == kWWatchProtRw ? 1u : 0u;
}
// Arm-time ownership: only committed RW pages are owned;
// RO/noaccess/other is tracker/guest protection, skipped.
[[nodiscard]] inline constexpr uint32_t WWatchArmPageState(
    bool committed, uint32_t cur_prot) noexcept {
	if (!committed) {
		return kWWatchPageSkipProt;
	}
	return cur_prot == kWWatchProtRw ? kWWatchPageOwnedRo
	                                 : kWWatchPageTracker;
}
// Classify a 32 B after-step snapshot for a T# at any dword
// offset: 0 none, 1 atlas, 2 board placeholder, 3 other
// placeholder (any distinct 4x4 base), 4 other T# (type
// nibble 9, unknown base). offset_out = dword offset of
// the match, base_out = matched base.
[[nodiscard]] inline constexpr uint32_t WWatchClassify(
    const uint32_t* dw, uint64_t atlas,
    uint64_t board_placeholder, const uint64_t* placeholders,
    uint32_t placeholder_count, uint32_t& offset_out,
    uint64_t& base_out) noexcept {
	offset_out = 0;
	base_out   = 0;
	uint32_t best      = 0;
	uint32_t best_off  = 0;
	uint64_t best_base = 0;
	for (uint32_t i = 0; i + 3 < 8; i++) {
		if ((dw[i + 3] >> 28u) != 9u) {
			continue;
		}
		const uint64_t base =
		    (static_cast<uint64_t>(dw[i]) << 8u) |
		    (static_cast<uint64_t>(dw[i + 1] & 0xffu) << 40u);
		uint32_t kind = 4;
		if (atlas != 0 && base == atlas) {
			kind = 1;
		} else if (board_placeholder != 0 &&
		           base == board_placeholder) {
			kind = 2;
		} else {
			for (uint32_t j = 0; j < placeholder_count; j++) {
				if (placeholders != nullptr &&
				    placeholders[j] == base) {
					kind = 3;
					break;
				}
			}
		}
		// Prefer a named kind over other-T#; earliest wins
		// within the same preference.
		if (best == 0 || (best == 4 && kind != 4)) {
			best      = kind;
			best_off  = i;
			best_base = base;
			if (kind != 4) {
				break;
			}
		}
	}
	offset_out = best_off;
	base_out   = best_base;
	return best;
}
struct WWatchState {
	static constexpr uint32_t kEpisodeCap    = 6;
	static constexpr int64_t  kWindowMs      = 90000;
	static constexpr int64_t  kEpisodeGapMs  = 5000;
	static constexpr uint32_t kRearmCap      = 64;
	static constexpr uint64_t kFaultCap      = 8192;
	static constexpr uint32_t kPageFaultCap  = 128;
	static constexpr uint32_t kKnownCap      = 512;
	// Cluster learning.
	uint64_t cluster_min = 0;
	uint64_t cluster_max = 0;
	uint64_t clusters    = 0;
	uint64_t desc_seen   = 0;
	uint64_t last_desc   = 0;
	// Known descriptor tables (ring) for known-slot checks
	// in the scan rider + score cross-check.
	uint64_t known[kKnownCap] {};
	uint32_t known_count = 0;
	uint32_t known_head  = 0;
	// Armed window.
	bool     armed         = false;
	uint64_t arm_start     = 0;
	uint64_t arm_end       = 0;
	uint64_t want_start    = 0;
	uint64_t want_end      = 0;
	int64_t  arm_start_ms  = 0;
	int64_t  last_disarm_ms = -1000000;
	uint32_t episodes      = 0;
	uint32_t rearms        = 0;
	uint32_t rearms_episode = 0;
	uint64_t page_addr[kWWatchPageCap] {};
	uint32_t page_state[kWWatchPageCap] {};
	uint32_t page_faults[kWWatchPageCap] {};
	uint32_t pages_owned   = 0;
	uint32_t pages_tracker = 0;
	uint32_t pages_skip    = 0;
	// Counters (all exact, overflow never silent).
	uint64_t faults            = 0;
	uint64_t logged            = 0;
	uint64_t overflow          = 0;
	uint64_t tracker_collision = 0;
	uint64_t saturated_pages   = 0;
	uint64_t arm_fail          = 0;
	uint64_t rate_abort        = 0;
	uint64_t expand_overflow   = 0;
	uint32_t control_selftest  = 0;
	uint32_t control_atlas     = 0;
	uint32_t placeholder_writer = 0;
	uint32_t other_writer      = 0;
	void NoteKnown(uint64_t desc) noexcept {
		known[known_head] = desc;
		known_head = (known_head + 1) % kKnownCap;
		if (known_count < kKnownCap) {
			++known_count;
		}
	}
	[[nodiscard]] bool IsKnownSlot(uint64_t addr) const noexcept {
		for (uint32_t i = 0; i < known_count; i++) {
			if (addr >= known[i] && addr - known[i] < 512) {
				return true;
			}
		}
		return false;
	}
	// Learn one descriptor table address. Returns:
	// 0 no arm action, 1 arm new episode (want_* set),
	// 2 re-arm same episode on new cluster / range escape
	// (want_* set). TU protects want_* then ConfirmArm.
	uint32_t NoteDesc(uint64_t desc, int64_t now_ms) noexcept {
		if (desc == 0) {
			return 0;
		}
		++desc_seen;
		last_desc = desc;
		NoteKnown(desc);
		bool new_cluster = false;
		if (clusters == 0) {
			cluster_min = cluster_max = desc;
			clusters = 1;
		} else if (desc + 0x20000 >= cluster_min &&
		           desc <= cluster_max + 0x20000) {
			if (desc < cluster_min) {
				cluster_min = desc;
			}
			if (desc > cluster_max) {
				cluster_max = desc;
			}
		} else {
			cluster_min = cluster_max = desc;
			++clusters;
			new_cluster = true;
		}
		if (!armed) {
			if (episodes >= kEpisodeCap ||
			    now_ms - last_disarm_ms < kEpisodeGapMs) {
				return 0;
			}
			want_start = WWatchArmStart(cluster_min);
			want_end   = WWatchArmEnd(cluster_min);
			return 1;
		}
		const bool escape =
		    desc < arm_start || desc >= arm_end;
		if ((new_cluster || escape) &&
		    now_ms - arm_start_ms >= 2000) {
			if (rearms_episode >= kRearmCap) {
				++expand_overflow;
				return 0;
			}
			want_start = WWatchArmStart(cluster_min);
			want_end   = WWatchArmEnd(cluster_min);
			if (want_start == arm_start &&
			    want_end == arm_end) {
				return 0;
			}
			return 2;
		}
		return 0;
	}
	void ConfirmArm(bool ok, int64_t now_ms, bool new_episode) noexcept {
		if (!ok) {
			++arm_fail;
			armed = false;
			last_disarm_ms = now_ms;
			return;
		}
		armed        = true;
		arm_start    = want_start;
		arm_end      = want_end;
		arm_start_ms = now_ms;
		if (new_episode) {
			++episodes;
			rearms_episode = 0;
		} else {
			++rearms;
			++rearms_episode;
		}
	}
	void NoteDisarm(int64_t now_ms) noexcept {
		armed          = false;
		last_disarm_ms = now_ms;
	}
	[[nodiscard]] bool Expired(int64_t now_ms) const noexcept {
		return armed && now_ms - arm_start_ms >= kWindowMs;
	}
	// Fault accounting. Returns 0 log+re-protect, 1 log+
	// leave RW (page saturated), 2 overflow (disarm).
	uint32_t NoteFault(uint32_t page_idx) noexcept {
		++faults;
		++logged;
		if (faults > kFaultCap) {
			++overflow;
			return 2;
		}
		if (page_idx < kWWatchPageCap &&
		    ++page_faults[page_idx] >= kPageFaultCap &&
		    page_state[page_idx] == kWWatchPageOwnedRo) {
			page_state[page_idx] = kWWatchPageSaturated;
			++saturated_pages;
			++overflow;
			return 1;
		}
		return 0;
	}
	void NoteClassify(uint32_t kind) noexcept {
		if (kind == 1) {
			control_atlas = 1;
		} else if (kind == 2 || kind == 3) {
			placeholder_writer = 1;
		} else if (kind == 4) {
			other_writer = 1;
		}
	}
	[[nodiscard]] bool GateMet() const noexcept {
		return control_selftest != 0 && control_atlas != 0 &&
		       placeholder_writer != 0 && overflow == 0;
	}
};
inline WWatchState g_wwatch;
inline std::mutex  g_wwatch_mutex;
[[nodiscard]] inline bool WWatchOn() noexcept {
	static const bool on =
	    IoCensusEnvOn(std::getenv("KYTY_MAGENTA_WWATCH"));
	return on;
}

// Builder-source capture core (#348 outfix348, Claude chat
// 392d04e2): #347 writer-watch VOID -- page-protect failed
// (control_atlas=0 placeholder_writer=0 overflow=47
// tracker_collision=5994, arms owned mostly 4-8/32 vs
// tracker 24-28/32, all 20 known_slot writes tracker=1
// snap_ok=0; classifier addresses were correct). No page
// protection this time: DR0-DR3 execute breakpoints on the
// 4 confirmed guest STORE RIPs from the 20 known_slot
// records, every process thread, no code patch, resume
// with EFLAGS.RF; TF single-step snapshots the written
// bytes. Store RIPs, not caller return addresses: at a
// caller return the destination is inference only (r13 is
// callee-saved and restored by the builder, rax-as-dest is
// unproven for the vmovdqu/zmm callers), while at the
// store RIP dest/source regs are exact (memcpy tail
// [rdi]=[rsi], vmovdqu [rdi]=ymm0, vmovups [r13]=zmm0).
// The generic-memcpy rate risk is bounded by a 5 s
// count-only pass first (VEH increments counters only,
// no TF, no record) plus a hard rate cap: count-only
// total > kCountCap in 5 s, or capture hits > kRateCap
// in any 1 s window, trips rate_cap, disarms every
// thread and voids the gate -- counted, never silent.
// Records: bounded last-write-per-destination hash table
// (kBuckets buckets, eviction of a different destination
// counted); each record keeps dest/len, 64 B post-store
// snapshot, 32 B source value + source address (memory
// source read pre-store; register source = post-store
// bytes, src_kind says which), regs, stack words, tid.
// At a deepcap logo draw the TU looks up the exact slot
// addresses (dc_desc_p_addr + sel*32, sel 0/1/2) for the
// latest record whose [dest, dest+len) fully covers the
// 32 B slot and prints joined records only. Control pair
// same draw: playing-row (placeholder) slot joined +
// atlas slot joined with the atlas T# value. Outcomes:
// joined value already placeholder = source upstream;
// joined value atlas but deepcap slot placeholder =
// changed after build (by a non-breakpointed path);
// atlas control joins but playing slot has no covering
// record = different path. VOID: breakpoint selftest
// fail, any thread persistently unarmed, target bytes
// mismatch, atlas control does not join or its joined
// value disagrees with the slot, ring eviction loses a
// slot, rate cap trips. Pure state + decisions here
// (fixture-pinned); VEH / thread enumeration / DR arming
// / printing live in renderDraw.cpp. Windows only;
// non-Windows prints unsupported and the gate cannot met.
// BCAP and WWATCH are mutually exclusive (both own
// EXCEPTION_SINGLE_STEP): parse fails safe if both set.
inline constexpr uint32_t kBcapTargetCount = 4;
// Guest store RIPs (#347 known_slot, host RIPs excluded)
// + store width + expected leading bytes (verified live
// at arm; mismatch = target_invalid, gate VOID).
inline constexpr uint64_t kBcapTargetRip[kBcapTargetCount] = {
    0x930103842ull, // vmovups [r13],zmm0 (6 hits)
    0x9200044b6ull, // mov [rdi],rdx memcpy tail (5)
    0x920004529ull, // vmovdqu [rdi],ymm0 (3)
    0x920003d12ull, // vmovdqu [rdi],ymm0 (1)
};
inline constexpr uint32_t kBcapTargetLen[kBcapTargetCount] = {
    64, 8, 32, 32};
inline constexpr uint8_t kBcapTargetBytes[kBcapTargetCount][5] = {
    {0xc4, 0xc1, 0x78, 0x11, 0x07},
    {0x48, 0x89, 0x17, 0x5d, 0xc3},
    {0xc5, 0xfa, 0x7f, 0x07, 0x5d},
    {0xc5, 0xfe, 0x7f, 0x07, 0xc5},
};
// Caller return addresses seen in #347 stacks, recorded
// for score comparison only (not DR targets, see above).
inline constexpr uint64_t kBcapCallerRip[5] = {
    0x93010ee69ull, 0x93018b793ull, 0x93018a105ull,
    0x93018b730ull, 0x9300841f4ull};
// DR7 for execute breakpoints on DR0..DR3: local enable
// L0-L3 (bits 0,2,4,6), RWn=00 (execute), LENn=00.
[[nodiscard]] inline constexpr uint64_t BcapDr7(
    uint32_t mask) noexcept {
	uint64_t dr7 = 0;
	for (uint32_t i = 0; i < kBcapTargetCount; i++) {
		if ((mask & (1u << i)) != 0) {
			dr7 |= 1ull << (2u * i);
		}
	}
	return dr7;
}
// Target index from EXCEPTION_SINGLE_STEP Dr6 B0-B3 +
// Rip, or -1 when the trap is not one of ours (TF step
// has BS bit 14 and no Bn; foreign DR traps pass through).
[[nodiscard]] inline constexpr int32_t BcapTargetIndex(
    uint64_t dr6, uint64_t rip) noexcept {
	for (uint32_t i = 0; i < kBcapTargetCount; i++) {
		if ((dr6 & (1ull << i)) != 0 &&
		    rip == kBcapTargetRip[i]) {
			return static_cast<int32_t>(i);
		}
	}
	return -1;
}
[[nodiscard]] inline constexpr bool BcapBytesMatch(
    uint32_t target, const uint8_t* bytes) noexcept {
	if (target >= kBcapTargetCount || bytes == nullptr) {
		return false;
	}
	for (uint32_t i = 0; i < 5; i++) {
		if (bytes[i] != kBcapTargetBytes[target][i]) {
			return false;
		}
	}
	return true;
}
struct BcapRecord {
	uint64_t seq       = 0;
	int64_t  t_ms      = 0;
	uint32_t tid       = 0;
	uint32_t target    = 0;
	uint64_t rip       = 0;
	uint64_t dest      = 0;
	uint32_t len       = 0; // store width bytes
	uint64_t src_addr  = 0; // memory source, 0 = register
	uint32_t src_kind  = 0; // 0 register/post, 1 memory/pre
	uint32_t src_ok    = 0;
	uint8_t  src32[32] = {};
	uint8_t  snap[64]  = {}; // post-store dest bytes
	uint32_t snap_ok   = 0;
	uint64_t regs[16]  = {};
	uint64_t stack[8]  = {};
	bool     used      = false;
};
struct BcapState {
	static constexpr uint32_t kBuckets   = 32768;
	static constexpr int64_t  kCountMs   = 5000;
	static constexpr uint64_t kCountCap  = 250000;
	static constexpr uint64_t kRateCap   = 100000; // /1 s
	static constexpr uint64_t kHitCap    = 2000000;
	// Phases: 0 idle, 1 selftest, 2 count-only,
	// 3 capture, 4 aborted (rate cap / disarmed).
	uint32_t phase          = 0;
	uint32_t selftest       = 0;
	uint32_t target_invalid = 0;
	uint32_t rate_cap       = 0;
	uint64_t hits[kBcapTargetCount] = {};
	uint64_t count_hits     = 0;
	uint64_t capture_hits   = 0;
	uint64_t records        = 0;
	uint64_t evictions      = 0;
	uint64_t joins          = 0;
	uint64_t join_miss      = 0;
	uint64_t join_partial   = 0;
	uint32_t control_atlas  = 0;
	uint32_t playing_joined = 0;
	uint64_t threads_armed  = 0;
	uint64_t threads_unarmed = 0; // persistent failures
	int64_t  arm_ms         = 0;
	int64_t  phase_ms       = 0;
	uint64_t rate_window_hits = 0;
	int64_t  rate_window_ms   = 0;
	BcapRecord table[kBuckets];
	[[nodiscard]] static constexpr uint32_t Bucket(
	    uint64_t dest) noexcept {
		uint64_t h = dest >> 3u;
		h ^= h >> 16u;
		h *= 0x9e3779b97f4a7c15ull;
		h ^= h >> 29u;
		return static_cast<uint32_t>(h & (kBuckets - 1));
	}
	// Insert last-write-per-destination. Eviction of a
	// different destination is counted (gate input).
	void Insert(const BcapRecord& rec) noexcept {
		BcapRecord& slot = table[Bucket(rec.dest)];
		if (slot.used && slot.dest != rec.dest) {
			++evictions;
		}
		slot      = rec;
		slot.used = true;
		++records;
	}
	// Latest record fully covering [addr, addr+32).
	// Probed lookup (no 32768-bucket scan in the draw
	// hook): covering destinations are probed at 4 B
	// steps in [addr-60, addr] (store widths 8/32/64,
	// slot 32-aligned; #347 target dests were 8-aligned
	// in 3535/3539 fault samples, 4-aligned in 4),
	// partial overlaps at [addr+4, addr+28]. A covering
	// record whose dest is not 4-aligned relative to
	// the slot is missed and counted as join_miss by
	// the caller -- VOID-side, never a false join.
	// Returns bucket index or -1.
	[[nodiscard]] int32_t Lookup(uint64_t addr,
	                             bool& partial_out) const noexcept {
		partial_out  = false;
		int32_t best = -1;
		uint64_t best_seq = 0;
		uint64_t partial_seq = 0;
		for (int64_t off = -60; off <= 28; off += 4) {
			const uint64_t dest =
			    static_cast<uint64_t>(
			        static_cast<int64_t>(addr) + off);
			const BcapRecord& r = table[Bucket(dest)];
			if (!r.used || r.dest != dest) {
				continue;
			}
			if (r.dest <= addr &&
			    addr + 32 <= r.dest + r.len) {
				if (best < 0 || r.seq > best_seq) {
					best = static_cast<int32_t>(
					    Bucket(dest));
					best_seq = r.seq;
				}
			} else if (r.dest < addr + 32 &&
			           addr < r.dest + r.len &&
			           r.seq > partial_seq) {
				partial_seq = r.seq;
			}
		}
		partial_out = partial_seq > best_seq;
		return best;
	}
	// Count-only verdict at/after kCountMs: 0 keep
	// counting, 1 enter capture, 2 rate cap (abort).
	[[nodiscard]] uint32_t CountVerdict(
	    int64_t now_ms) const noexcept {
		if (count_hits > kCountCap) {
			return 2;
		}
		return now_ms - phase_ms >= kCountMs ? 1u : 0u;
	}
	// Capture-phase rate accounting per hit batch.
	// Returns true when the rate cap trips (abort).
	bool NoteCaptureHits(uint64_t n, int64_t now_ms) noexcept {
		capture_hits += n;
		if (now_ms - rate_window_ms >= 1000) {
			rate_window_ms   = now_ms;
			rate_window_hits = 0;
		}
		rate_window_hits += n;
		if (rate_window_hits > kRateCap ||
		    capture_hits > kHitCap) {
			rate_cap = 1;
			return true;
		}
		return false;
	}
	[[nodiscard]] bool GateMet() const noexcept {
		// Evictions alone do not void: with thousands
		// of destinations in 32768 buckets collisions
		// are expected (#347 sim: 7 evictions / 474
		// dests). VOID is eviction LOSING a slot --
		// i.e. a named slot join_miss with evictions>0
		// (decoder reading), not the counter itself.
		return selftest != 0 && target_invalid == 0 &&
		       rate_cap == 0 && threads_unarmed == 0 &&
		       control_atlas != 0 && playing_joined != 0;
	}
};
inline BcapState g_bcap;
inline std::mutex g_bcap_mutex;
[[nodiscard]] inline bool BcapOn() noexcept {
	static const bool on =
	    IoCensusEnvOn(std::getenv("KYTY_MAGENTA_BCAP"));
	return on;
}

// Board-episode-forced g62 bind_draw witness (#315 outfix348):
// #314 fmtcode 9 worked (drawpoll found=1 found_via=id
// id_fmtcode=9, enqueue bind_draw size=2048 fmtcode=9
// idmatch=1 forced=1) but only 5 g62 enqueues landed all
// session (occ 1,4,8,16,64), 1 pool=first dump of a static
// index table, and ZERO board-window-tied g62 dumps across
// episodes 1-4 (g71 burst dumps landed): the draw request
// above is milestone-gated and the cache throttle is
// milestone/wall-gated, and no milestone fell in an episode
// window, so the existing g62 episode burst never fired.
// A blank/index dump without a board-window tie is not
// acquittal. The draw TU therefore offers every
// board_composite draw carrying a g62 entry to this pure
// state while a published episode is unsettled: forced
// requests at burst offsets 0/600/1800 ms inside the 10 s
// episode window, cap 3/episode, 24/session (cache episode
// cap 8), bypassing the request milestone. The cache TU
// serves each request at the next FindTexture entry and,
// for g62 bind_draw with a burst pending, consumes the
// burst immediately (offsets ignored), bypassing throttle
// milestone/wall and hash-dedup suppression (pool=burst).
// SettledFor lets the draw TU skip the clock and entry scan
// once an episode is spent or expired; an expired offer
// settles its episode so resumed board draws never re-clock.
inline constexpr uint64_t kPanelG62EpisodeForceCap        = 3;
inline constexpr uint64_t kPanelG62EpisodeForceSessionCap = 24;
inline constexpr int64_t  kPanelG62EpisodeForceWindowMs   = 10000;
inline constexpr int64_t  kPanelG62EpisodeForceOffsetMs[kPanelG62EpisodeForceCap] = {
    0, 600, 1800};
struct PanelTraceG62EpisodeForceState {
	uint64_t episode = 0; // episode being forced (0 = none yet)
	uint64_t forced  = 0; // forced requests issued for episode
	uint64_t total   = 0; // forced requests issued this session

	// True when no offer for this published episode can fire:
	// none published, or this episode already spent/expired.
	[[nodiscard]] bool SettledFor(uint64_t published_episode) const noexcept {
		return published_episode == 0 ||
		       (published_episode == episode &&
		        forced >= kPanelG62EpisodeForceCap) ||
		       total >= kPanelG62EpisodeForceSessionCap;
	}
	// One board_composite draw carrying a g62 entry, ms since
	// the episode was accepted. True = issue a forced request
	// now. A too-early offer (< next burst offset) consumes
	// nothing; an expired offer settles the episode.
	bool Offer(uint64_t published_episode, int64_t ms_since_accept) noexcept {
		if (published_episode == 0 || ms_since_accept < 0 ||
		    total >= kPanelG62EpisodeForceSessionCap) {
			return false;
		}
		if (published_episode != episode) {
			episode = published_episode;
			forced  = 0;
		}
		if (ms_since_accept > kPanelG62EpisodeForceWindowMs) {
			forced = kPanelG62EpisodeForceCap; // expired: settle
			return false;
		}
		if (forced >= kPanelG62EpisodeForceCap ||
		    ms_since_accept < kPanelG62EpisodeForceOffsetMs[forced]) {
			return false;
		}
		++forced;
		++total;
		return true;
	}
};


// Atlas/board-tex content witness (#319 outfix348): #318 branch 2
// -- PS descriptor state acquitted (tex/desc/sampler hashes identical
// eps1-3, variants 12/120/192); the only unacquitted content surfaces
// sampled by board_composite are s5 1024x1024 guest fmt 174 (kBc3Srgb,
// the companion atlas) and s6 1024x512 guest fmt 56 (k8_8_8_8UNorm,
// board_tex). Companion (#306 halftone) and panel (#304 splash) dumps
// were bind_tex cadence dumps, never guaranteed inside a board
// episode (#318: companion episode dumps = 1 in 4 episodes, board
// panel episode dumps = 0 by construction). #319 therefore reuses
// the proven #315 episode-force mechanism for both surfaces: the
// draw TU offers matching board_composite draws carrying the s5/s6
// entries to PanelTraceG62EpisodeForceState instances (offsets
// 0/600/1800 ms, cap 3/episode, 24/session, plus the #312 milestone
// cadence for out-of-episode baseline specimens), publishes the
// entry image_id (release) and bumps the request counter (acq_rel);
// the cache TU serves at FindTexture entry, scans slot images by
// exact image_id, and dumps through the companion lane (s5, shared
// episode burst) / a new boardtex lane (s6, own episode/throttle/
// hash state, first_cap=16) at bind_draw, consuming the pending
// burst immediately like g62. Hash-first: burst dumps NoteSeen,
// non-burst specimens go through HashDumpState (first/stride/
// episode pools); every dump logs content_hash. Decode: logo pixels
// present in atlas/board_tex during episode = shader execution
// fault; absent = upstream compose. Registration/candidate identity
// is extent + guest fmt + slot on the census pshash triple -- never
// address or shape alone. Inline atomics, no experiments.cpp
// change, push stays 3 files. Log-only; KYTY_PANELTRACE=0 kills it.
[[nodiscard]] constexpr bool PanelTraceAtlasCandidate(uint32_t guest_fmt,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      int64_t  slot) noexcept {
	return guest_fmt == 174u && width == 1024u && height == 1024u && slot == 5;
}
[[nodiscard]] constexpr bool PanelTraceBoardTexCandidate(uint32_t guest_fmt,
                                                         uint32_t width,
                                                         uint32_t height,
                                                         int64_t  slot) noexcept {
	return guest_fmt == 56u && width == 1024u && height == 512u && slot == 6;
}
[[nodiscard]] constexpr bool PanelTraceOutFix332RegisterWanted(
    bool board_tex, bool has_nonpanel_rt, uint64_t ps_hash) noexcept {
	return board_tex && has_nonpanel_rt && ps_hash == kPanelG71G62BoardPshash;
}
inline constexpr uint64_t kPanelOutFix332DrawServeCap = 2048;
inline std::atomic<uint64_t> g_panel_atlas_draw_requests {0};
inline std::atomic<uint64_t> g_panel_atlas_draw_image_id {0};
inline std::atomic<uint64_t> g_panel_boardtex_draw_requests {0};
inline std::atomic<uint64_t> g_panel_boardtex_draw_image_id {0};
inline void PanelTracePublishAtlasDrawImageId(uint32_t index,
                                              uint32_t generation) noexcept {
	g_panel_atlas_draw_image_id.store(
	    PanelTracePackG62DrawImageId(index, generation),
	    std::memory_order_release);
}
[[nodiscard]] inline uint64_t PanelTraceAtlasDrawImageId() noexcept {
	return g_panel_atlas_draw_image_id.load(std::memory_order_acquire);
}
inline uint64_t PanelTraceRequestAtlasDraw() noexcept {
	return g_panel_atlas_draw_requests.fetch_add(1, std::memory_order_acq_rel) + 1;
}
[[nodiscard]] inline uint64_t PanelTraceAtlasDrawRequests() noexcept {
	return g_panel_atlas_draw_requests.load(std::memory_order_acquire);
}
inline void PanelTracePublishBoardTexDrawImageId(uint32_t index,
                                                 uint32_t generation) noexcept {
	g_panel_boardtex_draw_image_id.store(
	    PanelTracePackG62DrawImageId(index, generation),
	    std::memory_order_release);
}
[[nodiscard]] inline uint64_t PanelTraceBoardTexDrawImageId() noexcept {
	return g_panel_boardtex_draw_image_id.load(std::memory_order_acquire);
}
inline uint64_t PanelTraceRequestBoardTexDraw() noexcept {
	return g_panel_boardtex_draw_requests.fetch_add(1, std::memory_order_acq_rel) + 1;
}
[[nodiscard]] inline uint64_t PanelTraceBoardTexDrawRequests() noexcept {
	return g_panel_boardtex_draw_requests.load(std::memory_order_acquire);
}


// Buffer census lane (#316, kept as control in #317
// outfix348; content witness core below the census):
// #315 branch 2 -- episode-tied g62 burst dumps (4 episodes
// x3) decoded as a sequential index table only (108 entries
// game 1, hash 0xd80ac658736bb725; 180 entries game 2), so
// g62 is acquitted and no sampled texture on the
// board_composite draw (pshash 0xf6d59530ca065410) holds the
// rows/logos: panel (#304), companion (#306), g177 (#309),
// both g71 (#310/#311) and g62 are all acquitted. Boards
// 138 defective / 0 clean; #247 daily. The remaining inputs
// to that draw are its buffers (vertex/index, attributes,
// uniform/storage descriptor buffers, push/user data), but
// no sample measures their counts or signature churn, so a
// full census cannot ship on a guessed rate (probe volume
// rule). This is the bounded first step only: full census
// lines for the first 64 matching draws plus the first 8
// matching draws per accepted episode, hard session cap
// 128 emitted lines, one cap line, counters lines at most
// 8 (at most 1 per episode), then self-silence except the
// counters the state keeps counting. Worst case
// 128 + 1 + 8 = 137 added lines by cap arithmetic,
// regardless of churn -- the only volume statement made.
// Matching = board_tex + non-panel RT + census pshash (the
// g71/g62 registration triple); pshash alone never matches.
// Distinct signature keys are counted in a capped table
// (512 distinct, overflow counted) with a last-key cache,
// so the sample measures churn without lining it. Pure
// state, fixture-extractable verbatim; the draw TU owns
// formatting and the mutex. Log-only; PanelTraceProbe
// bit 61 gates it, KYTY_PANELTRACE=0 kills it.
inline constexpr uint64_t kPanelOutFix332FirstCap      = 64;
inline constexpr uint64_t kPanelOutFix332PerEpisodeCap = 8;
inline constexpr uint64_t kPanelOutFix332SessionCap    = 128;
inline constexpr uint64_t kPanelOutFix332DistinctCap   = 512;
inline constexpr uint64_t kPanelOutFix332CountersCap   = 8;
inline constexpr uint64_t kPanelOutFix332WorstLines =
    kPanelOutFix332SessionCap + 1 + kPanelOutFix332CountersCap;
[[nodiscard]] constexpr bool PanelTraceOutFix332Wanted(
    bool board_tex, bool has_nonpanel_rt, uint64_t ps_hash) noexcept {
	return board_tex && has_nonpanel_rt &&
	       ps_hash == kPanelG71G62BoardPshash;
}
// Same FNV-style mix as the draw TU's PanelTraceHash, kept
// pure here so the fixture tests the shipped signature hash.
[[nodiscard]] constexpr uint64_t PanelTraceOutFix332Hash(
    uint64_t seed, uint64_t value) noexcept {
	uint64_t hash = seed ^ value;
	hash *= 0x100000001b3ull;
	return hash ^ (hash >> 29u);
}
struct PanelTraceOutFix332State {
	enum class Reason : int { Suppress = 0, First, Episode, FirstEpisode };
	struct Decision {
		bool   emit          = false;
		bool   cap_line      = false;
		bool   counters_line = false;
		Reason reason        = Reason::Suppress;
	};
	static constexpr uint64_t kDistinctSlots = 1024;

	uint64_t matching          = 0; // matching draws seen
	uint64_t emitted           = 0; // census lines emitted
	uint64_t first_emitted     = 0; // emitted via the first-64 lane
	uint64_t ep_emitted        = 0; // emitted in current_episode
	uint64_t current_episode   = 0;
	uint64_t counters_episode  = 0;
	uint64_t counters_lines    = 0;
	uint64_t suppressed        = 0; // matching draws not lined
	uint64_t distinct_count    = 0;
	uint64_t distinct_overflow = 0; // new keys past the distinct cap
	uint64_t max_vb            = 0;
	uint64_t max_attr          = 0;
	uint64_t max_desc          = 0;
	bool     cap_logged        = false;
	uint64_t last_key          = 0;
	bool     last_key_valid    = false;
	uint64_t distinct_keys[kDistinctSlots] {};
	bool     distinct_used[kDistinctSlots] {};
	// #317: user_data/ps_user_data hashes are out of the
	// signature key (#316: distinct on all 88 census
	// lines, distinct_overflow 266750 while the shape is
	// only 3 variants); churn is counted separately here
	// so distinct measures shape again. Counts stay in
	// the key (draw TU). Residual key churn: v0.3 addr
	// (19 addrs in #316), push/ps_shader_data (32 each).
	uint64_t user_data_churn    = 0;
	uint64_t ps_user_data_churn = 0;
	uint64_t last_user_data_hash    = 0;
	uint64_t last_ps_user_data_hash = 0;
	bool     user_data_seen         = false;
	void NoteUserData(uint64_t user_hash, uint64_t ps_hash) noexcept {
		if (user_data_seen) {
			if (user_hash != last_user_data_hash) {
				++user_data_churn;
			}
			if (ps_hash != last_ps_user_data_hash) {
				++ps_user_data_churn;
			}
		}
		user_data_seen         = true;
		last_user_data_hash    = user_hash;
		last_ps_user_data_hash = ps_hash;
	}

	void NoteDistinct(uint64_t key) noexcept {
		if (last_key_valid && key == last_key) {
			return; // steady state: one compare
		}
		last_key       = key;
		last_key_valid = true;
		uint64_t slot  = key & (kDistinctSlots - 1);
		for (uint64_t probe = 0; probe < kDistinctSlots; probe++) {
			if (!distinct_used[slot]) {
				if (distinct_count >= kPanelOutFix332DistinctCap) {
					++distinct_overflow;
					return;
				}
				distinct_used[slot] = true;
				distinct_keys[slot] = key;
				++distinct_count;
				return;
			}
			if (distinct_keys[slot] == key) {
				return;
			}
			slot = (slot + 1) & (kDistinctSlots - 1);
		}
		++distinct_overflow; // table full (cannot happen: cap < slots)
	}
	// One matching draw. episode/in_window come from
	// PanelTraceEpisodeWindow; counts are this draw's
	// vertex-buffer / attribute / descriptor-buffer totals.
	Decision Offer(uint64_t key, uint64_t episode, bool in_window,
	               uint64_t vb_count, uint64_t attr_count,
	               uint64_t desc_count) noexcept {
		Decision decision;
		++matching;
		if (vb_count > max_vb) {
			max_vb = vb_count;
		}
		if (attr_count > max_attr) {
			max_attr = attr_count;
		}
		if (desc_count > max_desc) {
			max_desc = desc_count;
		}
		NoteDistinct(key);
		if (in_window && episode != 0) {
			if (episode != current_episode) {
				current_episode = episode;
				ep_emitted      = 0;
			}
			if (episode != counters_episode &&
			    counters_lines < kPanelOutFix332CountersCap) {
				counters_episode       = episode;
				++counters_lines;
				decision.counters_line = true;
			}
		}
		const bool first_lane = first_emitted < kPanelOutFix332FirstCap;
		const bool ep_lane    = in_window && episode != 0 &&
		                     ep_emitted < kPanelOutFix332PerEpisodeCap;
		if (!first_lane && !ep_lane) {
			++suppressed;
			return decision;
		}
		if (emitted >= kPanelOutFix332SessionCap) {
			++suppressed;
			if (!cap_logged) {
				cap_logged        = true;
				decision.cap_line = true;
			}
			return decision;
		}
		decision.emit   = true;
		decision.reason = first_lane && ep_lane ? Reason::FirstEpisode
		                  : first_lane          ? Reason::First
		                                        : Reason::Episode;
		++emitted;
		if (first_lane) {
			++first_emitted;
		}
		if (ep_lane) {
			++ep_emitted;
		}
		return decision;
	}
};
[[nodiscard]] constexpr const char* PanelTraceOutFix332ReasonName(
    PanelTraceOutFix332State::Reason reason) noexcept {
	switch (reason) {
		case PanelTraceOutFix332State::Reason::First: return "first";
		case PanelTraceOutFix332State::Reason::Episode: return "episode";
		case PanelTraceOutFix332State::Reason::FirstEpisode:
			return "first_episode";
		case PanelTraceOutFix332State::Reason::Suppress: break;
	}
	return "suppress";
}


// Descriptor-buffer content witness (#317 outfix348):
// #316 branch 1 -- the board_composite draw is vertex-less
// (vb_num=0 attr_num=0, indexed prim=4, instance=1, index
// counts 12/120/192 = 2/20/32 quads) and its vertex-stage
// descriptor buffers v0.0/v0.1/v0.2 scale exactly per quad
// (32/176/272, 252/1404/2172, 160/880/1360), so the row
// table, if any, is in those three ranges. This lane
// witnesses their CONTENT, episode-tied only: hash-first
// on matching draws inside the published episode window
// (PanelTraceEpisodeWindow, 10 s; the g62 episode-force
// publish), dump on content-hash change per range+size or
// on a not-yet-dumped size at the g62 burst offsets
// 0/600/1800 ms, cap 3 dumps/episode/range and 72/session
// (8 episodes), hash evals capped 512/episode. Range size
// is bounded to the censused size and refused above 4096
// (censused max 2172) -- never the whole allocation.
// Guest bytes are read in the draw TU via
// LibKernel::Memory::TryReadBacking (the textureCache
// paneldump guest-snapshot path: fails closed when the
// range is unbacked, no ObtainBuffer/FindBuffer, so no
// binding-state perturbation); this core is pure and
// fixture-extractable verbatim. Volume on #316 numbers:
// matching 267262/150 min = 29.7/s, ~297 matching draws
// per 10 s window, so the 512 hash cap covers a full
// window with headroom; worst added lines 72 dump lines
// (hex payload at most 2172 B each) on top of the census
// lane's 137 cap. Log-only; PanelTraceProbe bit 61 gates
// it, KYTY_PANELTRACE=0 kills it.
inline constexpr uint64_t kPanelOutFix332RangeCount           = 3;
inline constexpr uint64_t kPanelOutFix332DumpCapPerEpisode    = 3;
inline constexpr uint64_t kPanelOutFix332HashCapPerEpisode    = 512;
inline constexpr uint64_t kPanelOutFix332EpisodeCap           = 8;
inline constexpr uint64_t kPanelOutFix332SessionDumpCap =
    kPanelOutFix332RangeCount * kPanelOutFix332DumpCapPerEpisode *
    kPanelOutFix332EpisodeCap;
inline constexpr uint64_t kPanelOutFix332MaxRangeSize         = 4096;
inline constexpr uint64_t kPanelOutFix332CensusedMaxRangeSize = 2172;
inline constexpr int64_t  kPanelOutFix332WindowMs             = 10000;
// FNV-1a 64 over the range bytes; pure so the fixture tests
// the shipped content hash (empty input = offset basis).
[[nodiscard]] constexpr uint64_t PanelTraceOutFix332ContentHash(
    const uint8_t* bytes, uint64_t size) noexcept {
	uint64_t hash = 0xcbf29ce484222325ull;
	for (uint64_t i = 0; i < size; i++) {
		hash ^= bytes[i];
		hash *= 0x100000001b3ull;
	}
	return hash;
}
struct PanelTraceOutFix332WitnessState {
	enum class Reason : int { None = 0, VariantBurst, HashChange };
	struct Decision {
		bool   dump   = false;
		Reason reason = Reason::None;
	};
	static constexpr uint64_t kRanges = kPanelOutFix332RangeCount;
	static constexpr uint64_t kSizes  = 3; // censused variants per range

	uint64_t episode         = 0;
	uint64_t hash_evals_ep   = 0;
	uint64_t hash_evals      = 0;
	uint64_t dumps_ep[kRanges] {};
	uint64_t dumped_size_ep[kRanges][kSizes] {};
	uint64_t total_dumps     = 0;
	uint64_t hash_changes    = 0;
	uint64_t read_fail       = 0;
	uint64_t oversize        = 0;
	uint64_t unexpected_size = 0;
	uint64_t slot_size[kRanges][kSizes] {};
	uint64_t slot_hash[kRanges][kSizes] {};
	bool     slot_used[kRanges][kSizes] {};

	void NoteEpisode(uint64_t ep) noexcept {
		if (ep != episode) {
			episode       = ep;
			hash_evals_ep = 0;
			for (uint64_t r = 0; r < kRanges; r++) {
				dumps_ep[r] = 0;
				for (uint64_t s = 0; s < kSizes; s++) {
					dumped_size_ep[r][s] = 0;
				}
			}
		}
	}
	// One matching draw inside the episode window: true =
	// read+hash the three ranges on this draw (counts one
	// hash eval). Outside the window / past the caps the
	// witness is silent; counters keep counting via Offer
	// only when a hash eval was granted.
	[[nodiscard]] bool WantHash(uint64_t ep, int64_t ms_since_accept) noexcept {
		if (ep == 0 || ms_since_accept < 0 ||
		    ms_since_accept > kPanelOutFix332WindowMs ||
		    total_dumps >= kPanelOutFix332SessionDumpCap) {
			return false;
		}
		NoteEpisode(ep);
		if (hash_evals_ep >= kPanelOutFix332HashCapPerEpisode) {
			return false;
		}
		++hash_evals_ep;
		++hash_evals;
		return true;
	}
	// One range on one hash-granted draw. read_ok=false is a
	// TryReadBacking refusal (counted, never dumped);
	// size 0 or above the bound is refused+counted before
	// any byte is trusted.
	Decision Offer(uint64_t ep, int64_t ms_since_accept, uint64_t range,
	               uint64_t size, uint64_t content_hash,
	               bool read_ok) noexcept {
		Decision decision;
		if (range >= kRanges) {
			++unexpected_size;
			return decision;
		}
		NoteEpisode(ep);
		if (!read_ok) {
			++read_fail;
			return decision;
		}
		if (size == 0 || size > kPanelOutFix332MaxRangeSize) {
			++oversize;
			return decision;
		}
		uint64_t slot  = kSizes;
		uint64_t free_ = kSizes;
		for (uint64_t s = 0; s < kSizes; s++) {
			if (slot_used[range][s] && slot_size[range][s] == size) {
				slot = s;
			}
			if (!slot_used[range][s] && free_ == kSizes) {
				free_ = s;
			}
		}
		bool changed = false;
		if (slot != kSizes) {
			changed            = content_hash != slot_hash[range][slot];
			slot_hash[range][slot] = content_hash;
		} else if (free_ != kSizes) {
			slot_used[range][free_] = true;
			slot_size[range][free_] = size;
			slot_hash[range][free_] = content_hash;
		} else {
			// A fourth size for this range: not censused in
			// #316. Counted; treated as changed so the dump
			// cap can still capture one specimen.
			++unexpected_size;
			changed = true;
		}
		if (changed) {
			++hash_changes;
		}
		if (dumps_ep[range] >= kPanelOutFix332DumpCapPerEpisode ||
		    total_dumps >= kPanelOutFix332SessionDumpCap) {
			return decision;
		}
		bool variant = true;
		for (uint64_t s = 0; s < kSizes; s++) {
			if (dumped_size_ep[range][s] == size) {
				variant = false;
			}
		}
		const bool burst_due =
		    ms_since_accept >=
		    kPanelG62EpisodeForceOffsetMs[dumps_ep[range]];
		if (changed) {
			decision.dump   = true;
			decision.reason = Reason::HashChange;
		} else if (variant && burst_due) {
			decision.dump   = true;
			decision.reason = Reason::VariantBurst;
		} else {
			return decision;
		}
		dumped_size_ep[range][dumps_ep[range]] = size;
		++dumps_ep[range];
		++total_dumps;
		return decision;
	}
};
[[nodiscard]] constexpr const char* PanelTraceOutFix332WitnessReasonName(
    PanelTraceOutFix332WitnessState::Reason reason) noexcept {
	switch (reason) {
		case PanelTraceOutFix332WitnessState::Reason::VariantBurst:
			return "variant_burst";
		case PanelTraceOutFix332WitnessState::Reason::HashChange:
			return "hash_change";
		case PanelTraceOutFix332WitnessState::Reason::None: break;
	}
	return "none";
}


// PS/sampler/RT state witness (#318 outfix348):
// #317 branch 2 -- v0.0/v0.1/v0.2 decode as overlapping
// views of static vertex geometry+UV (hashes identical
// eps1-3, zero zeroed records), so the ranges are
// acquitted as row-content carriers and the fault is
// downstream / in sampled content. Playing/other rows
// are quads in the SAME draw, so global PS state can
// only blank playing-team rows by interacting with
// per-quad data; this lane witnesses what still varies:
// bound image identities/views, sampler state, the
// unwitnessed descriptor inputs (v0.3 262144 churn addr,
// v0.4 25600000 static, p0.0 90864/100580/107296, p0.1
// 57344, p0.2 288), RT identity and blend/write state.
// Hash-first, episode-tied like #317: cap 512 hash
// evals/episode; dump the full state tuple on tuple
// change or on a not-yet-dumped index-count variant at
// the g62 burst offsets 0/600/1800 ms; cap 3
// dumps/episode, 72/session. The tuple hash is computed
// in the draw TU and EXCLUDES measured churn terms
// (v0.3 addr/key, push, shader_data, user_data hashes --
// printed, not hashed); the last tuple is remembered
// per index-count variant class (12/24/120/192/other)
// so the variant cycle itself is not a change.
// Hash-change dumps reserve the last episode slot for
// burst coverage until 1800 ms, so a churning tuple
// cannot starve the burst specimen. No RT readback:
// reading the RT post-draw would perturb the pipeline
// being measured. Pure state, fixture-extractable
// verbatim. Volume on #317 numbers: matching 352310,
// 4 episodes, hash cap 512 hit in eps2-3 (in-window
// rate above 51/s), so burst offsets 0/600/1800 ms land
// before cap exhaustion; dumps at most 3/episode (12 at
// 4 episodes), 72/session hard cap. Log-only;
// PanelTraceProbe bit 61 gates it, KYTY_PANELTRACE=0
// kills it.
inline constexpr uint64_t kPanelOutFix332PsDumpCapPerEpisode = 3;
inline constexpr uint64_t kPanelOutFix332PsHashCapPerEpisode = 512;
inline constexpr uint64_t kPanelOutFix332PsSessionDumpCap    = 72;
inline constexpr uint64_t kPanelOutFix332PsVariantCount      = 5;
inline constexpr int64_t  kPanelOutFix332PsWindowMs          = 10000;
// Index-count variant class: censused 12/120/192 plus
// the ep4 idx24 specimen; anything else is class 4.
[[nodiscard]] constexpr uint64_t PanelTraceOutFix332Variant(
    uint32_t index_count) noexcept {
	if (index_count <= 12) {
		return 0;
	}
	if (index_count <= 24) {
		return 1;
	}
	if (index_count <= 120) {
		return 2;
	}
	if (index_count <= 192) {
		return 3;
	}
	return 4;
}
struct PanelTraceOutFix332PsState {
	enum class Reason : int { None = 0, StateBurst, StateChange };
	struct Decision {
		bool   dump   = false;
		Reason reason = Reason::None;
	};
	static constexpr uint64_t kVariants =
	    kPanelOutFix332PsVariantCount;

	uint64_t episode       = 0;
	uint64_t hash_evals_ep = 0;
	uint64_t hash_evals    = 0;
	uint64_t dumps_ep      = 0;
	uint64_t total_dumps   = 0;
	uint64_t hash_changes  = 0;
	uint64_t burst_dumps   = 0;
	bool     dumped_variant_ep[kVariants] {};
	uint64_t last_tuple[kVariants] {};
	bool     tuple_seen[kVariants] {};

	void NoteEpisode(uint64_t ep) noexcept {
		if (ep != episode) {
			episode       = ep;
			hash_evals_ep = 0;
			dumps_ep      = 0;
			for (uint64_t v = 0; v < kVariants; v++) {
				dumped_variant_ep[v] = false;
			}
		}
	}
	// One matching draw inside the episode window: true =
	// hash the state tuple on this draw (counts one hash
	// eval). Outside the window / past the caps the
	// witness is silent.
	[[nodiscard]] bool WantHash(uint64_t ep,
	                            int64_t  ms_since_accept) noexcept {
		if (ep == 0 || ms_since_accept < 0 ||
		    ms_since_accept > kPanelOutFix332PsWindowMs ||
		    total_dumps >= kPanelOutFix332PsSessionDumpCap) {
			return false;
		}
		NoteEpisode(ep);
		if (hash_evals_ep >=
		    kPanelOutFix332PsHashCapPerEpisode) {
			return false;
		}
		++hash_evals_ep;
		++hash_evals;
		return true;
	}
	// One hash-granted draw. changed = tuple differs from
	// the last tuple for this index-count variant class
	// (first sight of a variant is not a change; it dumps
	// via burst). Burst dumps a not-yet-dumped variant at
	// the g62 offsets; hash-change dumps immediately but
	// reserves the last episode slot for burst coverage
	// until the 1800 ms offset has passed.
	Decision Offer(uint64_t ep, int64_t ms_since_accept,
	               uint32_t index_count, uint64_t tuple_hash) noexcept {
		Decision decision;
		NoteEpisode(ep);
		const uint64_t variant =
		    PanelTraceOutFix332Variant(index_count);
		const bool changed = tuple_seen[variant] &&
		                     tuple_hash != last_tuple[variant];
		tuple_seen[variant] = true;
		last_tuple[variant] = tuple_hash;
		if (changed) {
			++hash_changes;
		}
		if (dumps_ep >= kPanelOutFix332PsDumpCapPerEpisode ||
		    total_dumps >= kPanelOutFix332PsSessionDumpCap) {
			return decision;
		}
		const uint64_t burst_index =
		    dumps_ep < 2 ? dumps_ep : 2;
		const bool burst_due =
		    ms_since_accept >=
		    kPanelG62EpisodeForceOffsetMs[burst_index];
		if (!dumped_variant_ep[variant] && burst_due) {
			decision.dump   = true;
			decision.reason = Reason::StateBurst;
			++burst_dumps;
		} else if (changed &&
		           (dumps_ep + 1 <
		                kPanelOutFix332PsDumpCapPerEpisode ||
		            ms_since_accept >=
		                kPanelG62EpisodeForceOffsetMs[2])) {
			decision.dump   = true;
			decision.reason = Reason::StateChange;
		} else {
			return decision;
		}
		dumped_variant_ep[variant] = true;
		++dumps_ep;
		++total_dumps;
		return decision;
	}
};
[[nodiscard]] constexpr const char*
PanelTraceOutFix332PsReasonName(
    PanelTraceOutFix332PsState::Reason reason) noexcept {
	switch (reason) {
		case PanelTraceOutFix332PsState::Reason::StateBurst:
			return "state_burst";
		case PanelTraceOutFix332PsState::Reason::StateChange:
			return "state_change";
		case PanelTraceOutFix332PsState::Reason::None: break;
	}
	return "none";
}

// Big descriptor-buffer content witness (#320 outfix348):
// #319 verdict boards 152 defective / 0 clean -- all 10
// composite tex slots named and acquitted as the row-logo
// source (s5 halftone, s6 splash in-episode). Remaining
// unwitnessed content on the convicted board_composite
// draw is descriptor-buffer content: v0.3 (262144 B, addr
// churns), v0.4 (25600000 B, static addr) and p0.0
// (90864/100580/107296 B variants). Hashing 25.9 MB on
// every matching draw (in-window rate above 51/s in
// #317/#318) would perturb the session, so this lane is
// burst-only: one eval on the first matching draw at or
// after each g62 burst offset 0/600/1800 ms inside the
// published 10 s episode window, cap 3 evals/episode,
// 24/session. Each eval reads the three ranges in 64 KiB
// blocks via TryReadBacking (draw TU), hashes 4 KiB
// chunks word-wise (v0.4 = exactly 6250 chunks, v0.3 =
// 64, p0.0 = 23-27), and logs one summary per range:
// total hash, nonzero/zero chunks, nonzero words,
// first/last nonzero chunk, chunks changed vs the
// baseline (previous episode's first burst at eval 0;
// this episode's first burst at evals 1-2), addr/size
// change flags, read-fail chunks. Hex specimens are
// hash-first and bounded: changed chunks when any
// changed, else nonzero chunks (sparse-surface first-N
// unseen), spaced across the flagged set including
// first+last, cap 16/range at eval 0 and 4/range at
// evals 1-2 (worst 72 chunk lines/episode, 576/session,
// 8192 hex chars each). Oversize ranges are refused
// unread; unexpected sizes are counted and still
// witnessed within the per-range bound; a missing range
// logs a named skip. Decode: row/logo-scoped records
// present in-episode (changed/nonzero structure tied to
// episodes) + blank slots = shader execution; static
// content with no row structure = logo source is
// outside this draw / upstream. Pure state here,
// fixture-extractable verbatim. Log-only;
// PanelTraceProbe bit 61 gates it, KYTY_PANELTRACE=0
// kills it.
inline constexpr uint64_t kPanelOutFix332BigRangeCount        = 3;
inline constexpr uint64_t kPanelOutFix332BigChunkSize         = 4096;
inline constexpr uint64_t kPanelOutFix332BigBlockSize         = 65536;
inline constexpr uint64_t kPanelOutFix332BigMaxChunks         = 6250;
inline constexpr uint64_t kPanelOutFix332BigEvalCapPerEpisode = 3;
inline constexpr uint64_t kPanelOutFix332BigEpisodeCap        = 8;
inline constexpr uint64_t kPanelOutFix332BigSessionEvalCap =
    kPanelOutFix332BigEvalCapPerEpisode *
    kPanelOutFix332BigEpisodeCap;
inline constexpr uint64_t kPanelOutFix332BigSpecimenCapFirst  = 16;
inline constexpr uint64_t kPanelOutFix332BigSpecimenCapLater  = 4;
inline constexpr int64_t  kPanelOutFix332BigWindowMs          = 10000;
// Range identity is stage+slot on the census triple,
// never address or size alone: 0=v0.3, 1=v0.4, 2=p0.0.
[[nodiscard]] constexpr int64_t PanelTraceOutFix332BigRangeId(
    char stage_kind, uint32_t stage, uint32_t slot) noexcept {
	if (stage == 0 && stage_kind == 'v' && slot == 3) {
		return 0;
	}
	if (stage == 0 && stage_kind == 'v' && slot == 4) {
		return 1;
	}
	if (stage == 0 && stage_kind == 'p' && slot == 0) {
		return 2;
	}
	return -1;
}
[[nodiscard]] constexpr const char* PanelTraceOutFix332BigRangeName(
    uint64_t range) noexcept {
	switch (range) {
		case 0: return "v0.3";
		case 1: return "v0.4";
		case 2: return "p0.0";
		default: break;
	}
	return "none";
}
// Hard read bound per range; anything above is refused
// unread (oversize), never partially trusted.
[[nodiscard]] constexpr uint64_t PanelTraceOutFix332BigMaxSize(
    uint64_t range) noexcept {
	switch (range) {
		case 0: return 262144;
		case 1: return 25600000;
		case 2: return 131072;
		default: break;
	}
	return 0;
}
// Censused sizes (#316/#318): v0.3/v0.4 fixed, p0.0 three
// variants. An unexpected size inside the bound is
// counted and still witnessed.
[[nodiscard]] constexpr bool PanelTraceOutFix332BigSizeExpected(
    uint64_t range, uint64_t size) noexcept {
	switch (range) {
		case 0: return size == 262144;
		case 1: return size == 25600000;
		case 2:
			return size == 90864 || size == 100580 ||
			       size == 107296;
		default: break;
	}
	return false;
}
[[nodiscard]] constexpr uint64_t PanelTraceOutFix332BigChunkCount(
    uint64_t size) noexcept {
	return (size + kPanelOutFix332BigChunkSize - 1) /
	       kPanelOutFix332BigChunkSize;
}
// Word-wise FNV-1a over one chunk (u64 words assembled
// little-endian, tail bytes folded in); pure so the
// fixture tests the shipped hash. Empty input = basis.
struct PanelTraceOutFix332ChunkStats {
	uint64_t hash          = 0xcbf29ce484222325ull;
	uint64_t nonzero_words = 0;
};
[[nodiscard]] constexpr PanelTraceOutFix332ChunkStats
PanelTraceOutFix332ChunkHash(const uint8_t* bytes,
                             uint64_t       size) noexcept {
	PanelTraceOutFix332ChunkStats stats;
	uint64_t                      i = 0;
	for (; i + 8 <= size; i += 8) {
		uint64_t word = 0;
		for (uint64_t b = 0; b < 8; b++) {
			word |= static_cast<uint64_t>(bytes[i + b]) << (8 * b);
		}
		if (word != 0) {
			++stats.nonzero_words;
		}
		stats.hash ^= word;
		stats.hash *= 0x100000001b3ull;
	}
	if (i < size) {
		uint64_t word = 0;
		for (uint64_t b = 0; i + b < size; b++) {
			word |= static_cast<uint64_t>(bytes[i + b]) << (8 * b);
		}
		if (word != 0) {
			++stats.nonzero_words;
		}
		stats.hash ^= word + size;
		stats.hash *= 0x100000001b3ull;
	}
	return stats;
}
// Spaced specimen selection over flagged chunks: all of
// them when they fit the cap, else cap indices spaced
// across the flagged set including first and last, so a
// specimen set covers the whole range instead of only
// its head. Returns the selected count (<= cap).
[[nodiscard]] constexpr uint64_t PanelTraceOutFix332SelectSpecimens(
    const bool* flagged, uint64_t count, uint64_t cap,
    uint64_t* out, uint64_t out_cap) noexcept {
	if (cap > out_cap) {
		cap = out_cap;
	}
	uint64_t flagged_count = 0;
	for (uint64_t i = 0; i < count; i++) {
		if (flagged[i]) {
			++flagged_count;
		}
	}
	if (flagged_count == 0 || cap == 0) {
		return 0;
	}
	if (flagged_count <= cap) {
		uint64_t n = 0;
		for (uint64_t i = 0; i < count; i++) {
			if (flagged[i]) {
				out[n++] = i;
			}
		}
		return n;
	}
	uint64_t n = 0;
	for (uint64_t s = 0; s < cap; s++) {
		const uint64_t want_pos =
		    s * (flagged_count - 1) / (cap - 1);
		uint64_t pos = 0;
		for (uint64_t i = 0; i < count; i++) {
			if (!flagged[i]) {
				continue;
			}
			if (pos == want_pos) {
				out[n++] = i;
				break;
			}
			++pos;
		}
	}
	return n;
}
struct PanelTraceOutFix332BigState {
	uint64_t episode            = 0;
	uint64_t evals_ep           = 0;
	uint64_t total_evals        = 0;
	uint64_t summaries          = 0;
	uint64_t specimen_dumps     = 0;
	uint64_t specimen_read_fail = 0;
	uint64_t changed_chunks     = 0;
	uint64_t read_fail_chunks   = 0;
	uint64_t oversize           = 0;
	uint64_t unexpected_size    = 0;
	uint64_t missing            = 0;
	bool     baseline_valid[kPanelOutFix332BigRangeCount] {};
	uint64_t baseline_episode[kPanelOutFix332BigRangeCount] {};
	uint64_t baseline_addr[kPanelOutFix332BigRangeCount] {};
	uint64_t baseline_size[kPanelOutFix332BigRangeCount] {};
	uint64_t baseline_chunks[kPanelOutFix332BigRangeCount] {};
	uint64_t baseline_hash[kPanelOutFix332BigRangeCount]
	                      [kPanelOutFix332BigMaxChunks] {};
	bool     baseline_readok[kPanelOutFix332BigRangeCount]
	                        [kPanelOutFix332BigMaxChunks] {};

	// One matching draw inside the episode window: eval
	// index 0/1/2 when a burst offset is due, else -1.
	// A too-early offer consumes nothing; an expired
	// offer settles the episode (g62 force semantics).
	[[nodiscard]] int64_t WantEval(uint64_t ep,
	                               int64_t  ms_since_accept) noexcept {
		if (ep == 0 || ms_since_accept < 0 ||
		    total_evals >= kPanelOutFix332BigSessionEvalCap) {
			return -1;
		}
		if (ep != episode) {
			episode  = ep;
			evals_ep = 0;
		}
		if (ms_since_accept > kPanelOutFix332BigWindowMs) {
			evals_ep = kPanelOutFix332BigEvalCapPerEpisode;
			return -1;
		}
		if (evals_ep >= kPanelOutFix332BigEvalCapPerEpisode ||
		    ms_since_accept <
		        kPanelG62EpisodeForceOffsetMs[evals_ep]) {
			return -1;
		}
		const int64_t eval_index = static_cast<int64_t>(evals_ep);
		++evals_ep;
		++total_evals;
		return eval_index;
	}
};

// GPU-side v0.4 witness (#321 outfix348): #320 verdict
// boards 157 defective / 0 clean -- v0.4 (25600000 B,
// vertex-stage descriptor slot 4) all-zero in guest CPU
// backing at all 15 evals (5 episodes x 3), v0.3 a live
// id table, p0.0 static. Zero backing is a coverage
// caveat, not acquittal: genuinely zero/unused, or
// GPU-written bytes that never land in CPU backing.
// #321 reads v0.4 AS THE SHADER CONSUMES IT: the bound
// host Vulkan buffer range PreparedBindings::buffers[4]
// {buffer, offset, range} is copied (vkCmdCopyBuffer,
// recorded pre-draw in the current command buffer after
// PrepareGraphicsBindings, barriers AllCommands->Transfer
// ->Host, the DownloadBufferMemory pattern) into a
// dedicated single-flight MemoryUsage::Download buffer,
// then hashed in a scheduler DeferHostOperation (the
// textureCache paneldump host-completion pattern) -- no
// synchronous wait, no fence handling of our own, no
// ObtainBuffer/FindBuffer, no guest deref. Episode-forced
// like #320: evals on the first matching draw at/after
// 0/600/1800 ms in the 10 s episode window, cap
// 3/episode, 24/session, single-flight (a still-pending
// copy skips the eval, counted, never queued). Hash-first
// 4 KiB chunks (6250, full coverage, same chunk hash as
// #320); specimens bounded 16 at eval 0, 4 later
// (changed vs baseline, else GPU-nonzero, spaced
// first+last). The same-eval CPU-backing chunk hashes are
// stashed from the #320 big lane (no second CPU read) and
// compared chunk-by-chunk in the deferred op: GPU vs CPU
// nonzero/diff counts are the discriminator. Decode:
// GPU-nonzero + blank boards = content reaches the draw,
// fault is shader execution/downstream; GPU-zero with
// complete coverage = v0.4 acquitted/unused as bound.
// Coverage gate (Dec 21 probe-length rule): >=2 episodes
// with complete dumps (3 summaries each), read_fail=0;
// 150 min is a ceiling only. Pure state here,
// fixture-extractable verbatim. Log-only;
// PanelTraceProbe bit 61 gates it, KYTY_PANELTRACE=0
// kills it.
inline constexpr uint64_t kPanelOutFix332Size            = 25600000;
inline constexpr uint64_t kPanelOutFix332Chunks          = 6250;
inline constexpr uint64_t kPanelOutFix332EvalCapPerEpisode = 3;
inline constexpr uint64_t kPanelOutFix332GpuEpisodeCap      = 8;
inline constexpr uint64_t kPanelOutFix332SessionEvalCap  =
    kPanelOutFix332EvalCapPerEpisode *
    kPanelOutFix332GpuEpisodeCap;
inline constexpr uint64_t kPanelOutFix332SpecimenCapFirst = 16;
inline constexpr uint64_t kPanelOutFix332SpecimenCapLater = 4;
inline constexpr int64_t  kPanelOutFix332GpuWindowMs        = 10000;
// Target identity is stage+slot+size on the census triple,
// never address alone: vertex stage 0 slot 4 at the
// censused size, host buffer present, host range covering
// the whole guest range (VK_WHOLE_SIZE passes >=).
[[nodiscard]] constexpr bool PanelTraceOutFix332Wanted(
    char stage_kind, uint32_t stage, uint32_t slot,
    uint64_t guest_size, bool host_present,
    uint64_t host_range) noexcept {
	return stage == 0 && stage_kind == 'v' && slot == 4 &&
	       guest_size == kPanelOutFix332Size && host_present &&
	       host_range >= kPanelOutFix332Size;
}
enum PanelTraceOutFix332PlanReason : uint64_t {
	kPanelOutFix332PlanOk       = 0,
	kPanelOutFix332PlanMissing  = 1,
	kPanelOutFix332PlanDrift    = 2,
	kPanelOutFix332PlanBusy     = 3,
	kPanelOutFix332PlanDstSmall = 4,
};
[[nodiscard]] constexpr const char* PanelTraceOutFix332PlanName(
    uint64_t reason) noexcept {
	switch (reason) {
		case kPanelOutFix332PlanOk: return "ok";
		case kPanelOutFix332PlanMissing: return "missing";
		case kPanelOutFix332PlanDrift: return "drift";
		case kPanelOutFix332PlanBusy: return "busy";
		case kPanelOutFix332PlanDstSmall: return "dst_small";
		default: break;
	}
	return "unknown";
}
struct PanelTraceOutFix332CopyPlan {
	bool     ok         = false;
	uint64_t reason     = kPanelOutFix332PlanMissing;
	uint64_t src_offset = 0;
	uint64_t dst_offset = 0;
	uint64_t bytes      = 0;
};
// One copy plan per eval: exactly the bound range, never
// more (host_range may exceed the guest size; the shader
// descriptor range is the bound, the guest size is what
// #320 witnessed -- copy the guest size from host_offset).
[[nodiscard]] constexpr PanelTraceOutFix332CopyPlan
PanelTraceOutFix332Plan(bool found, char stage_kind,
                        uint32_t stage, uint32_t slot,
                        uint64_t guest_size, bool host_present,
                        uint64_t host_offset, uint64_t host_range,
                        uint64_t dst_size, bool busy) noexcept {
	PanelTraceOutFix332CopyPlan plan;
	if (!found) {
		plan.reason = kPanelOutFix332PlanMissing;
		return plan;
	}
	if (!PanelTraceOutFix332Wanted(stage_kind, stage, slot,
	                               guest_size, host_present,
	                               host_range)) {
		plan.reason = kPanelOutFix332PlanDrift;
		return plan;
	}
	if (busy) {
		plan.reason = kPanelOutFix332PlanBusy;
		return plan;
	}
	if (dst_size < kPanelOutFix332Size) {
		plan.reason = kPanelOutFix332PlanDstSmall;
		return plan;
	}
	plan.ok         = true;
	plan.reason     = kPanelOutFix332PlanOk;
	plan.src_offset = host_offset;
	plan.dst_offset = 0;
	plan.bytes      = kPanelOutFix332Size;
	return plan;
}
// Chunk-by-chunk GPU vs CPU comparison (deferred op).
// cpu_readok false chunks are excluded from diff counts
// and counted separately -- never silently equal.
struct PanelTraceOutFix332Compare {
	uint64_t gpu_nonzero_chunks = 0;
	uint64_t gpu_nonzero_words  = 0;
	int64_t  gpu_first_nonzero  = -1;
	int64_t  gpu_last_nonzero   = -1;
	uint64_t cpu_nonzero_chunks = 0;
	uint64_t gpu_only_nonzero   = 0;
	uint64_t cpu_only_nonzero   = 0;
	uint64_t hash_diff_chunks   = 0;
	int64_t  first_diff         = -1;
	int64_t  last_diff          = -1;
	uint64_t cpu_read_fail      = 0;
	uint64_t gpu_total_hash     = 0xcbf29ce484222325ull;
};
[[nodiscard]] constexpr PanelTraceOutFix332Compare
PanelTraceOutFix332CompareChunks(const uint64_t* gpu_hash,
                                 const uint64_t* gpu_nonzero,
                                 const uint64_t* cpu_hash,
                                 const uint64_t* cpu_nonzero,
                                 const bool*     cpu_readok,
                                 uint64_t        count) noexcept {
	PanelTraceOutFix332Compare out;
	out.gpu_total_hash =
	    PanelTraceOutFix332Hash(out.gpu_total_hash,
	                            kPanelOutFix332Size);
	for (uint64_t c = 0; c < count; c++) {
		out.gpu_total_hash =
		    PanelTraceOutFix332Hash(out.gpu_total_hash,
		                            gpu_hash[c]);
		const bool gpu_nz = gpu_nonzero[c] > 0;
		if (gpu_nz) {
			++out.gpu_nonzero_chunks;
			out.gpu_nonzero_words += gpu_nonzero[c];
			if (out.gpu_first_nonzero < 0) {
				out.gpu_first_nonzero =
				    static_cast<int64_t>(c);
			}
			out.gpu_last_nonzero = static_cast<int64_t>(c);
		}
		if (!cpu_readok[c]) {
			++out.cpu_read_fail;
			continue;
		}
		const bool cpu_nz = cpu_nonzero[c] > 0;
		if (cpu_nz) {
			++out.cpu_nonzero_chunks;
		}
		if (gpu_nz && !cpu_nz) {
			++out.gpu_only_nonzero;
		}
		if (cpu_nz && !gpu_nz) {
			++out.cpu_only_nonzero;
		}
		if (gpu_hash[c] != cpu_hash[c]) {
			++out.hash_diff_chunks;
			if (out.first_diff < 0) {
				out.first_diff = static_cast<int64_t>(c);
			}
			out.last_diff = static_cast<int64_t>(c);
		}
	}
	return out;
}
// Coverage gate: complete episodes = 3 summaries each.
[[nodiscard]] constexpr bool PanelTraceOutFix332CoverageGate(
    uint64_t complete_episodes, uint64_t read_fail_chunks,
    uint64_t summaries) noexcept {
	return complete_episodes >= 2 && read_fail_chunks == 0 &&
	       summaries >= complete_episodes *
	                        kPanelOutFix332EvalCapPerEpisode;
}
struct PanelTraceOutFix332GpuState {
	// Record side (census mutex): eval cadence.
	uint64_t episode     = 0;
	uint64_t evals_ep    = 0;
	uint64_t total_evals = 0;
	// Cross-thread counters (deferred op increments).
	std::atomic<uint64_t> records          {0};
	std::atomic<uint64_t> summaries        {0};
	std::atomic<uint64_t> specimen_dumps   {0};
	std::atomic<uint64_t> skips            {0};
	std::atomic<uint64_t> busy_skips       {0};
	std::atomic<uint64_t> read_fail_chunks {0};
	std::atomic<uint64_t> changed_chunks   {0};
	std::atomic<uint64_t> complete_episodes {0};
	// Deferred side only (single-flight): baseline +
	// complete-episode tracking.
	bool     baseline_valid   = false;
	uint64_t baseline_episode = 0;
	uint64_t baseline_hash[kPanelOutFix332Chunks] {};
	uint64_t summaries_episode = 0;
	uint64_t summaries_in_ep   = 0;

	[[nodiscard]] int64_t WantEval(uint64_t ep,
	                               int64_t  ms_since_accept) noexcept {
		if (ep == 0 || ms_since_accept < 0 ||
		    total_evals >= kPanelOutFix332SessionEvalCap) {
			return -1;
		}
		if (ep != episode) {
			episode  = ep;
			evals_ep = 0;
		}
		if (ms_since_accept > kPanelOutFix332GpuWindowMs) {
			evals_ep = kPanelOutFix332EvalCapPerEpisode;
			return -1;
		}
		if (evals_ep >= kPanelOutFix332EvalCapPerEpisode ||
		    ms_since_accept <
		        kPanelG62EpisodeForceOffsetMs[evals_ep]) {
			return -1;
		}
		const int64_t eval_index = static_cast<int64_t>(evals_ep);
		++evals_ep;
		++total_evals;
		return eval_index;
	}
	// Deferred side: one finished summary; returns true
	// when this summary completes its episode (3rd).
	bool NoteSummary(uint64_t ep) noexcept {
		if (ep != summaries_episode) {
			summaries_episode = ep;
			summaries_in_ep   = 0;
		}
		++summaries_in_ep;
		if (summaries_in_ep ==
		    kPanelOutFix332EvalCapPerEpisode) {
			complete_episodes.fetch_add(
			    1, std::memory_order_relaxed);
			return true;
		}
		return false;
	}
};


// Outside census control lanes (#326, kept in #327):
// tier1-5 writer lanes, named cand, burst summaries
// eval0-3 (complete at eval2, late at eval3), learned set
// 512/32 LRU, scene/mid relevance counter-only bits
// (rel_scene/rel_mid). #326 verdict branch 2 in substance
// (3 complete + 3 late episodes, gate=1,
// learned_complete=1, zero lane overflow at eval3, boards
// 190 defective / 0 clean): #327 adds the exact-extent
// scene/mid discriminator below this control core (see
// PanelTraceOut332* after the cand state). Burst
// summaries cap 4/episode, 32/session; coverage gate >=2
// complete AND >=2 late episodes, 150 min ceiling,
// harness v108 early-stop. Pure state here,
// fixture-extractable verbatim. Log-only; PanelTraceProbe
// bit 61 gates it, KYTY_PANELTRACE=0 kills it.
inline constexpr uint64_t kPanelOut332TierCount       = 5;
inline constexpr uint64_t kPanelOut332TierCap[kPanelOut332TierCount] = {
    40, 40, 60, 20, 20};
inline constexpr uint64_t kPanelOut332LogCapPerEpisode = 180;
inline constexpr uint64_t kPanelOut332LogCapSession    = 800;
inline constexpr uint64_t kPanelOut332DistinctCap      = 1600;
inline constexpr uint64_t kPanelOut332SummaryCapPerEpisode = 4;
inline constexpr uint64_t kPanelOut332EpisodeCap       = 8;
inline constexpr uint64_t kPanelOut332SummaryCapSession =
    kPanelOut332SummaryCapPerEpisode * kPanelOut332EpisodeCap;
// complete_episodes increments at this many summaries
// (eval2), unchanged from #325; eval3 is the late
// final-overflow summary and feeds late_episodes/gate.
inline constexpr uint64_t kPanelOut332CompleteSummariesPerEpisode = 3;
inline constexpr int64_t kPanelOut332SummaryOffsetMs[
    kPanelOut332SummaryCapPerEpisode] = {0, 600, 1800, 9000};
inline constexpr uint64_t kPanelOut332LearnedAddrCap   = 512;
inline constexpr uint64_t kPanelOut332LearnedExtentCap = 32;
inline constexpr uint64_t kPanelOut332TombstoneCap     = 1024;
inline constexpr uint64_t kPanelOut332CandNamedCapPerEpisode = 12;
inline constexpr uint64_t kPanelOut332CandNamedCapSession    = 48;
inline constexpr uint64_t kPanelOut332CandTier1CapPerEpisode = 8;
inline constexpr uint64_t kPanelOut332CandTier1CapSession    = 32;
inline constexpr uint64_t kPanelOut332CandCapPerEpisode =
    kPanelOut332CandNamedCapPerEpisode +
    kPanelOut332CandTier1CapPerEpisode;
inline constexpr uint64_t kPanelOut332CandCapSession =
    kPanelOut332CandNamedCapSession +
    kPanelOut332CandTier1CapSession;
inline constexpr uint64_t kPanelOut332CandSampleBytes   = 65536;
inline constexpr uint64_t kPanelOut332CandSampleChunks  = 8;
inline constexpr uint64_t kPanelOut332CandChunkBytes    = 8192;
inline constexpr int64_t  kPanelOut332WindowMs         = 10000;
// Worst-line totals (control + #327 lanes) are in the
// PanelTraceOut332 core below the cand state.
// Relevance bits (logged on every outdraw/cand line).
inline constexpr uint64_t kPanelOut332RelRtAddr        = 1;
inline constexpr uint64_t kPanelOut332RelRtExtent      = 2;
inline constexpr uint64_t kPanelOut332RelAfterComposite = 4;
inline constexpr uint64_t kPanelOut332RelRtLogoExtent  = 8;
inline constexpr uint64_t kPanelOut332RelTexSize       = 16;
inline constexpr uint64_t kPanelOut332RelBufferSize    = 32;
inline constexpr uint64_t kPanelOut332RelUbiquitous    = 64;
inline constexpr uint64_t kPanelOut332RelSceneRt       = 128;
inline constexpr uint64_t kPanelOut332RelMidRt         = 256;
inline constexpr uint64_t kPanelOut332RelBitCount      = 9;
// Named witness pshashes: #322 tier-1 pair plus the
// #323 tier3 rt_logo writer (1024x512 blend1).
inline constexpr uint64_t kPanelOut332CandPshashA =
    0xed2e822d43dfbb9cull;
inline constexpr uint64_t kPanelOut332CandPshashB =
    0x4193eedf5c02d87eull;
inline constexpr uint64_t kPanelOut332CandPshashC =
    0x479bc5498f8672fcull;
[[nodiscard]] constexpr bool PanelTraceOut332IsNamedCandidate(
    uint64_t ps_hash) noexcept {
	return ps_hash == kPanelOut332CandPshashA ||
	       ps_hash == kPanelOut332CandPshashB ||
	       ps_hash == kPanelOut332CandPshashC;
}
// Narrowed vs #323: tier==1 now means small/strip
// learned-RT writer only (scene draws are tier 0), so
// the generic cand lane cannot fire at scene scale.
[[nodiscard]] constexpr bool PanelTraceOut332IsCandidate(
    uint64_t ps_hash, uint64_t tier) noexcept {
	return PanelTraceOut332IsNamedCandidate(ps_hash) ||
	       tier == 1;
}
// Known logo/atlas surfaces from the #318/#319/#321
// census (unchanged from #322).
[[nodiscard]] constexpr bool PanelTraceOut332TexExtentKnown(
    uint32_t width, uint32_t height) noexcept {
	return (width == 1024u && height == 1024u) ||
	       (width == 1024u && height == 512u) ||
	       (width == 128u && height == 128u) ||
	       (width == 64u && height == 4u) ||
	       (width == 512u && height == 512u);
}
[[nodiscard]] constexpr bool PanelTraceOut332TexSizeKnown(
    uint64_t size) noexcept {
	return size == 1400832ull || size == 2097152ull ||
	       size == 131072ull || size == 524288ull ||
	       size == 16777216ull || size == 3342336ull ||
	       size == 8650752ull;
}
[[nodiscard]] constexpr bool PanelTraceOut332RtLogoExtent(
    uint32_t width, uint32_t height) noexcept {
	return (width == 1024u && height == 512u) ||
	       (width == 1024u && height == 1024u) ||
	       (width == 128u && height == 128u) ||
	       (width == 64u && height == 4u);
}
// Small/strip RT extent class (#325, kept): the surfaces
// a logo layer/strip can live on, vs scene-sized RTs.
// In: 832x112 / 256x8 strips, 684x384, 1024x512 board
// class, any strip with min dimension <=128 and max
// <=4096. Out: 1281x720 scene, 1440x1232, 1920x1080,
// 1024x1024 (tier3 rt_logo still logs it). #326 carves
// exactly 684x384 back out of relevance in RtBits below
// (mid-extent flood); the geometric class is unchanged.
[[nodiscard]] constexpr bool PanelTraceOut332SmallStripExtent(
    uint32_t width, uint32_t height) noexcept {
	if (width == 0u || height == 0u) {
		return false;
	}
	const uint64_t area =
	    static_cast<uint64_t>(width) * height;
	const uint32_t lo = width < height ? width : height;
	const uint32_t hi = width < height ? height : width;
	return area <= 600000ull || (lo <= 128u && hi <= 4096u);
}
// Mid extent (#326): exactly the 684x384 surface whose
// learned-RT writers flooded tier1/2/4 in #325 (ep1
// overflow 1617/1617 by eval2; tier4 overflow 2594
// ep2). Exact extent only -- 384x684 or near sizes are
// not carved out (unobserved, named assumption).
[[nodiscard]] constexpr bool PanelTraceOut332MidExtent(
    uint32_t width, uint32_t height) noexcept {
	return width == 684u && height == 384u;
}
// Relevance bits for one color target (#326): learned
// addr/extent relevance only on small/strip extents
// other than 684x384; a learned 684x384 RT sets
// RelMidRt alone (counter-only, rel_mid), a learned
// scene-sized RT sets RelSceneRt alone (counter-only,
// rel_scene). rt_logo extent bit is size-class
// independent so tier3 keeps 1024x1024/1024x512 writers
// and is unaffected by the mid carve-out.
[[nodiscard]] constexpr uint64_t PanelTraceOut332RtBits(
    bool addr_known, bool extent_known, uint32_t width,
    uint32_t height) noexcept {
	uint64_t bits = 0;
	if (PanelTraceOut332MidExtent(width, height)) {
		if (addr_known || extent_known) {
			bits |= kPanelOut332RelMidRt;
		}
	} else if (PanelTraceOut332SmallStripExtent(width, height)) {
		if (addr_known) {
			bits |= kPanelOut332RelRtAddr;
		}
		if (extent_known) {
			bits |= kPanelOut332RelRtExtent;
		}
	} else if (addr_known || extent_known) {
		bits |= kPanelOut332RelSceneRt;
	}
	if (PanelTraceOut332RtLogoExtent(width, height)) {
		bits |= kPanelOut332RelRtLogoExtent;
	}
	return bits;
}
// Descriptor-buffer sizes from the composite census,
// minus the ubiquitous 288/57344 (#322: rel_buffer
// 82192/31407 per episode, dominated by scene draws
// binding them; they are counted via the ubiquitous
// bit and can never promote a draw into a lane).
[[nodiscard]] constexpr bool PanelTraceOut332BufferSizeKnown(
    uint64_t size) noexcept {
	return size == 262144ull || size == 25600000ull ||
	       size == 90864ull || size == 100580ull;
}
[[nodiscard]] constexpr bool PanelTraceOut332BufferSizeUbiquitous(
    uint64_t size) noexcept {
	return size == 288ull || size == 57344ull;
}
// Logging lane from relevance bits; 0 = counter-only
// (tex/buffer/ubiquitous size alone, scene-RT bit alone,
// mid-RT bit alone, or nothing). The rt_logo lane (3) is
// reachable only via an rt_logo extent, so tex/buffer
// flood cannot starve it; tier1/2/4/5 are reachable
// only via small/strip learned-RT bits other than the
// 684x384 mid extent (PanelTraceOut332RtBits), so
// neither the 1281x720 scene flood nor the 684x384 mid
// flood can starve them; a tex/buffer match promotes
// only with a non-mid small/strip learned RT extent
// (tier4), rt_logo extent (tier3) or non-mid small/strip
// learned RT addr (tier1/2).
[[nodiscard]] constexpr uint64_t PanelTraceOut332Tier(
    uint64_t bits) noexcept {
	if ((bits & kPanelOut332RelAfterComposite) != 0 &&
	    (bits & kPanelOut332RelRtAddr) != 0) {
		return 1;
	}
	if ((bits & kPanelOut332RelRtAddr) != 0) {
		return 2;
	}
	if ((bits & kPanelOut332RelRtLogoExtent) != 0) {
		return 3;
	}
	if ((bits & kPanelOut332RelRtExtent) != 0 &&
	    (bits & (kPanelOut332RelTexSize |
	             kPanelOut332RelBufferSize)) != 0) {
		return 4;
	}
	if ((bits & kPanelOut332RelRtExtent) != 0) {
		return 5;
	}
	return 0;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut332IndexBucket(
    uint32_t index_count) noexcept {
	return index_count <= 12u    ? 0
	       : index_count <= 192u ? 1
	       : index_count <= 3000u ? 2
	                              : 3;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut332Signature(
    uint64_t ps_hash, uint64_t tier, uint32_t rt_width,
    uint32_t rt_height, uint32_t index_count,
    uint64_t slot_size_hash) noexcept {
	uint64_t sig = 0xcbf29ce484222325ull;
	sig = PanelTraceOutFix332Hash(sig, ps_hash);
	sig = PanelTraceOutFix332Hash(sig, tier);
	sig = PanelTraceOutFix332Hash(sig, rt_width);
	sig = PanelTraceOutFix332Hash(sig, rt_height);
	sig = PanelTraceOutFix332Hash(
	    sig, PanelTraceOut332IndexBucket(index_count));
	sig = PanelTraceOutFix332Hash(sig, slot_size_hash);
	return sig;
}
// Coverage gate (#326): >=2 complete episodes (eval2,
// semantics unchanged from #325) AND >=2 late episodes
// (eval3 final-overflow summary landed), so early-stop
// cannot fire on eval2 counters alone.
[[nodiscard]] constexpr bool PanelTraceOut332CoverageGate(
    uint64_t complete_episodes, uint64_t total_summaries,
    uint64_t late_episodes) noexcept {
	return complete_episodes >= 2 && late_episodes >= 2 &&
	       total_summaries >=
	           complete_episodes *
	               kPanelOut332CompleteSummariesPerEpisode;
}
// Bounded sample hash + nonzero count for the candidate
// witness (hash-first; the caller bounds the read to
// kPanelOut332CandSampleBytes and names sample_bytes on
// the line, so a prefix hash is never read as whole-
// surface identity).
[[nodiscard]] constexpr uint64_t PanelTraceOut332SampleHash(
    const uint8_t* bytes, uint64_t size,
    uint64_t& nonzero_out) noexcept {
	uint64_t hash    = 0xcbf29ce484222325ull;
	uint64_t nonzero = 0;
	for (uint64_t i = 0; i < size; i++) {
		hash = PanelTraceOutFix332Hash(hash, bytes[i]);
		nonzero += bytes[i] != 0 ? 1 : 0;
	}
	nonzero_out = nonzero;
	return hash;
}
// Stratified cand RT sample geometry (#325): chunk
// count/offset for spreading kPanelOut332CandSampleChunks
// reads of kPanelOut332CandChunkBytes over the whole RT
// backing. Size <= one chunk reads once at offset 0;
// larger surfaces spread first chunk at 0 and last chunk
// ending exactly at size. Total bytes read per cand RT
// sample <= kPanelOut332CandSampleBytes (64 KiB), the
// #323 prefix budget.
[[nodiscard]] constexpr uint64_t PanelTraceOut332SampleChunkCount(
    uint64_t size) noexcept {
	if (size == 0) {
		return 0;
	}
	return size <= kPanelOut332CandChunkBytes
	           ? 1
	           : kPanelOut332CandSampleChunks;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut332SampleChunkBytes(
    uint64_t size) noexcept {
	return size < kPanelOut332CandChunkBytes
	           ? size
	           : kPanelOut332CandChunkBytes;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut332SampleChunkOffset(
    uint64_t size, uint64_t chunk) noexcept {
	const uint64_t count = PanelTraceOut332SampleChunkCount(size);
	if (count <= 1 || chunk == 0) {
		return 0;
	}
	const uint64_t span =
	    size - PanelTraceOut332SampleChunkBytes(size);
	return span * chunk / (count - 1);
}
struct PanelTraceOut332State {
	enum class Offer : uint64_t {
		Irrelevant = 0,
		Log        = 1,
		Repeat     = 2,
		Overflow   = 3,
	};
	uint64_t episode          = 0;
	uint64_t order            = 0; // in-window draw order
	uint64_t total_ep         = 0;
	uint64_t matching_ep      = 0;
	uint64_t outside_ep       = 0;
	uint64_t relevant_ep      = 0; // logging-eligible only
	uint64_t counteronly_ep   = 0; // tex/buffer/ubiq alone
	uint64_t rel_ep[kPanelOut332RelBitCount] = {};
	uint64_t logged_ep[kPanelOut332TierCount]   = {};
	uint64_t overflow_ep[kPanelOut332TierCount] = {};
	uint64_t repeat_ep        = 0;
	uint64_t size_scan_skipped_ep = 0;
	uint64_t summaries_ep     = 0;
	uint64_t total            = 0;
	uint64_t matching         = 0;
	uint64_t outside          = 0;
	uint64_t relevant         = 0;
	uint64_t counteronly      = 0;
	uint64_t logged_session   = 0;
	uint64_t overflow_session = 0;
	uint64_t repeat_session   = 0;
	uint64_t size_scan_skipped = 0;
	uint64_t total_summaries  = 0;
	uint64_t complete_episodes = 0;
	uint64_t late_episodes     = 0; // eval3 landed (#326)
	// Learned composite RT set (LRU; see header).
	uint64_t learned_addrs[kPanelOut332LearnedAddrCap]   = {};
	uint64_t learned_addr_seen[kPanelOut332LearnedAddrCap] = {};
	uint64_t learned_count    = 0;
	uint64_t learned_extents[kPanelOut332LearnedExtentCap] = {};
	uint64_t learned_extent_seen[kPanelOut332LearnedExtentCap] = {};
	uint64_t learned_extent_count = 0;
	uint64_t learned_seq      = 0; // LRU clock (teach calls)
	uint64_t learned_attempts = 0; // addr teach calls
	uint64_t learned_repeat_attempts = 0;
	uint64_t learned_distinct = 0; // first-time addrs
	uint64_t learned_evictions = 0;
	uint64_t learned_relearns = 0;
	uint64_t learned_extent_evictions = 0;
	uint64_t tombstones[kPanelOut332TombstoneCap] = {};
	uint64_t tombstone_next   = 0;
	int64_t  last_composite_frame = -1;
	uint64_t last_composite_order = 0;
	uint64_t sigs[kPanelOut332DistinctCap]      = {};
	uint64_t sig_last_ep[kPanelOut332DistinctCap] = {};
	uint64_t sig_occ[kPanelOut332DistinctCap]   = {};
	uint64_t sig_count        = 0;

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode              = ep;
		total_ep             = 0;
		matching_ep          = 0;
		outside_ep           = 0;
		relevant_ep          = 0;
		counteronly_ep       = 0;
		repeat_ep            = 0;
		size_scan_skipped_ep = 0;
		summaries_ep         = 0;
		for (uint64_t i = 0; i < kPanelOut332RelBitCount; i++) {
			rel_ep[i] = 0;
		}
		for (uint64_t i = 0; i < kPanelOut332TierCount; i++) {
			logged_ep[i]   = 0;
			overflow_ep[i] = 0;
		}
	}
	// Learn a composite RT identity from a matching-triple
	// draw (any time, in or out of window). LRU: re-teach
	// touches; inserting past cap evicts the least-
	// recently-taught entry and tombstones it so a later
	// re-teach counts as a relearn, not a distinct addr.
	void LearnRt(uint64_t addr, uint32_t width,
	             uint32_t height) noexcept {
		++learned_seq;
		if (addr != 0) {
			++learned_attempts;
			uint64_t found = kPanelOut332LearnedAddrCap;
			for (uint64_t i = 0; i < learned_count; i++) {
				if (learned_addrs[i] == addr) {
					found = i;
					break;
				}
			}
			if (found != kPanelOut332LearnedAddrCap) {
				++learned_repeat_attempts;
				learned_addr_seen[found] = learned_seq;
			} else {
				bool relearn = false;
				for (uint64_t i = 0;
				     i < kPanelOut332TombstoneCap; i++) {
					relearn = relearn ||
					          tombstones[i] == addr;
				}
				if (relearn) {
					++learned_relearns;
				} else {
					++learned_distinct;
				}
				if (learned_count <
				    kPanelOut332LearnedAddrCap) {
					learned_addrs[learned_count] = addr;
					learned_addr_seen[learned_count] =
					    learned_seq;
					++learned_count;
				} else {
					uint64_t victim = 0;
					for (uint64_t i = 1;
					     i < learned_count; i++) {
						if (learned_addr_seen[i] <
						    learned_addr_seen[victim]) {
							victim = i;
						}
					}
					tombstones[tombstone_next] =
					    learned_addrs[victim];
					tombstone_next =
					    (tombstone_next + 1) %
					    kPanelOut332TombstoneCap;
					++learned_evictions;
					learned_addrs[victim]     = addr;
					learned_addr_seen[victim] = learned_seq;
				}
			}
		}
		const uint64_t extent =
		    (static_cast<uint64_t>(width) << 32u) | height;
		uint64_t found = kPanelOut332LearnedExtentCap;
		for (uint64_t i = 0; i < learned_extent_count; i++) {
			if (learned_extents[i] == extent) {
				found = i;
				break;
			}
		}
		if (found != kPanelOut332LearnedExtentCap) {
			learned_extent_seen[found] = learned_seq;
		} else if (learned_extent_count <
		           kPanelOut332LearnedExtentCap) {
			learned_extents[learned_extent_count] = extent;
			learned_extent_seen[learned_extent_count] =
			    learned_seq;
			++learned_extent_count;
		} else {
			uint64_t victim = 0;
			for (uint64_t i = 1; i < learned_extent_count;
			     i++) {
				if (learned_extent_seen[i] <
				    learned_extent_seen[victim]) {
					victim = i;
				}
			}
			++learned_extent_evictions;
			learned_extents[victim]     = extent;
			learned_extent_seen[victim] = learned_seq;
		}
	}
	[[nodiscard]] bool RtAddrKnown(uint64_t addr) const noexcept {
		if (addr == 0) {
			return false;
		}
		for (uint64_t i = 0; i < learned_count; i++) {
			if (learned_addrs[i] == addr) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] bool RtExtentKnown(uint32_t width,
	                                 uint32_t height) const noexcept {
		const uint64_t extent =
		    (static_cast<uint64_t>(width) << 32u) | height;
		for (uint64_t i = 0; i < learned_extent_count; i++) {
			if (learned_extents[i] == extent) {
				return true;
			}
		}
		return false;
	}
	// Addr-test completeness: true iff no addr was ever
	// evicted, i.e. every addr a matching draw ever
	// taught is still in the set.
	[[nodiscard]] bool LearnedComplete() const noexcept {
		return learned_evictions == 0;
	}
	uint64_t NoteMatching(uint64_t ep, int64_t frame) noexcept {
		Begin(ep);
		++total_ep;
		++matching_ep;
		++total;
		++matching;
		last_composite_frame = frame;
		last_composite_order = ++order;
		return order;
	}
	uint64_t NoteOutside(uint64_t ep) noexcept {
		Begin(ep);
		++total_ep;
		++outside_ep;
		++total;
		++outside;
		return ++order;
	}
	void NoteSizeScanSkipped(uint64_t ep) noexcept {
		Begin(ep);
		++size_scan_skipped_ep;
		++size_scan_skipped;
	}
	// Counter-only relevance (tex/buffer/ubiquitous size
	// alone, scene-RT bit alone, mid-RT bit alone): bits
	// counted for comparability (rel_tex/rel_buffer/
	// rel_scene/rel_mid), never logged, no signature slot
	// consumed -- flood lane.
	void NoteCounterOnly(uint64_t ep, uint64_t bits) noexcept {
		Begin(ep);
		++counteronly_ep;
		++counteronly;
		for (uint64_t i = 0; i < kPanelOut332RelBitCount; i++) {
			if ((bits & (1ull << i)) != 0) {
				++rel_ep[i];
			}
		}
	}
	[[nodiscard]] bool AfterComposite(int64_t frame,
	                                  uint64_t draw_order) const noexcept {
		return last_composite_order != 0 &&
		       frame == last_composite_frame &&
		       draw_order > last_composite_order;
	}
	Offer OfferRelevant(uint64_t ep, uint64_t bits, uint64_t tier,
	                    uint64_t sig, uint64_t& occ_out) noexcept {
		Begin(ep);
		occ_out = 0;
		if (tier == 0 || tier > kPanelOut332TierCount) {
			return Offer::Irrelevant;
		}
		++relevant_ep;
		++relevant;
		for (uint64_t i = 0; i < kPanelOut332RelBitCount; i++) {
			if ((bits & (1ull << i)) != 0) {
				++rel_ep[i];
			}
		}
		uint64_t found = kPanelOut332DistinctCap;
		for (uint64_t i = 0; i < sig_count; i++) {
			if (sigs[i] == sig) {
				found = i;
				break;
			}
		}
		if (found != kPanelOut332DistinctCap) {
			occ_out = ++sig_occ[found];
			if (sig_last_ep[found] == ep) {
				++repeat_ep;
				++repeat_session;
				return Offer::Repeat;
			}
			if (logged_ep[tier - 1] >=
			        kPanelOut332TierCap[tier - 1] ||
			    logged_session >= kPanelOut332LogCapSession) {
				++overflow_ep[tier - 1];
				++overflow_session;
				return Offer::Overflow;
			}
			sig_last_ep[found] = ep;
			++logged_ep[tier - 1];
			++logged_session;
			return Offer::Log;
		}
		if (logged_ep[tier - 1] >= kPanelOut332TierCap[tier - 1] ||
		    logged_session >= kPanelOut332LogCapSession ||
		    sig_count >= kPanelOut332DistinctCap) {
			++overflow_ep[tier - 1];
			++overflow_session;
			return Offer::Overflow;
		}
		sigs[sig_count]        = sig;
		sig_last_ep[sig_count] = ep;
		sig_occ[sig_count]     = 1;
		++sig_count;
		occ_out = 1;
		++logged_ep[tier - 1];
		++logged_session;
		return Offer::Log;
	}
	// Burst summary due? Evals 0/1/2 at 0/600/1800 ms as
	// #325 (complete_episodes at eval2, unchanged), eval3
	// late final-overflow summary at 9000 ms (#326,
	// late_episodes). Matching draws carry this path.
	[[nodiscard]] int64_t WantSummary(uint64_t ep,
	                                  int64_t ms_since_accept) noexcept {
		if (ep == 0 || ms_since_accept < 0 ||
		    total_summaries >= kPanelOut332SummaryCapSession) {
			return -1;
		}
		Begin(ep);
		if (ms_since_accept > kPanelOut332WindowMs) {
			summaries_ep = kPanelOut332SummaryCapPerEpisode;
			return -1;
		}
		if (summaries_ep >= kPanelOut332SummaryCapPerEpisode ||
		    ms_since_accept <
		        kPanelOut332SummaryOffsetMs[summaries_ep]) {
			return -1;
		}
		const int64_t eval_index =
		    static_cast<int64_t>(summaries_ep);
		++summaries_ep;
		++total_summaries;
		if (eval_index ==
		        static_cast<int64_t>(
		            kPanelOut332CompleteSummariesPerEpisode) -
		            1 &&
		    matching_ep > 0 && outside_ep > 0) {
			++complete_episodes;
		}
		if (eval_index ==
		        static_cast<int64_t>(
		            kPanelOut332SummaryCapPerEpisode) -
		            1 &&
		    matching_ep > 0 && outside_ep > 0) {
			++late_episodes;
		}
		return eval_index;
	}
	// Late eval3 from an outside draw (#326): only when
	// evals 0-2 already landed this episode and the
	// 9000..10000 ms window is reached, so final lane
	// overflow is summarized even if matching draws stop.
	// Never starts an episode's summaries (ep must be the
	// current one; Begin would reset the counters).
	[[nodiscard]] int64_t WantLateSummary(
	    uint64_t ep, int64_t ms_since_accept) noexcept {
		if (ep == 0 || ep != episode ||
		    summaries_ep !=
		        kPanelOut332SummaryCapPerEpisode - 1 ||
		    ms_since_accept <
		        kPanelOut332SummaryOffsetMs[
		            kPanelOut332SummaryCapPerEpisode - 1] ||
		    ms_since_accept > kPanelOut332WindowMs) {
			return -1;
		}
		return WantSummary(ep, ms_since_accept);
	}
};
// Candidate-witness state: occ per pshash (small fixed
// table; a 17th distinct candidate pshash still counts
// occ in the overflow bucket), SPLIT episode/session
// caps (named reserved vs generic tier1, #325), and
// the one pending after-sample slot.
struct PanelTraceOut332CandState {
	static constexpr uint64_t kPshashCap = 16;
	uint64_t episode       = 0;
	uint64_t logged_ep     = 0;
	uint64_t logged_session = 0;
	uint64_t overflow_ep   = 0;
	uint64_t overflow_session = 0;
	uint64_t logged_named_ep       = 0;
	uint64_t logged_named_session  = 0;
	uint64_t overflow_named_ep     = 0;
	uint64_t overflow_named_session = 0;
	uint64_t logged_tier1_ep       = 0;
	uint64_t logged_tier1_session  = 0;
	uint64_t overflow_tier1_ep     = 0;
	uint64_t overflow_tier1_session = 0;
	uint64_t seen_ep       = 0; // candidate draws in-window
	uint64_t seen_session  = 0;
	uint64_t pshashes[kPshashCap] = {};
	uint64_t pshash_occ[kPshashCap] = {};
	uint64_t pshash_count  = 0;
	uint64_t other_occ     = 0;
	// Pending after-sample (armed by a cand line, taken
	// at the next in-window draw).
	bool     pending       = false;
	uint64_t pending_episode = 0;
	uint64_t pending_pshash = 0;
	uint64_t pending_order = 0;
	uint64_t pending_rt_addr = 0;
	uint64_t pending_rt_size = 0;
	uint64_t pending_before_hash = 0;
	uint64_t pending_before_nonzero = 0;
	bool     pending_before_ok = false;

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode           = ep;
		logged_ep         = 0;
		overflow_ep       = 0;
		seen_ep           = 0;
		logged_named_ep   = 0;
		overflow_named_ep = 0;
		logged_tier1_ep   = 0;
		overflow_tier1_ep = 0;
	}
	// True = emit a cand line for this draw. occ_out is
	// the per-pshash occurrence count including this
	// draw (capped draws still advance occ).
	bool Want(uint64_t ep, uint64_t ps_hash, uint64_t tier,
	          uint64_t& occ_out) noexcept {
		occ_out = 0;
		if (!PanelTraceOut332IsCandidate(ps_hash, tier)) {
			return false;
		}
		Begin(ep);
		++seen_ep;
		++seen_session;
		uint64_t found = kPshashCap;
		for (uint64_t i = 0; i < pshash_count; i++) {
			if (pshashes[i] == ps_hash) {
				found = i;
				break;
			}
		}
		if (found != kPshashCap) {
			occ_out = ++pshash_occ[found];
		} else if (pshash_count < kPshashCap) {
			pshashes[pshash_count]   = ps_hash;
			pshash_occ[pshash_count] = 1;
			++pshash_count;
			occ_out = 1;
		} else {
			occ_out = ++other_occ;
		}
		const bool named =
		    PanelTraceOut332IsNamedCandidate(ps_hash);
		uint64_t& class_logged_ep = named ? logged_named_ep
		                                  : logged_tier1_ep;
		uint64_t& class_logged_session =
		    named ? logged_named_session
		          : logged_tier1_session;
		uint64_t& class_overflow_ep =
		    named ? overflow_named_ep : overflow_tier1_ep;
		uint64_t& class_overflow_session =
		    named ? overflow_named_session
		          : overflow_tier1_session;
		const uint64_t class_cap_ep =
		    named ? kPanelOut332CandNamedCapPerEpisode
		          : kPanelOut332CandTier1CapPerEpisode;
		const uint64_t class_cap_session =
		    named ? kPanelOut332CandNamedCapSession
		          : kPanelOut332CandTier1CapSession;
		if (class_logged_ep >= class_cap_ep ||
		    class_logged_session >= class_cap_session) {
			++overflow_ep;
			++overflow_session;
			++class_overflow_ep;
			++class_overflow_session;
			return false;
		}
		++logged_ep;
		++logged_session;
		++class_logged_ep;
		++class_logged_session;
		return true;
	}
	void ArmPending(uint64_t ep, uint64_t ps_hash,
	                uint64_t draw_order, uint64_t rt_addr,
	                uint64_t rt_size, uint64_t before_hash,
	                uint64_t before_nonzero,
	                bool before_ok) noexcept {
		pending                = true;
		pending_episode        = ep;
		pending_pshash         = ps_hash;
		pending_order          = draw_order;
		pending_rt_addr        = rt_addr;
		pending_rt_size        = rt_size;
		pending_before_hash    = before_hash;
		pending_before_nonzero = before_nonzero;
		pending_before_ok      = before_ok;
	}
};

// Exact-extent scene/mid discriminator (#327 outfix348):
// #326 verdict branch 2 in substance (3 complete + 3 late
// episodes, gate=1, learned_complete=1, zero lane overflow
// at eval3, writer lists complete with only the known set,
// boards 190 defective / 0 clean, #247 daily). Logo compose
// is therefore via a known candidate's GPU-side content,
// scene-RT-only (H8, 1281x720), 684x384-only (H9),
// large-draw size-scan-skipped shapes (H4), or upstream
// compute/copy/bypass paths. #327 keeps every #326 lane as
// control and adds, episode-window and counter-first:
// (1) exact-extent writer sampling for 1281x720 (scene
// lane) and 684x384 (mid lane) at the same draw hook,
// offers per color target regardless of learned status,
// partition accounting, distinct-signature registry with
// exact overflow_distinct, hard log caps, logo-plausible
// cand witness with own pending slot per lane;
// (2) cache-side exact-extent copy/clear/materialize/
// upload/refresh/storage/gpu-mark census in
// textureCache.cpp (1281x720 was outside the panel family,
// so scene copy/clear was invisible);
// (3) CopyDepthToColor + ResolveColorTargets bypass
// counters (neither reaches the outside census).
// Compute dispatch has NO hook in these 3 files: #327
// cannot acquit guest compute dispatch (storage_bind /
// gpu_mark silence is not compute acquittal), and guest
// blits bypassing TextureCache::CopyImage are likewise
// uncovered. Pure state here, fixture-extractable verbatim.
// Log-only; PanelTraceProbe bit 61 gates it,
// KYTY_PANELTRACE=0 kills it.
inline constexpr uint64_t kPanelOut332LaneCount        = 2; // 0 scene, 1 mid
inline constexpr uint64_t kPanelOut332LaneLogCapSmall  = 112;
inline constexpr uint64_t kPanelOut332LaneLogCapLarge  = 16;
inline constexpr uint64_t kPanelOut332LaneLogCapEpisode =
    kPanelOut332LaneLogCapSmall + kPanelOut332LaneLogCapLarge;
inline constexpr uint64_t kPanelOut332LaneLogCapSession = 512;
inline constexpr uint64_t kPanelOut332LaneDistinctCap   = 1024;
inline constexpr uint64_t kPanelOut332LaneTableSize     = 2048;
inline constexpr uint64_t kPanelOut332LaneAddrCap       = 64;
inline constexpr uint64_t kPanelOut332LaneCandCapEpisode = 8;
inline constexpr uint64_t kPanelOut332LaneCandCapSession = 32;
inline constexpr uint64_t kPanelOut332CacheLogCapEpisode = 32;
inline constexpr uint64_t kPanelOut332CacheLogCapSession = 128;
inline constexpr uint64_t kPanelOut332CacheDistinctCap   = 512;
inline constexpr uint64_t kPanelOut332CacheTableSize     = 1024;
inline constexpr uint64_t kPanelOut332BypassLogCapEpisode = 16;
inline constexpr uint64_t kPanelOut332BypassLogCapSession = 64;
inline constexpr uint64_t kPanelOut332NearCap            = 32;
// Worst new lines, cap arithmetic only (offer-rate
// independent): control 224/episode 992/session plus
// scene+mid sampled 128+128, sampled cand+candafter 32,
// cache census 64, bypass 16 = 592/episode; session
// 992 + 512+512 + 128 + 256 + 64 = 2464, under the
// 5000/6-min gate even if every cap is spent in one
// 6-minute window.
inline constexpr uint64_t kPanelOut332ControlWorstLines =
    kPanelOut332LogCapSession + kPanelOut332SummaryCapSession +
    2 * kPanelOut332CandCapSession;
inline constexpr uint64_t kPanelOut332ControlWorstLinesPerEpisode =
    kPanelOut332LogCapPerEpisode +
    kPanelOut332SummaryCapPerEpisode +
    2 * kPanelOut332CandCapPerEpisode;
inline constexpr uint64_t kPanelOut332WorstLines =
    kPanelOut332ControlWorstLines +
    kPanelOut332LaneCount * kPanelOut332LaneLogCapSession +
    kPanelOut332LaneCount * 2 * kPanelOut332LaneCandCapSession +
    kPanelOut332LaneCount * kPanelOut332CacheLogCapSession +
    kPanelOut332BypassLogCapSession;
inline constexpr uint64_t kPanelOut332WorstLinesPerEpisode =
    kPanelOut332ControlWorstLinesPerEpisode +
    kPanelOut332LaneCount * kPanelOut332LaneLogCapEpisode +
    kPanelOut332LaneCount * 2 * kPanelOut332LaneCandCapEpisode +
    kPanelOut332LaneCount * kPanelOut332CacheLogCapEpisode +
    kPanelOut332BypassLogCapEpisode;
// Exact lane extents. -1 = neither lane.
[[nodiscard]] constexpr int64_t PanelTraceOut332LaneOf(
    uint32_t width, uint32_t height) noexcept {
	if (width == 1281u && height == 720u) {
		return 0;
	}
	if (width == 684u && height == 384u) {
		return 1;
	}
	return -1;
}
[[nodiscard]] constexpr bool PanelTraceOut332SceneExtent(
    uint32_t width, uint32_t height) noexcept {
	return width == 1281u && height == 720u;
}
// Partition classes: every exact-extent offer lands in
// exactly one; classes sum to offers (fixture-asserted).
inline constexpr uint64_t kPanelOut332PartMatching   = 0;
inline constexpr uint64_t kPanelOut332PartLarge      = 1;
inline constexpr uint64_t kPanelOut332PartSmallAfter = 2;
inline constexpr uint64_t kPanelOut332PartSmallOther = 3;
inline constexpr uint64_t kPanelOut332PartCount      = 4;
[[nodiscard]] constexpr uint64_t PanelTraceOut332Partition(
    bool matching, uint32_t index_count,
    bool after_composite) noexcept {
	if (matching) {
		return kPanelOut332PartMatching;
	}
	if (index_count > 3000u) {
		return kPanelOut332PartLarge;
	}
	return after_composite ? kPanelOut332PartSmallAfter
	                       : kPanelOut332PartSmallOther;
}
// Learned class per offer (snapshot before LearnRt on
// matching draws): 0 addr known, 1 extent only, 2 unlearned.
[[nodiscard]] constexpr uint64_t PanelTraceOut332LearnedClass(
    bool addr_known, bool extent_known) noexcept {
	return addr_known ? 0 : extent_known ? 1 : 2;
}
// Tex class: 0 board_tex, 1 known, 2 other, 3 none bound,
// 4 not_scanned_large. Desc class: 0 known, 1 ubiquitous
// only, 2 none, 3 not_scanned.
inline constexpr uint64_t kPanelOut332TexBoard   = 0;
inline constexpr uint64_t kPanelOut332TexKnown   = 1;
inline constexpr uint64_t kPanelOut332TexOther   = 2;
inline constexpr uint64_t kPanelOut332TexNone    = 3;
inline constexpr uint64_t kPanelOut332TexNotScan = 4;
inline constexpr uint64_t kPanelOut332DescKnown  = 0;
inline constexpr uint64_t kPanelOut332DescUbiq   = 1;
inline constexpr uint64_t kPanelOut332DescNone   = 2;
inline constexpr uint64_t kPanelOut332DescNotScan = 3;
// Viewport class vs lane extent: 0 full, 1 subrect,
// 2 degenerate. Origin/size in guest pixels.
[[nodiscard]] constexpr uint64_t PanelTraceOut332ViewportClass(
    float x0, float y0, float width, float height,
    uint32_t lane_width, uint32_t lane_height) noexcept {
	if (!(width > 0.0f) || !(height > 0.0f)) {
		return 2;
	}
	const float lw = static_cast<float>(lane_width);
	const float lh = static_cast<float>(lane_height);
	const bool  full = x0 <= 1.0f && y0 <= 1.0f &&
	                  x0 + width >= lw - 1.0f &&
	                  y0 + height >= lh - 1.0f;
	return full ? 0 : 1;
}
// Scissor class: 0 covers the whole lane, 1 subrect.
[[nodiscard]] constexpr uint64_t PanelTraceOut332ScissorClass(
    int32_t left, int32_t top, int32_t right, int32_t bottom,
    uint32_t lane_width, uint32_t lane_height) noexcept {
	const bool full =
	    left <= 0 && top <= 0 &&
	    right >= static_cast<int32_t>(lane_width) &&
	    bottom >= static_cast<int32_t>(lane_height);
	return full ? 0 : 1;
}
// Writer signature: identity, not occurrence context.
// Addr, order-delta, phase and ms are excluded (per-entry
// counters carry them), so repeats aggregate instead of
// multiplying distinct count (the #325 failure shape).
[[nodiscard]] constexpr uint64_t PanelTraceOut332Signature(
    uint64_t lane, uint64_t ps_hash, uint64_t vs_hash,
    uint32_t index_count, uint32_t instance_count,
    bool blend_enable, uint64_t viewport_class,
    uint64_t scissor_class, uint64_t tex_class,
    uint64_t desc_class, uint64_t learned_class,
    uint32_t guest_format, uint32_t target_slot) noexcept {
	uint64_t sig = 0xcbf29ce484222325ull;
	sig = PanelTraceOutFix332Hash(sig, lane + 0x3270ull);
	sig = PanelTraceOutFix332Hash(sig, ps_hash);
	sig = PanelTraceOutFix332Hash(sig, vs_hash);
	sig = PanelTraceOutFix332Hash(
	    sig, PanelTraceOut332IndexBucket(index_count));
	sig = PanelTraceOutFix332Hash(sig, instance_count > 1 ? 1 : 0);
	sig = PanelTraceOutFix332Hash(sig, blend_enable ? 1 : 0);
	sig = PanelTraceOutFix332Hash(sig, viewport_class);
	sig = PanelTraceOutFix332Hash(sig, scissor_class);
	sig = PanelTraceOutFix332Hash(sig, tex_class);
	sig = PanelTraceOutFix332Hash(sig, desc_class);
	sig = PanelTraceOutFix332Hash(sig, learned_class);
	sig = PanelTraceOutFix332Hash(sig, guest_format);
	sig = PanelTraceOutFix332Hash(sig, target_slot);
	return sig;
}
// Logo-plausible sampled-cand predicate: small outside
// writer that runs after composite, binds known/board
// tex, or writes a subrect. Matching (the composite
// itself) and large draws are never plausible here.
[[nodiscard]] constexpr bool PanelTraceOut332Plausible(
    uint64_t partition, bool known_tex, bool board_tex,
    uint64_t viewport_class, uint64_t scissor_class) noexcept {
	if (partition != kPanelOut332PartSmallAfter &&
	    partition != kPanelOut332PartSmallOther) {
		return false;
	}
	return partition == kPanelOut332PartSmallAfter ||
	       known_tex || board_tex || viewport_class == 1 ||
	       scissor_class == 1;
}
// Distinct-signature registry: fixed open-addressing hash
// table (deterministic probe sequence), distinct cap
// below table size so probing always terminates. Counts
// distinct signatures exactly even when log lines are
// capped; overflow_distinct_ep is the exact count of
// distinct signatures first seen this episode beyond the
// log caps (while the registry is not full). Registry
// full = distinct is a lower bound, lane incomplete,
// never acquitted.
template <uint64_t DistinctCap, uint64_t TableSize>
struct PanelTraceOut332Registry {
	static_assert(DistinctCap < TableSize);
	enum class Offer : uint64_t {
		Repeat           = 0,
		Log              = 1,
		OverflowDistinct = 2,
		RegistryFull     = 3,
	};
	struct Entry {
		uint64_t sig              = 0;
		uint64_t occ_ep           = 0;
		uint64_t after_ep         = 0;
		uint64_t matching_ep      = 0;
		uint64_t first_order      = 0;
		int64_t  first_ms         = -1;
		int64_t  min_delta_after  = -1;
		uint64_t seen_ep          = 0;
		uint64_t logged_ep        = 0;
		bool     used             = false;
	};
	Entry    entries[TableSize] = {};
	uint64_t distinct           = 0;
	uint64_t episode            = 0;
	uint64_t logged_ep          = 0;
	uint64_t logged_small_ep    = 0;
	uint64_t logged_large_ep    = 0;
	uint64_t logged_session     = 0;
	uint64_t overflow_distinct_ep      = 0;
	uint64_t overflow_distinct_session = 0;
	uint64_t full_offers_ep     = 0;
	uint64_t full_offers_session = 0;
	bool     registry_full      = false;

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode                = ep;
		logged_ep              = 0;
		logged_small_ep        = 0;
		logged_large_ep        = 0;
		overflow_distinct_ep   = 0;
		full_offers_ep         = 0;
		for (uint64_t i = 0; i < TableSize; i++) {
			entries[i].occ_ep          = 0;
			entries[i].after_ep        = 0;
			entries[i].matching_ep     = 0;
			entries[i].min_delta_after = -1;
		}
	}
	// occ_out = this signature's occurrences this episode
	// including this offer (0 when registry-full refused).
	Offer OfferSig(uint64_t ep, uint64_t sig, bool large,
	               bool after, bool matching, uint64_t order,
	               int64_t ms, int64_t order_delta,
	               uint64_t cap_episode, uint64_t cap_small,
	               uint64_t cap_large, uint64_t cap_session,
	               uint64_t& occ_out) noexcept {
		Begin(ep);
		occ_out          = 0;
		uint64_t slot    = sig % TableSize;
		for (uint64_t probe = 0; probe < TableSize; probe++) {
			Entry& entry = entries[slot];
			if (!entry.used) {
				if (distinct >= DistinctCap) {
					registry_full = true;
					++full_offers_ep;
					++full_offers_session;
					return Offer::RegistryFull;
				}
				entry.used        = true;
				entry.sig         = sig;
				entry.first_order = order;
				entry.first_ms    = ms;
				++distinct;
			}
			if (entry.sig == sig) {
				occ_out = ++entry.occ_ep;
				if (after) {
					++entry.after_ep;
					if (order_delta >= 0 &&
					    (entry.min_delta_after < 0 ||
					     order_delta <
					         entry.min_delta_after)) {
						entry.min_delta_after =
						    order_delta;
					}
				}
				if (matching) {
					++entry.matching_ep;
				}
				if (entry.seen_ep == ep) {
					return Offer::Repeat;
				}
				entry.seen_ep = ep;
				const bool room =
				    logged_ep < cap_episode &&
				    logged_session < cap_session &&
				    (large ? logged_large_ep < cap_large
				           : logged_small_ep < cap_small);
				if (!room) {
					++overflow_distinct_ep;
					++overflow_distinct_session;
					return Offer::OverflowDistinct;
				}
				entry.logged_ep = ep;
				++logged_ep;
				++logged_session;
				if (large) {
					++logged_large_ep;
				} else {
					++logged_small_ep;
				}
				return Offer::Log;
			}
			slot = (slot + 1) % TableSize;
		}
		registry_full = true;
		++full_offers_ep;
		++full_offers_session;
		return Offer::RegistryFull;
	}
};
// One exact-extent lane (scene or mid): partition +
// sub-counters + registry + addr registry + sampled cand
// caps/pending. Offers counted regardless of learned
// status; signature excludes addr, so distinct_addr
// bounds the aggregation across RTs.
struct PanelTraceOut332LaneState {
	uint64_t episode   = 0;
	uint64_t offers_ep = 0;
	uint64_t offers_session = 0;
	uint64_t partition_ep[kPanelOut332PartCount] = {};
	uint64_t blend_on_ep       = 0;
	uint64_t vp_full_ep        = 0;
	uint64_t vp_subrect_ep     = 0;
	uint64_t scissor_subrect_ep = 0;
	uint64_t known_tex_ep      = 0;
	uint64_t board_tex_ep      = 0;
	uint64_t known_desc_ep     = 0;
	uint64_t unlearned_ep      = 0;
	uint64_t addrs[kPanelOut332LaneAddrCap] = {};
	uint64_t addr_count        = 0;
	bool     addr_overflow_ep  = false;
	uint64_t cand_logged_ep    = 0;
	uint64_t cand_logged_session = 0;
	uint64_t cand_overflow_ep  = 0;
	uint64_t cand_seen_ep      = 0;
	PanelTraceOut332Registry<kPanelOut332LaneDistinctCap,
	                         kPanelOut332LaneTableSize>
	    registry;
	// Sampled-cand pending after-sample (own slot per
	// lane; never shared with the #326 cand pending).
	bool     pending             = false;
	uint64_t pending_episode     = 0;
	uint64_t pending_pshash      = 0;
	uint64_t pending_order       = 0;
	uint64_t pending_rt_addr     = 0;
	uint64_t pending_rt_size     = 0;
	uint64_t pending_before_hash = 0;
	uint64_t pending_before_nonzero = 0;
	bool     pending_before_ok   = false;

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode            = ep;
		offers_ep          = 0;
		blend_on_ep        = 0;
		vp_full_ep         = 0;
		vp_subrect_ep      = 0;
		scissor_subrect_ep = 0;
		known_tex_ep       = 0;
		board_tex_ep       = 0;
		known_desc_ep      = 0;
		unlearned_ep       = 0;
		addr_count         = 0;
		addr_overflow_ep   = false;
		cand_logged_ep     = 0;
		cand_overflow_ep   = 0;
		cand_seen_ep       = 0;
		for (uint64_t i = 0; i < kPanelOut332PartCount; i++) {
			partition_ep[i] = 0;
		}
		registry.Begin(ep);
	}
	uint64_t PartitionSum() const noexcept {
		uint64_t sum = 0;
		for (uint64_t i = 0; i < kPanelOut332PartCount; i++) {
			sum += partition_ep[i];
		}
		return sum;
	}
	// Count one offer; returns the registry decision.
	PanelTraceOut332Registry<kPanelOut332LaneDistinctCap,
	                         kPanelOut332LaneTableSize>::Offer
	Offer(uint64_t ep, uint64_t partition, uint64_t sig,
	      uint64_t rt_addr, bool blend_enable,
	      uint64_t viewport_class, uint64_t scissor_class,
	      bool known_tex, bool board_tex, bool known_desc,
	      uint64_t learned_class, uint64_t order, int64_t ms,
	      int64_t order_delta, uint64_t& occ_out) noexcept {
		Begin(ep);
		++offers_ep;
		++offers_session;
		++partition_ep[partition];
		if (blend_enable) {
			++blend_on_ep;
		}
		if (viewport_class == 0) {
			++vp_full_ep;
		} else if (viewport_class == 1) {
			++vp_subrect_ep;
		}
		if (scissor_class == 1) {
			++scissor_subrect_ep;
		}
		if (known_tex) {
			++known_tex_ep;
		}
		if (board_tex) {
			++board_tex_ep;
		}
		if (known_desc) {
			++known_desc_ep;
		}
		if (learned_class == 2) {
			++unlearned_ep;
		}
		if (rt_addr != 0) {
			bool found = false;
			for (uint64_t i = 0; i < addr_count; i++) {
				found = found || addrs[i] == rt_addr;
			}
			if (!found) {
				if (addr_count < kPanelOut332LaneAddrCap) {
					addrs[addr_count++] = rt_addr;
				} else {
					addr_overflow_ep = true;
				}
			}
		}
		return registry.OfferSig(
		    ep, sig, partition == kPanelOut332PartLarge,
		    partition == kPanelOut332PartSmallAfter,
		    partition == kPanelOut332PartMatching, order, ms,
		    order_delta, kPanelOut332LaneLogCapEpisode,
		    kPanelOut332LaneLogCapSmall,
		    kPanelOut332LaneLogCapLarge,
		    kPanelOut332LaneLogCapSession, occ_out);
	}
	bool WantCand(uint64_t ep, bool plausible) noexcept {
		if (!plausible) {
			return false;
		}
		Begin(ep);
		++cand_seen_ep;
		if (cand_logged_ep >= kPanelOut332LaneCandCapEpisode ||
		    cand_logged_session >=
		        kPanelOut332LaneCandCapSession) {
			++cand_overflow_ep;
			return false;
		}
		++cand_logged_ep;
		++cand_logged_session;
		return true;
	}
	void ArmPending(uint64_t ep, uint64_t ps_hash,
	                uint64_t draw_order, uint64_t rt_addr,
	                uint64_t rt_size, uint64_t before_hash,
	                uint64_t before_nonzero,
	                bool before_ok) noexcept {
		pending                = true;
		pending_episode        = ep;
		pending_pshash         = ps_hash;
		pending_order          = draw_order;
		pending_rt_addr        = rt_addr;
		pending_rt_size        = rt_size;
		pending_before_hash    = before_hash;
		pending_before_nonzero = before_nonzero;
		pending_before_ok      = before_ok;
	}
};
// Near-extent histogram: learned non-small/strip extents
// other than exact scene (e.g. a 1708x960-class main RT)
// stay counter-only as in #326, but distinct extents are
// measured (cap 32 + overflow), never silent.
struct PanelTraceOut332NearState {
	uint64_t episode    = 0;
	uint64_t offers_ep  = 0;
	uint64_t extents[kPanelOut332NearCap]    = {};
	uint64_t counts_ep[kPanelOut332NearCap]  = {};
	uint64_t distinct   = 0;
	uint64_t overflow_ep = 0;

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode     = ep;
		offers_ep   = 0;
		overflow_ep = 0;
		for (uint64_t i = 0; i < distinct; i++) {
			counts_ep[i] = 0;
		}
	}
	void Offer(uint64_t ep, uint32_t width,
	           uint32_t height) noexcept {
		Begin(ep);
		++offers_ep;
		const uint64_t extent =
		    (static_cast<uint64_t>(width) << 32u) | height;
		for (uint64_t i = 0; i < distinct; i++) {
			if (extents[i] == extent) {
				++counts_ep[i];
				return;
			}
		}
		if (distinct < kPanelOut332NearCap) {
			extents[distinct]   = extent;
			counts_ep[distinct] = 1;
			++distinct;
		} else {
			++overflow_ep;
		}
	}
};
// Cache-side exact-extent census ops. copy_in = exact dst,
// copy_out = exact src (CopyImage); copy_mip likewise by
// dst/src; the rest are single-image ops on the exact
// image. initialize counted beside upload/refresh.
inline constexpr uint64_t kPanelOut332CacheCopyIn    = 0;
inline constexpr uint64_t kPanelOut332CacheCopyOut   = 1;
inline constexpr uint64_t kPanelOut332CacheCopyMip   = 2;
inline constexpr uint64_t kPanelOut332CacheClear     = 3;
inline constexpr uint64_t kPanelOut332CacheMaterialize = 4;
inline constexpr uint64_t kPanelOut332CacheUpload    = 5;
inline constexpr uint64_t kPanelOut332CacheRefresh   = 6;
inline constexpr uint64_t kPanelOut332CacheStorage   = 7;
inline constexpr uint64_t kPanelOut332CacheGpuMark   = 8;
inline constexpr uint64_t kPanelOut332CacheInitialize = 9;
inline constexpr uint64_t kPanelOut332CacheOpCount   = 10;
// Cache event signature: op, direction (0 in/single,
// 1 out), src/dst extent+formats, mip/layer, clear-zero
// class, path/aux. Addr excluded, recorded on the line.
[[nodiscard]] constexpr uint64_t PanelTraceOut332CacheSignature(
    uint64_t lane, uint64_t op, uint64_t direction,
    uint32_t src_width, uint32_t src_height,
    uint32_t src_guest_format, uint32_t src_pixel_format,
    uint32_t dst_width, uint32_t dst_height,
    uint32_t dst_guest_format, uint32_t dst_pixel_format,
    uint32_t mip, uint32_t layer, uint64_t clear_class,
    uint64_t path) noexcept {
	uint64_t sig = 0xcbf29ce484222325ull;
	sig = PanelTraceOutFix332Hash(sig, lane + 0x3271ull);
	sig = PanelTraceOutFix332Hash(sig, op);
	sig = PanelTraceOutFix332Hash(sig, direction);
	sig = PanelTraceOutFix332Hash(sig, src_width);
	sig = PanelTraceOutFix332Hash(sig, src_height);
	sig = PanelTraceOutFix332Hash(sig, src_guest_format);
	sig = PanelTraceOutFix332Hash(sig, src_pixel_format);
	sig = PanelTraceOutFix332Hash(sig, dst_width);
	sig = PanelTraceOutFix332Hash(sig, dst_height);
	sig = PanelTraceOutFix332Hash(sig, dst_guest_format);
	sig = PanelTraceOutFix332Hash(sig, dst_pixel_format);
	sig = PanelTraceOutFix332Hash(sig, mip);
	sig = PanelTraceOutFix332Hash(sig, layer);
	sig = PanelTraceOutFix332Hash(sig, clear_class);
	sig = PanelTraceOutFix332Hash(sig, path);
	return sig;
}
struct PanelTraceOut332CacheState {
	uint64_t episode = 0;
	uint64_t counts_ep[kPanelOut332LaneCount]
	                  [kPanelOut332CacheOpCount] = {};
	uint64_t counts_session[kPanelOut332LaneCount]
	                       [kPanelOut332CacheOpCount] = {};
	PanelTraceOut332Registry<kPanelOut332CacheDistinctCap,
	                         kPanelOut332CacheTableSize>
	    registries[kPanelOut332LaneCount];

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode = ep;
		for (uint64_t lane = 0; lane < kPanelOut332LaneCount;
		     lane++) {
			for (uint64_t op = 0;
			     op < kPanelOut332CacheOpCount; op++) {
				counts_ep[lane][op] = 0;
			}
			registries[lane].Begin(ep);
		}
	}
	PanelTraceOut332Registry<kPanelOut332CacheDistinctCap,
	                         kPanelOut332CacheTableSize>::Offer
	Offer(uint64_t ep, uint64_t lane, uint64_t op, uint64_t sig,
	      uint64_t& occ_out) noexcept {
		Begin(ep);
		++counts_ep[lane][op];
		++counts_session[lane][op];
		return registries[lane].OfferSig(
		    ep, sig, false, false, false, 0, -1, -1,
		    kPanelOut332CacheLogCapEpisode,
		    kPanelOut332CacheLogCapEpisode, 0,
		    kPanelOut332CacheLogCapSession, occ_out);
	}
};
// Shared cache counters for the draw-TU outsummary: the
// cache TU publishes under its census mutex, the draw TU
// snapshots. Episode tag guards stale counts: a summary
// whose episode differs from the tag prints cache_ep as
// the tag and zero counts, never the previous episode's.
inline std::atomic<uint64_t> g_panel_out332_cache_episode {0};
inline std::atomic<uint64_t>
    g_panel_out332_cache_ep[kPanelOut332LaneCount]
                           [kPanelOut332CacheOpCount] {};
inline std::atomic<uint64_t>
    g_panel_out332_cache_session[kPanelOut332LaneCount]
                                [kPanelOut332CacheOpCount] {};
inline std::atomic<uint64_t>
    g_panel_out332_cache_logged_ep[kPanelOut332LaneCount] {};
inline std::atomic<uint64_t>
    g_panel_out332_cache_overflow_ep[kPanelOut332LaneCount] {};
inline std::atomic<uint64_t>
    g_panel_out332_cache_full[kPanelOut332LaneCount] {};
inline void PanelTraceOut332PublishCache(
    const PanelTraceOut332CacheState& state) noexcept {
	for (uint64_t lane = 0; lane < kPanelOut332LaneCount;
	     lane++) {
		for (uint64_t op = 0; op < kPanelOut332CacheOpCount;
		     op++) {
			g_panel_out332_cache_ep[lane][op].store(
			    state.counts_ep[lane][op],
			    std::memory_order_relaxed);
			g_panel_out332_cache_session[lane][op].store(
			    state.counts_session[lane][op],
			    std::memory_order_relaxed);
		}
		g_panel_out332_cache_logged_ep[lane].store(
		    state.registries[lane].logged_ep,
		    std::memory_order_relaxed);
		g_panel_out332_cache_overflow_ep[lane].store(
		    state.registries[lane].overflow_distinct_ep,
		    std::memory_order_relaxed);
		g_panel_out332_cache_full[lane].store(
		    state.registries[lane].registry_full ? 1 : 0,
		    std::memory_order_relaxed);
	}
	g_panel_out332_cache_episode.store(
	    state.episode, std::memory_order_release);
}
// Census-bypass state (CopyDepthToColor /
// ResolveColorTargets): success counted in-window at any
// extent (bounding the census hole), exact-extent events
// sampled under a shared cap. Resolve also calls
// MarkGpuWritten, so a resolve appears in both censuses;
// decode must not double-count it as independent compute
// evidence.
struct PanelTraceOut332BypassState {
	uint64_t episode          = 0;
	uint64_t copydepth_ep     = 0;
	uint64_t copydepth_session = 0;
	uint64_t resolve_ep       = 0;
	uint64_t resolve_session  = 0;
	uint64_t exact_ep         = 0;
	PanelTraceOut332Registry<kPanelOut332CacheDistinctCap,
	                         kPanelOut332CacheTableSize>
	    registry;

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode      = ep;
		copydepth_ep = 0;
		resolve_ep   = 0;
		exact_ep     = 0;
		registry.Begin(ep);
	}
	// kind 0 copydepth, 1 resolve. exact = src or dst is
	// an exact lane extent. Returns registry decision
	// (Repeat when not exact: counted, never logged).
	PanelTraceOut332Registry<kPanelOut332CacheDistinctCap,
	                         kPanelOut332CacheTableSize>::Offer
	Offer(uint64_t ep, uint64_t kind, bool exact, uint64_t sig,
	      uint64_t& occ_out) noexcept {
		Begin(ep);
		occ_out = 0;
		if (kind == 0) {
			++copydepth_ep;
			++copydepth_session;
		} else {
			++resolve_ep;
			++resolve_session;
		}
		if (!exact) {
			return PanelTraceOut332Registry<
			    kPanelOut332CacheDistinctCap,
			    kPanelOut332CacheTableSize>::Offer::Repeat;
		}
		++exact_ep;
		return registry.OfferSig(
		    ep, sig, false, false, false, 0, -1, -1,
		    kPanelOut332BypassLogCapEpisode,
		    kPanelOut332BypassLogCapEpisode, 0,
		    kPanelOut332BypassLogCapSession, occ_out);
	}
};

// KYTY_FALSE_SHARE_READS=1 (env only; was experiment bit 6): the old single-GPU-thread design's
// reads of clean bytes on GPU-written pages through the backing.
[[nodiscard]] bool FalseShareReads() noexcept;

// KYTY_DIRECT_GPU_READS=1 at startup: game buffers are allocated CPU-visible (Resizable BAR) and every
// submission makes its writes visible to the CPU. Fixed for the whole run; the DirectGpuReads bit
// only decides whether downloads use it.
[[nodiscard]] bool DirectGpuReadsMemory() noexcept;

// KYTY_SRT_UNION_DIRTY=1 at startup (default off): when a shader-table branch condition would need
// GPU-written bytes that are not downloaded yet, the walker does not wait for them. It treats the
// branch as "could go either way" and keeps the resources of both sides (RefreshDirectControlFlow).
[[nodiscard]] bool SrtUnionDirty() noexcept;
// Set by the walker while it evaluates such a condition: strict reads of GPU-dirty bytes then fail
// instead of downloading (TryReadBufferBacking).
inline thread_local bool g_no_wait_dirty_reads = false;

} // namespace Common::Experiments

namespace Common::Timeline {

// Debugging: KYTY_DBG_TIMELINE=<seconds> records marks from every thread for 1.5 s
// (KYTY_DBG_TIMELINE_MS) after that delay, then prints them once in time order (NHL27TL lines):
// who waits on whom in a frame.
[[nodiscard]] bool Enabled() noexcept;
void Mark(const char* what, uint64_t value = 0) noexcept;
// While recording: one "ra" mark per return address of the calling stack (up to 10 frames, the
// caller first), so a wait can be traced to its call site (symbolize with the image base).
void MarkStack() noexcept;

} // namespace Common::Timeline

namespace Common::Sampler {

// Diagnostics: KYTY_PERF_SAMPLE=1 samples the registered threads about 1000 times a second
// (suspend, read the instruction pointer, unwind) and every 10 s prints the functions they were
// in (NHL27SAMPLE self = innermost function, incl = anywhere on the stack). Addresses are
// absolute; for the exe (fixed base 0x140000000) resolve them with the linker map.
void RegisterCurrentThread(const char* name) noexcept;

} // namespace Common::Sampler

#endif // EMULATOR_SRC_COMMON_EXPERIMENTS_H_
