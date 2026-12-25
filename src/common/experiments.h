#ifndef EMULATOR_SRC_COMMON_EXPERIMENTS_H_
#define EMULATOR_SRC_COMMON_EXPERIMENTS_H_

#include <atomic>
#include <cstdint>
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

// Board-composite g71/g62 registries (#311 outfix331;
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

// Board-composite g62 draw-request witness (#312 outfix331):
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

// Force-magenta per-draw bisect (#329 outfix331): boards 196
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
// wildcard only when unset with a sample selector set. Code defaults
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
                                                      const char* sample_size_s = nullptr) noexcept {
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
		cfg.mode    = 0;
		cfg.census  = 0;
		cfg.witness = 0;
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

// Icon-quad witness (#330 outfix331): assuming #329r2 MODE=2 blank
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

// Board-episode-forced g62 bind_draw witness (#315 outfix331):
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


// Atlas/board-tex content witness (#319 outfix331): #318 branch 2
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
[[nodiscard]] constexpr bool PanelTraceOutFix331RegisterWanted(
    bool board_tex, bool has_nonpanel_rt, uint64_t ps_hash) noexcept {
	return board_tex && has_nonpanel_rt && ps_hash == kPanelG71G62BoardPshash;
}
inline constexpr uint64_t kPanelOutFix331DrawServeCap = 2048;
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
// outfix331; content witness core below the census):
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
inline constexpr uint64_t kPanelOutFix331FirstCap      = 64;
inline constexpr uint64_t kPanelOutFix331PerEpisodeCap = 8;
inline constexpr uint64_t kPanelOutFix331SessionCap    = 128;
inline constexpr uint64_t kPanelOutFix331DistinctCap   = 512;
inline constexpr uint64_t kPanelOutFix331CountersCap   = 8;
inline constexpr uint64_t kPanelOutFix331WorstLines =
    kPanelOutFix331SessionCap + 1 + kPanelOutFix331CountersCap;
[[nodiscard]] constexpr bool PanelTraceOutFix331Wanted(
    bool board_tex, bool has_nonpanel_rt, uint64_t ps_hash) noexcept {
	return board_tex && has_nonpanel_rt &&
	       ps_hash == kPanelG71G62BoardPshash;
}
// Same FNV-style mix as the draw TU's PanelTraceHash, kept
// pure here so the fixture tests the shipped signature hash.
[[nodiscard]] constexpr uint64_t PanelTraceOutFix331Hash(
    uint64_t seed, uint64_t value) noexcept {
	uint64_t hash = seed ^ value;
	hash *= 0x100000001b3ull;
	return hash ^ (hash >> 29u);
}
struct PanelTraceOutFix331State {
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
				if (distinct_count >= kPanelOutFix331DistinctCap) {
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
			    counters_lines < kPanelOutFix331CountersCap) {
				counters_episode       = episode;
				++counters_lines;
				decision.counters_line = true;
			}
		}
		const bool first_lane = first_emitted < kPanelOutFix331FirstCap;
		const bool ep_lane    = in_window && episode != 0 &&
		                     ep_emitted < kPanelOutFix331PerEpisodeCap;
		if (!first_lane && !ep_lane) {
			++suppressed;
			return decision;
		}
		if (emitted >= kPanelOutFix331SessionCap) {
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
[[nodiscard]] constexpr const char* PanelTraceOutFix331ReasonName(
    PanelTraceOutFix331State::Reason reason) noexcept {
	switch (reason) {
		case PanelTraceOutFix331State::Reason::First: return "first";
		case PanelTraceOutFix331State::Reason::Episode: return "episode";
		case PanelTraceOutFix331State::Reason::FirstEpisode:
			return "first_episode";
		case PanelTraceOutFix331State::Reason::Suppress: break;
	}
	return "suppress";
}


// Descriptor-buffer content witness (#317 outfix331):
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
inline constexpr uint64_t kPanelOutFix331RangeCount           = 3;
inline constexpr uint64_t kPanelOutFix331DumpCapPerEpisode    = 3;
inline constexpr uint64_t kPanelOutFix331HashCapPerEpisode    = 512;
inline constexpr uint64_t kPanelOutFix331EpisodeCap           = 8;
inline constexpr uint64_t kPanelOutFix331SessionDumpCap =
    kPanelOutFix331RangeCount * kPanelOutFix331DumpCapPerEpisode *
    kPanelOutFix331EpisodeCap;
inline constexpr uint64_t kPanelOutFix331MaxRangeSize         = 4096;
inline constexpr uint64_t kPanelOutFix331CensusedMaxRangeSize = 2172;
inline constexpr int64_t  kPanelOutFix331WindowMs             = 10000;
// FNV-1a 64 over the range bytes; pure so the fixture tests
// the shipped content hash (empty input = offset basis).
[[nodiscard]] constexpr uint64_t PanelTraceOutFix331ContentHash(
    const uint8_t* bytes, uint64_t size) noexcept {
	uint64_t hash = 0xcbf29ce484222325ull;
	for (uint64_t i = 0; i < size; i++) {
		hash ^= bytes[i];
		hash *= 0x100000001b3ull;
	}
	return hash;
}
struct PanelTraceOutFix331WitnessState {
	enum class Reason : int { None = 0, VariantBurst, HashChange };
	struct Decision {
		bool   dump   = false;
		Reason reason = Reason::None;
	};
	static constexpr uint64_t kRanges = kPanelOutFix331RangeCount;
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
		    ms_since_accept > kPanelOutFix331WindowMs ||
		    total_dumps >= kPanelOutFix331SessionDumpCap) {
			return false;
		}
		NoteEpisode(ep);
		if (hash_evals_ep >= kPanelOutFix331HashCapPerEpisode) {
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
		if (size == 0 || size > kPanelOutFix331MaxRangeSize) {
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
		if (dumps_ep[range] >= kPanelOutFix331DumpCapPerEpisode ||
		    total_dumps >= kPanelOutFix331SessionDumpCap) {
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
[[nodiscard]] constexpr const char* PanelTraceOutFix331WitnessReasonName(
    PanelTraceOutFix331WitnessState::Reason reason) noexcept {
	switch (reason) {
		case PanelTraceOutFix331WitnessState::Reason::VariantBurst:
			return "variant_burst";
		case PanelTraceOutFix331WitnessState::Reason::HashChange:
			return "hash_change";
		case PanelTraceOutFix331WitnessState::Reason::None: break;
	}
	return "none";
}


// PS/sampler/RT state witness (#318 outfix331):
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
inline constexpr uint64_t kPanelOutFix331PsDumpCapPerEpisode = 3;
inline constexpr uint64_t kPanelOutFix331PsHashCapPerEpisode = 512;
inline constexpr uint64_t kPanelOutFix331PsSessionDumpCap    = 72;
inline constexpr uint64_t kPanelOutFix331PsVariantCount      = 5;
inline constexpr int64_t  kPanelOutFix331PsWindowMs          = 10000;
// Index-count variant class: censused 12/120/192 plus
// the ep4 idx24 specimen; anything else is class 4.
[[nodiscard]] constexpr uint64_t PanelTraceOutFix331Variant(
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
struct PanelTraceOutFix331PsState {
	enum class Reason : int { None = 0, StateBurst, StateChange };
	struct Decision {
		bool   dump   = false;
		Reason reason = Reason::None;
	};
	static constexpr uint64_t kVariants =
	    kPanelOutFix331PsVariantCount;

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
		    ms_since_accept > kPanelOutFix331PsWindowMs ||
		    total_dumps >= kPanelOutFix331PsSessionDumpCap) {
			return false;
		}
		NoteEpisode(ep);
		if (hash_evals_ep >=
		    kPanelOutFix331PsHashCapPerEpisode) {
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
		    PanelTraceOutFix331Variant(index_count);
		const bool changed = tuple_seen[variant] &&
		                     tuple_hash != last_tuple[variant];
		tuple_seen[variant] = true;
		last_tuple[variant] = tuple_hash;
		if (changed) {
			++hash_changes;
		}
		if (dumps_ep >= kPanelOutFix331PsDumpCapPerEpisode ||
		    total_dumps >= kPanelOutFix331PsSessionDumpCap) {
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
		                kPanelOutFix331PsDumpCapPerEpisode ||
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
PanelTraceOutFix331PsReasonName(
    PanelTraceOutFix331PsState::Reason reason) noexcept {
	switch (reason) {
		case PanelTraceOutFix331PsState::Reason::StateBurst:
			return "state_burst";
		case PanelTraceOutFix331PsState::Reason::StateChange:
			return "state_change";
		case PanelTraceOutFix331PsState::Reason::None: break;
	}
	return "none";
}

// Big descriptor-buffer content witness (#320 outfix331):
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
inline constexpr uint64_t kPanelOutFix331BigRangeCount        = 3;
inline constexpr uint64_t kPanelOutFix331BigChunkSize         = 4096;
inline constexpr uint64_t kPanelOutFix331BigBlockSize         = 65536;
inline constexpr uint64_t kPanelOutFix331BigMaxChunks         = 6250;
inline constexpr uint64_t kPanelOutFix331BigEvalCapPerEpisode = 3;
inline constexpr uint64_t kPanelOutFix331BigEpisodeCap        = 8;
inline constexpr uint64_t kPanelOutFix331BigSessionEvalCap =
    kPanelOutFix331BigEvalCapPerEpisode *
    kPanelOutFix331BigEpisodeCap;
inline constexpr uint64_t kPanelOutFix331BigSpecimenCapFirst  = 16;
inline constexpr uint64_t kPanelOutFix331BigSpecimenCapLater  = 4;
inline constexpr int64_t  kPanelOutFix331BigWindowMs          = 10000;
// Range identity is stage+slot on the census triple,
// never address or size alone: 0=v0.3, 1=v0.4, 2=p0.0.
[[nodiscard]] constexpr int64_t PanelTraceOutFix331BigRangeId(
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
[[nodiscard]] constexpr const char* PanelTraceOutFix331BigRangeName(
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
[[nodiscard]] constexpr uint64_t PanelTraceOutFix331BigMaxSize(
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
[[nodiscard]] constexpr bool PanelTraceOutFix331BigSizeExpected(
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
[[nodiscard]] constexpr uint64_t PanelTraceOutFix331BigChunkCount(
    uint64_t size) noexcept {
	return (size + kPanelOutFix331BigChunkSize - 1) /
	       kPanelOutFix331BigChunkSize;
}
// Word-wise FNV-1a over one chunk (u64 words assembled
// little-endian, tail bytes folded in); pure so the
// fixture tests the shipped hash. Empty input = basis.
struct PanelTraceOutFix331ChunkStats {
	uint64_t hash          = 0xcbf29ce484222325ull;
	uint64_t nonzero_words = 0;
};
[[nodiscard]] constexpr PanelTraceOutFix331ChunkStats
PanelTraceOutFix331ChunkHash(const uint8_t* bytes,
                             uint64_t       size) noexcept {
	PanelTraceOutFix331ChunkStats stats;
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
[[nodiscard]] constexpr uint64_t PanelTraceOutFix331SelectSpecimens(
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
struct PanelTraceOutFix331BigState {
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
	bool     baseline_valid[kPanelOutFix331BigRangeCount] {};
	uint64_t baseline_episode[kPanelOutFix331BigRangeCount] {};
	uint64_t baseline_addr[kPanelOutFix331BigRangeCount] {};
	uint64_t baseline_size[kPanelOutFix331BigRangeCount] {};
	uint64_t baseline_chunks[kPanelOutFix331BigRangeCount] {};
	uint64_t baseline_hash[kPanelOutFix331BigRangeCount]
	                      [kPanelOutFix331BigMaxChunks] {};
	bool     baseline_readok[kPanelOutFix331BigRangeCount]
	                        [kPanelOutFix331BigMaxChunks] {};

	// One matching draw inside the episode window: eval
	// index 0/1/2 when a burst offset is due, else -1.
	// A too-early offer consumes nothing; an expired
	// offer settles the episode (g62 force semantics).
	[[nodiscard]] int64_t WantEval(uint64_t ep,
	                               int64_t  ms_since_accept) noexcept {
		if (ep == 0 || ms_since_accept < 0 ||
		    total_evals >= kPanelOutFix331BigSessionEvalCap) {
			return -1;
		}
		if (ep != episode) {
			episode  = ep;
			evals_ep = 0;
		}
		if (ms_since_accept > kPanelOutFix331BigWindowMs) {
			evals_ep = kPanelOutFix331BigEvalCapPerEpisode;
			return -1;
		}
		if (evals_ep >= kPanelOutFix331BigEvalCapPerEpisode ||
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

// GPU-side v0.4 witness (#321 outfix331): #320 verdict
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
inline constexpr uint64_t kPanelOutFix331Size            = 25600000;
inline constexpr uint64_t kPanelOutFix331Chunks          = 6250;
inline constexpr uint64_t kPanelOutFix331EvalCapPerEpisode = 3;
inline constexpr uint64_t kPanelOutFix331GpuEpisodeCap      = 8;
inline constexpr uint64_t kPanelOutFix331SessionEvalCap  =
    kPanelOutFix331EvalCapPerEpisode *
    kPanelOutFix331GpuEpisodeCap;
inline constexpr uint64_t kPanelOutFix331SpecimenCapFirst = 16;
inline constexpr uint64_t kPanelOutFix331SpecimenCapLater = 4;
inline constexpr int64_t  kPanelOutFix331GpuWindowMs        = 10000;
// Target identity is stage+slot+size on the census triple,
// never address alone: vertex stage 0 slot 4 at the
// censused size, host buffer present, host range covering
// the whole guest range (VK_WHOLE_SIZE passes >=).
[[nodiscard]] constexpr bool PanelTraceOutFix331Wanted(
    char stage_kind, uint32_t stage, uint32_t slot,
    uint64_t guest_size, bool host_present,
    uint64_t host_range) noexcept {
	return stage == 0 && stage_kind == 'v' && slot == 4 &&
	       guest_size == kPanelOutFix331Size && host_present &&
	       host_range >= kPanelOutFix331Size;
}
enum PanelTraceOutFix331PlanReason : uint64_t {
	kPanelOutFix331PlanOk       = 0,
	kPanelOutFix331PlanMissing  = 1,
	kPanelOutFix331PlanDrift    = 2,
	kPanelOutFix331PlanBusy     = 3,
	kPanelOutFix331PlanDstSmall = 4,
};
[[nodiscard]] constexpr const char* PanelTraceOutFix331PlanName(
    uint64_t reason) noexcept {
	switch (reason) {
		case kPanelOutFix331PlanOk: return "ok";
		case kPanelOutFix331PlanMissing: return "missing";
		case kPanelOutFix331PlanDrift: return "drift";
		case kPanelOutFix331PlanBusy: return "busy";
		case kPanelOutFix331PlanDstSmall: return "dst_small";
		default: break;
	}
	return "unknown";
}
struct PanelTraceOutFix331CopyPlan {
	bool     ok         = false;
	uint64_t reason     = kPanelOutFix331PlanMissing;
	uint64_t src_offset = 0;
	uint64_t dst_offset = 0;
	uint64_t bytes      = 0;
};
// One copy plan per eval: exactly the bound range, never
// more (host_range may exceed the guest size; the shader
// descriptor range is the bound, the guest size is what
// #320 witnessed -- copy the guest size from host_offset).
[[nodiscard]] constexpr PanelTraceOutFix331CopyPlan
PanelTraceOutFix331Plan(bool found, char stage_kind,
                        uint32_t stage, uint32_t slot,
                        uint64_t guest_size, bool host_present,
                        uint64_t host_offset, uint64_t host_range,
                        uint64_t dst_size, bool busy) noexcept {
	PanelTraceOutFix331CopyPlan plan;
	if (!found) {
		plan.reason = kPanelOutFix331PlanMissing;
		return plan;
	}
	if (!PanelTraceOutFix331Wanted(stage_kind, stage, slot,
	                               guest_size, host_present,
	                               host_range)) {
		plan.reason = kPanelOutFix331PlanDrift;
		return plan;
	}
	if (busy) {
		plan.reason = kPanelOutFix331PlanBusy;
		return plan;
	}
	if (dst_size < kPanelOutFix331Size) {
		plan.reason = kPanelOutFix331PlanDstSmall;
		return plan;
	}
	plan.ok         = true;
	plan.reason     = kPanelOutFix331PlanOk;
	plan.src_offset = host_offset;
	plan.dst_offset = 0;
	plan.bytes      = kPanelOutFix331Size;
	return plan;
}
// Chunk-by-chunk GPU vs CPU comparison (deferred op).
// cpu_readok false chunks are excluded from diff counts
// and counted separately -- never silently equal.
struct PanelTraceOutFix331Compare {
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
[[nodiscard]] constexpr PanelTraceOutFix331Compare
PanelTraceOutFix331CompareChunks(const uint64_t* gpu_hash,
                                 const uint64_t* gpu_nonzero,
                                 const uint64_t* cpu_hash,
                                 const uint64_t* cpu_nonzero,
                                 const bool*     cpu_readok,
                                 uint64_t        count) noexcept {
	PanelTraceOutFix331Compare out;
	out.gpu_total_hash =
	    PanelTraceOutFix331Hash(out.gpu_total_hash,
	                            kPanelOutFix331Size);
	for (uint64_t c = 0; c < count; c++) {
		out.gpu_total_hash =
		    PanelTraceOutFix331Hash(out.gpu_total_hash,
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
[[nodiscard]] constexpr bool PanelTraceOutFix331CoverageGate(
    uint64_t complete_episodes, uint64_t read_fail_chunks,
    uint64_t summaries) noexcept {
	return complete_episodes >= 2 && read_fail_chunks == 0 &&
	       summaries >= complete_episodes *
	                        kPanelOutFix331EvalCapPerEpisode;
}
struct PanelTraceOutFix331GpuState {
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
	uint64_t baseline_hash[kPanelOutFix331Chunks] {};
	uint64_t summaries_episode = 0;
	uint64_t summaries_in_ep   = 0;

	[[nodiscard]] int64_t WantEval(uint64_t ep,
	                               int64_t  ms_since_accept) noexcept {
		if (ep == 0 || ms_since_accept < 0 ||
		    total_evals >= kPanelOutFix331SessionEvalCap) {
			return -1;
		}
		if (ep != episode) {
			episode  = ep;
			evals_ep = 0;
		}
		if (ms_since_accept > kPanelOutFix331GpuWindowMs) {
			evals_ep = kPanelOutFix331EvalCapPerEpisode;
			return -1;
		}
		if (evals_ep >= kPanelOutFix331EvalCapPerEpisode ||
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
		    kPanelOutFix331EvalCapPerEpisode) {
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
// PanelTraceOut331* after the cand state). Burst
// summaries cap 4/episode, 32/session; coverage gate >=2
// complete AND >=2 late episodes, 150 min ceiling,
// harness v108 early-stop. Pure state here,
// fixture-extractable verbatim. Log-only; PanelTraceProbe
// bit 61 gates it, KYTY_PANELTRACE=0 kills it.
inline constexpr uint64_t kPanelOut331TierCount       = 5;
inline constexpr uint64_t kPanelOut331TierCap[kPanelOut331TierCount] = {
    40, 40, 60, 20, 20};
inline constexpr uint64_t kPanelOut331LogCapPerEpisode = 180;
inline constexpr uint64_t kPanelOut331LogCapSession    = 800;
inline constexpr uint64_t kPanelOut331DistinctCap      = 1600;
inline constexpr uint64_t kPanelOut331SummaryCapPerEpisode = 4;
inline constexpr uint64_t kPanelOut331EpisodeCap       = 8;
inline constexpr uint64_t kPanelOut331SummaryCapSession =
    kPanelOut331SummaryCapPerEpisode * kPanelOut331EpisodeCap;
// complete_episodes increments at this many summaries
// (eval2), unchanged from #325; eval3 is the late
// final-overflow summary and feeds late_episodes/gate.
inline constexpr uint64_t kPanelOut331CompleteSummariesPerEpisode = 3;
inline constexpr int64_t kPanelOut331SummaryOffsetMs[
    kPanelOut331SummaryCapPerEpisode] = {0, 600, 1800, 9000};
inline constexpr uint64_t kPanelOut331LearnedAddrCap   = 512;
inline constexpr uint64_t kPanelOut331LearnedExtentCap = 32;
inline constexpr uint64_t kPanelOut331TombstoneCap     = 1024;
inline constexpr uint64_t kPanelOut331CandNamedCapPerEpisode = 12;
inline constexpr uint64_t kPanelOut331CandNamedCapSession    = 48;
inline constexpr uint64_t kPanelOut331CandTier1CapPerEpisode = 8;
inline constexpr uint64_t kPanelOut331CandTier1CapSession    = 32;
inline constexpr uint64_t kPanelOut331CandCapPerEpisode =
    kPanelOut331CandNamedCapPerEpisode +
    kPanelOut331CandTier1CapPerEpisode;
inline constexpr uint64_t kPanelOut331CandCapSession =
    kPanelOut331CandNamedCapSession +
    kPanelOut331CandTier1CapSession;
inline constexpr uint64_t kPanelOut331CandSampleBytes   = 65536;
inline constexpr uint64_t kPanelOut331CandSampleChunks  = 8;
inline constexpr uint64_t kPanelOut331CandChunkBytes    = 8192;
inline constexpr int64_t  kPanelOut331WindowMs         = 10000;
// Worst-line totals (control + #327 lanes) are in the
// PanelTraceOut331 core below the cand state.
// Relevance bits (logged on every outdraw/cand line).
inline constexpr uint64_t kPanelOut331RelRtAddr        = 1;
inline constexpr uint64_t kPanelOut331RelRtExtent      = 2;
inline constexpr uint64_t kPanelOut331RelAfterComposite = 4;
inline constexpr uint64_t kPanelOut331RelRtLogoExtent  = 8;
inline constexpr uint64_t kPanelOut331RelTexSize       = 16;
inline constexpr uint64_t kPanelOut331RelBufferSize    = 32;
inline constexpr uint64_t kPanelOut331RelUbiquitous    = 64;
inline constexpr uint64_t kPanelOut331RelSceneRt       = 128;
inline constexpr uint64_t kPanelOut331RelMidRt         = 256;
inline constexpr uint64_t kPanelOut331RelBitCount      = 9;
// Named witness pshashes: #322 tier-1 pair plus the
// #323 tier3 rt_logo writer (1024x512 blend1).
inline constexpr uint64_t kPanelOut331CandPshashA =
    0xed2e822d43dfbb9cull;
inline constexpr uint64_t kPanelOut331CandPshashB =
    0x4193eedf5c02d87eull;
inline constexpr uint64_t kPanelOut331CandPshashC =
    0x479bc5498f8672fcull;
[[nodiscard]] constexpr bool PanelTraceOut331IsNamedCandidate(
    uint64_t ps_hash) noexcept {
	return ps_hash == kPanelOut331CandPshashA ||
	       ps_hash == kPanelOut331CandPshashB ||
	       ps_hash == kPanelOut331CandPshashC;
}
// Narrowed vs #323: tier==1 now means small/strip
// learned-RT writer only (scene draws are tier 0), so
// the generic cand lane cannot fire at scene scale.
[[nodiscard]] constexpr bool PanelTraceOut331IsCandidate(
    uint64_t ps_hash, uint64_t tier) noexcept {
	return PanelTraceOut331IsNamedCandidate(ps_hash) ||
	       tier == 1;
}
// Known logo/atlas surfaces from the #318/#319/#321
// census (unchanged from #322).
[[nodiscard]] constexpr bool PanelTraceOut331TexExtentKnown(
    uint32_t width, uint32_t height) noexcept {
	return (width == 1024u && height == 1024u) ||
	       (width == 1024u && height == 512u) ||
	       (width == 128u && height == 128u) ||
	       (width == 64u && height == 4u) ||
	       (width == 512u && height == 512u);
}
[[nodiscard]] constexpr bool PanelTraceOut331TexSizeKnown(
    uint64_t size) noexcept {
	return size == 1400832ull || size == 2097152ull ||
	       size == 131072ull || size == 524288ull ||
	       size == 16777216ull || size == 3342336ull ||
	       size == 8650752ull;
}
[[nodiscard]] constexpr bool PanelTraceOut331RtLogoExtent(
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
[[nodiscard]] constexpr bool PanelTraceOut331SmallStripExtent(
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
[[nodiscard]] constexpr bool PanelTraceOut331MidExtent(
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
[[nodiscard]] constexpr uint64_t PanelTraceOut331RtBits(
    bool addr_known, bool extent_known, uint32_t width,
    uint32_t height) noexcept {
	uint64_t bits = 0;
	if (PanelTraceOut331MidExtent(width, height)) {
		if (addr_known || extent_known) {
			bits |= kPanelOut331RelMidRt;
		}
	} else if (PanelTraceOut331SmallStripExtent(width, height)) {
		if (addr_known) {
			bits |= kPanelOut331RelRtAddr;
		}
		if (extent_known) {
			bits |= kPanelOut331RelRtExtent;
		}
	} else if (addr_known || extent_known) {
		bits |= kPanelOut331RelSceneRt;
	}
	if (PanelTraceOut331RtLogoExtent(width, height)) {
		bits |= kPanelOut331RelRtLogoExtent;
	}
	return bits;
}
// Descriptor-buffer sizes from the composite census,
// minus the ubiquitous 288/57344 (#322: rel_buffer
// 82192/31407 per episode, dominated by scene draws
// binding them; they are counted via the ubiquitous
// bit and can never promote a draw into a lane).
[[nodiscard]] constexpr bool PanelTraceOut331BufferSizeKnown(
    uint64_t size) noexcept {
	return size == 262144ull || size == 25600000ull ||
	       size == 90864ull || size == 100580ull;
}
[[nodiscard]] constexpr bool PanelTraceOut331BufferSizeUbiquitous(
    uint64_t size) noexcept {
	return size == 288ull || size == 57344ull;
}
// Logging lane from relevance bits; 0 = counter-only
// (tex/buffer/ubiquitous size alone, scene-RT bit alone,
// mid-RT bit alone, or nothing). The rt_logo lane (3) is
// reachable only via an rt_logo extent, so tex/buffer
// flood cannot starve it; tier1/2/4/5 are reachable
// only via small/strip learned-RT bits other than the
// 684x384 mid extent (PanelTraceOut331RtBits), so
// neither the 1281x720 scene flood nor the 684x384 mid
// flood can starve them; a tex/buffer match promotes
// only with a non-mid small/strip learned RT extent
// (tier4), rt_logo extent (tier3) or non-mid small/strip
// learned RT addr (tier1/2).
[[nodiscard]] constexpr uint64_t PanelTraceOut331Tier(
    uint64_t bits) noexcept {
	if ((bits & kPanelOut331RelAfterComposite) != 0 &&
	    (bits & kPanelOut331RelRtAddr) != 0) {
		return 1;
	}
	if ((bits & kPanelOut331RelRtAddr) != 0) {
		return 2;
	}
	if ((bits & kPanelOut331RelRtLogoExtent) != 0) {
		return 3;
	}
	if ((bits & kPanelOut331RelRtExtent) != 0 &&
	    (bits & (kPanelOut331RelTexSize |
	             kPanelOut331RelBufferSize)) != 0) {
		return 4;
	}
	if ((bits & kPanelOut331RelRtExtent) != 0) {
		return 5;
	}
	return 0;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut331IndexBucket(
    uint32_t index_count) noexcept {
	return index_count <= 12u    ? 0
	       : index_count <= 192u ? 1
	       : index_count <= 3000u ? 2
	                              : 3;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut331Signature(
    uint64_t ps_hash, uint64_t tier, uint32_t rt_width,
    uint32_t rt_height, uint32_t index_count,
    uint64_t slot_size_hash) noexcept {
	uint64_t sig = 0xcbf29ce484222325ull;
	sig = PanelTraceOutFix331Hash(sig, ps_hash);
	sig = PanelTraceOutFix331Hash(sig, tier);
	sig = PanelTraceOutFix331Hash(sig, rt_width);
	sig = PanelTraceOutFix331Hash(sig, rt_height);
	sig = PanelTraceOutFix331Hash(
	    sig, PanelTraceOut331IndexBucket(index_count));
	sig = PanelTraceOutFix331Hash(sig, slot_size_hash);
	return sig;
}
// Coverage gate (#326): >=2 complete episodes (eval2,
// semantics unchanged from #325) AND >=2 late episodes
// (eval3 final-overflow summary landed), so early-stop
// cannot fire on eval2 counters alone.
[[nodiscard]] constexpr bool PanelTraceOut331CoverageGate(
    uint64_t complete_episodes, uint64_t total_summaries,
    uint64_t late_episodes) noexcept {
	return complete_episodes >= 2 && late_episodes >= 2 &&
	       total_summaries >=
	           complete_episodes *
	               kPanelOut331CompleteSummariesPerEpisode;
}
// Bounded sample hash + nonzero count for the candidate
// witness (hash-first; the caller bounds the read to
// kPanelOut331CandSampleBytes and names sample_bytes on
// the line, so a prefix hash is never read as whole-
// surface identity).
[[nodiscard]] constexpr uint64_t PanelTraceOut331SampleHash(
    const uint8_t* bytes, uint64_t size,
    uint64_t& nonzero_out) noexcept {
	uint64_t hash    = 0xcbf29ce484222325ull;
	uint64_t nonzero = 0;
	for (uint64_t i = 0; i < size; i++) {
		hash = PanelTraceOutFix331Hash(hash, bytes[i]);
		nonzero += bytes[i] != 0 ? 1 : 0;
	}
	nonzero_out = nonzero;
	return hash;
}
// Stratified cand RT sample geometry (#325): chunk
// count/offset for spreading kPanelOut331CandSampleChunks
// reads of kPanelOut331CandChunkBytes over the whole RT
// backing. Size <= one chunk reads once at offset 0;
// larger surfaces spread first chunk at 0 and last chunk
// ending exactly at size. Total bytes read per cand RT
// sample <= kPanelOut331CandSampleBytes (64 KiB), the
// #323 prefix budget.
[[nodiscard]] constexpr uint64_t PanelTraceOut331SampleChunkCount(
    uint64_t size) noexcept {
	if (size == 0) {
		return 0;
	}
	return size <= kPanelOut331CandChunkBytes
	           ? 1
	           : kPanelOut331CandSampleChunks;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut331SampleChunkBytes(
    uint64_t size) noexcept {
	return size < kPanelOut331CandChunkBytes
	           ? size
	           : kPanelOut331CandChunkBytes;
}
[[nodiscard]] constexpr uint64_t PanelTraceOut331SampleChunkOffset(
    uint64_t size, uint64_t chunk) noexcept {
	const uint64_t count = PanelTraceOut331SampleChunkCount(size);
	if (count <= 1 || chunk == 0) {
		return 0;
	}
	const uint64_t span =
	    size - PanelTraceOut331SampleChunkBytes(size);
	return span * chunk / (count - 1);
}
struct PanelTraceOut331State {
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
	uint64_t rel_ep[kPanelOut331RelBitCount] = {};
	uint64_t logged_ep[kPanelOut331TierCount]   = {};
	uint64_t overflow_ep[kPanelOut331TierCount] = {};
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
	uint64_t learned_addrs[kPanelOut331LearnedAddrCap]   = {};
	uint64_t learned_addr_seen[kPanelOut331LearnedAddrCap] = {};
	uint64_t learned_count    = 0;
	uint64_t learned_extents[kPanelOut331LearnedExtentCap] = {};
	uint64_t learned_extent_seen[kPanelOut331LearnedExtentCap] = {};
	uint64_t learned_extent_count = 0;
	uint64_t learned_seq      = 0; // LRU clock (teach calls)
	uint64_t learned_attempts = 0; // addr teach calls
	uint64_t learned_repeat_attempts = 0;
	uint64_t learned_distinct = 0; // first-time addrs
	uint64_t learned_evictions = 0;
	uint64_t learned_relearns = 0;
	uint64_t learned_extent_evictions = 0;
	uint64_t tombstones[kPanelOut331TombstoneCap] = {};
	uint64_t tombstone_next   = 0;
	int64_t  last_composite_frame = -1;
	uint64_t last_composite_order = 0;
	uint64_t sigs[kPanelOut331DistinctCap]      = {};
	uint64_t sig_last_ep[kPanelOut331DistinctCap] = {};
	uint64_t sig_occ[kPanelOut331DistinctCap]   = {};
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
		for (uint64_t i = 0; i < kPanelOut331RelBitCount; i++) {
			rel_ep[i] = 0;
		}
		for (uint64_t i = 0; i < kPanelOut331TierCount; i++) {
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
			uint64_t found = kPanelOut331LearnedAddrCap;
			for (uint64_t i = 0; i < learned_count; i++) {
				if (learned_addrs[i] == addr) {
					found = i;
					break;
				}
			}
			if (found != kPanelOut331LearnedAddrCap) {
				++learned_repeat_attempts;
				learned_addr_seen[found] = learned_seq;
			} else {
				bool relearn = false;
				for (uint64_t i = 0;
				     i < kPanelOut331TombstoneCap; i++) {
					relearn = relearn ||
					          tombstones[i] == addr;
				}
				if (relearn) {
					++learned_relearns;
				} else {
					++learned_distinct;
				}
				if (learned_count <
				    kPanelOut331LearnedAddrCap) {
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
					    kPanelOut331TombstoneCap;
					++learned_evictions;
					learned_addrs[victim]     = addr;
					learned_addr_seen[victim] = learned_seq;
				}
			}
		}
		const uint64_t extent =
		    (static_cast<uint64_t>(width) << 32u) | height;
		uint64_t found = kPanelOut331LearnedExtentCap;
		for (uint64_t i = 0; i < learned_extent_count; i++) {
			if (learned_extents[i] == extent) {
				found = i;
				break;
			}
		}
		if (found != kPanelOut331LearnedExtentCap) {
			learned_extent_seen[found] = learned_seq;
		} else if (learned_extent_count <
		           kPanelOut331LearnedExtentCap) {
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
		for (uint64_t i = 0; i < kPanelOut331RelBitCount; i++) {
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
		if (tier == 0 || tier > kPanelOut331TierCount) {
			return Offer::Irrelevant;
		}
		++relevant_ep;
		++relevant;
		for (uint64_t i = 0; i < kPanelOut331RelBitCount; i++) {
			if ((bits & (1ull << i)) != 0) {
				++rel_ep[i];
			}
		}
		uint64_t found = kPanelOut331DistinctCap;
		for (uint64_t i = 0; i < sig_count; i++) {
			if (sigs[i] == sig) {
				found = i;
				break;
			}
		}
		if (found != kPanelOut331DistinctCap) {
			occ_out = ++sig_occ[found];
			if (sig_last_ep[found] == ep) {
				++repeat_ep;
				++repeat_session;
				return Offer::Repeat;
			}
			if (logged_ep[tier - 1] >=
			        kPanelOut331TierCap[tier - 1] ||
			    logged_session >= kPanelOut331LogCapSession) {
				++overflow_ep[tier - 1];
				++overflow_session;
				return Offer::Overflow;
			}
			sig_last_ep[found] = ep;
			++logged_ep[tier - 1];
			++logged_session;
			return Offer::Log;
		}
		if (logged_ep[tier - 1] >= kPanelOut331TierCap[tier - 1] ||
		    logged_session >= kPanelOut331LogCapSession ||
		    sig_count >= kPanelOut331DistinctCap) {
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
		    total_summaries >= kPanelOut331SummaryCapSession) {
			return -1;
		}
		Begin(ep);
		if (ms_since_accept > kPanelOut331WindowMs) {
			summaries_ep = kPanelOut331SummaryCapPerEpisode;
			return -1;
		}
		if (summaries_ep >= kPanelOut331SummaryCapPerEpisode ||
		    ms_since_accept <
		        kPanelOut331SummaryOffsetMs[summaries_ep]) {
			return -1;
		}
		const int64_t eval_index =
		    static_cast<int64_t>(summaries_ep);
		++summaries_ep;
		++total_summaries;
		if (eval_index ==
		        static_cast<int64_t>(
		            kPanelOut331CompleteSummariesPerEpisode) -
		            1 &&
		    matching_ep > 0 && outside_ep > 0) {
			++complete_episodes;
		}
		if (eval_index ==
		        static_cast<int64_t>(
		            kPanelOut331SummaryCapPerEpisode) -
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
		        kPanelOut331SummaryCapPerEpisode - 1 ||
		    ms_since_accept <
		        kPanelOut331SummaryOffsetMs[
		            kPanelOut331SummaryCapPerEpisode - 1] ||
		    ms_since_accept > kPanelOut331WindowMs) {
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
struct PanelTraceOut331CandState {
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
		if (!PanelTraceOut331IsCandidate(ps_hash, tier)) {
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
		    PanelTraceOut331IsNamedCandidate(ps_hash);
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
		    named ? kPanelOut331CandNamedCapPerEpisode
		          : kPanelOut331CandTier1CapPerEpisode;
		const uint64_t class_cap_session =
		    named ? kPanelOut331CandNamedCapSession
		          : kPanelOut331CandTier1CapSession;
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

// Exact-extent scene/mid discriminator (#327 outfix331):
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
inline constexpr uint64_t kPanelOut331LaneCount        = 2; // 0 scene, 1 mid
inline constexpr uint64_t kPanelOut331LaneLogCapSmall  = 112;
inline constexpr uint64_t kPanelOut331LaneLogCapLarge  = 16;
inline constexpr uint64_t kPanelOut331LaneLogCapEpisode =
    kPanelOut331LaneLogCapSmall + kPanelOut331LaneLogCapLarge;
inline constexpr uint64_t kPanelOut331LaneLogCapSession = 512;
inline constexpr uint64_t kPanelOut331LaneDistinctCap   = 1024;
inline constexpr uint64_t kPanelOut331LaneTableSize     = 2048;
inline constexpr uint64_t kPanelOut331LaneAddrCap       = 64;
inline constexpr uint64_t kPanelOut331LaneCandCapEpisode = 8;
inline constexpr uint64_t kPanelOut331LaneCandCapSession = 32;
inline constexpr uint64_t kPanelOut331CacheLogCapEpisode = 32;
inline constexpr uint64_t kPanelOut331CacheLogCapSession = 128;
inline constexpr uint64_t kPanelOut331CacheDistinctCap   = 512;
inline constexpr uint64_t kPanelOut331CacheTableSize     = 1024;
inline constexpr uint64_t kPanelOut331BypassLogCapEpisode = 16;
inline constexpr uint64_t kPanelOut331BypassLogCapSession = 64;
inline constexpr uint64_t kPanelOut331NearCap            = 32;
// Worst new lines, cap arithmetic only (offer-rate
// independent): control 224/episode 992/session plus
// scene+mid sampled 128+128, sampled cand+candafter 32,
// cache census 64, bypass 16 = 592/episode; session
// 992 + 512+512 + 128 + 256 + 64 = 2464, under the
// 5000/6-min gate even if every cap is spent in one
// 6-minute window.
inline constexpr uint64_t kPanelOut331ControlWorstLines =
    kPanelOut331LogCapSession + kPanelOut331SummaryCapSession +
    2 * kPanelOut331CandCapSession;
inline constexpr uint64_t kPanelOut331ControlWorstLinesPerEpisode =
    kPanelOut331LogCapPerEpisode +
    kPanelOut331SummaryCapPerEpisode +
    2 * kPanelOut331CandCapPerEpisode;
inline constexpr uint64_t kPanelOut331WorstLines =
    kPanelOut331ControlWorstLines +
    kPanelOut331LaneCount * kPanelOut331LaneLogCapSession +
    kPanelOut331LaneCount * 2 * kPanelOut331LaneCandCapSession +
    kPanelOut331LaneCount * kPanelOut331CacheLogCapSession +
    kPanelOut331BypassLogCapSession;
inline constexpr uint64_t kPanelOut331WorstLinesPerEpisode =
    kPanelOut331ControlWorstLinesPerEpisode +
    kPanelOut331LaneCount * kPanelOut331LaneLogCapEpisode +
    kPanelOut331LaneCount * 2 * kPanelOut331LaneCandCapEpisode +
    kPanelOut331LaneCount * kPanelOut331CacheLogCapEpisode +
    kPanelOut331BypassLogCapEpisode;
// Exact lane extents. -1 = neither lane.
[[nodiscard]] constexpr int64_t PanelTraceOut331LaneOf(
    uint32_t width, uint32_t height) noexcept {
	if (width == 1281u && height == 720u) {
		return 0;
	}
	if (width == 684u && height == 384u) {
		return 1;
	}
	return -1;
}
[[nodiscard]] constexpr bool PanelTraceOut331SceneExtent(
    uint32_t width, uint32_t height) noexcept {
	return width == 1281u && height == 720u;
}
// Partition classes: every exact-extent offer lands in
// exactly one; classes sum to offers (fixture-asserted).
inline constexpr uint64_t kPanelOut331PartMatching   = 0;
inline constexpr uint64_t kPanelOut331PartLarge      = 1;
inline constexpr uint64_t kPanelOut331PartSmallAfter = 2;
inline constexpr uint64_t kPanelOut331PartSmallOther = 3;
inline constexpr uint64_t kPanelOut331PartCount      = 4;
[[nodiscard]] constexpr uint64_t PanelTraceOut331Partition(
    bool matching, uint32_t index_count,
    bool after_composite) noexcept {
	if (matching) {
		return kPanelOut331PartMatching;
	}
	if (index_count > 3000u) {
		return kPanelOut331PartLarge;
	}
	return after_composite ? kPanelOut331PartSmallAfter
	                       : kPanelOut331PartSmallOther;
}
// Learned class per offer (snapshot before LearnRt on
// matching draws): 0 addr known, 1 extent only, 2 unlearned.
[[nodiscard]] constexpr uint64_t PanelTraceOut331LearnedClass(
    bool addr_known, bool extent_known) noexcept {
	return addr_known ? 0 : extent_known ? 1 : 2;
}
// Tex class: 0 board_tex, 1 known, 2 other, 3 none bound,
// 4 not_scanned_large. Desc class: 0 known, 1 ubiquitous
// only, 2 none, 3 not_scanned.
inline constexpr uint64_t kPanelOut331TexBoard   = 0;
inline constexpr uint64_t kPanelOut331TexKnown   = 1;
inline constexpr uint64_t kPanelOut331TexOther   = 2;
inline constexpr uint64_t kPanelOut331TexNone    = 3;
inline constexpr uint64_t kPanelOut331TexNotScan = 4;
inline constexpr uint64_t kPanelOut331DescKnown  = 0;
inline constexpr uint64_t kPanelOut331DescUbiq   = 1;
inline constexpr uint64_t kPanelOut331DescNone   = 2;
inline constexpr uint64_t kPanelOut331DescNotScan = 3;
// Viewport class vs lane extent: 0 full, 1 subrect,
// 2 degenerate. Origin/size in guest pixels.
[[nodiscard]] constexpr uint64_t PanelTraceOut331ViewportClass(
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
[[nodiscard]] constexpr uint64_t PanelTraceOut331ScissorClass(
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
[[nodiscard]] constexpr uint64_t PanelTraceOut331Signature(
    uint64_t lane, uint64_t ps_hash, uint64_t vs_hash,
    uint32_t index_count, uint32_t instance_count,
    bool blend_enable, uint64_t viewport_class,
    uint64_t scissor_class, uint64_t tex_class,
    uint64_t desc_class, uint64_t learned_class,
    uint32_t guest_format, uint32_t target_slot) noexcept {
	uint64_t sig = 0xcbf29ce484222325ull;
	sig = PanelTraceOutFix331Hash(sig, lane + 0x3270ull);
	sig = PanelTraceOutFix331Hash(sig, ps_hash);
	sig = PanelTraceOutFix331Hash(sig, vs_hash);
	sig = PanelTraceOutFix331Hash(
	    sig, PanelTraceOut331IndexBucket(index_count));
	sig = PanelTraceOutFix331Hash(sig, instance_count > 1 ? 1 : 0);
	sig = PanelTraceOutFix331Hash(sig, blend_enable ? 1 : 0);
	sig = PanelTraceOutFix331Hash(sig, viewport_class);
	sig = PanelTraceOutFix331Hash(sig, scissor_class);
	sig = PanelTraceOutFix331Hash(sig, tex_class);
	sig = PanelTraceOutFix331Hash(sig, desc_class);
	sig = PanelTraceOutFix331Hash(sig, learned_class);
	sig = PanelTraceOutFix331Hash(sig, guest_format);
	sig = PanelTraceOutFix331Hash(sig, target_slot);
	return sig;
}
// Logo-plausible sampled-cand predicate: small outside
// writer that runs after composite, binds known/board
// tex, or writes a subrect. Matching (the composite
// itself) and large draws are never plausible here.
[[nodiscard]] constexpr bool PanelTraceOut331Plausible(
    uint64_t partition, bool known_tex, bool board_tex,
    uint64_t viewport_class, uint64_t scissor_class) noexcept {
	if (partition != kPanelOut331PartSmallAfter &&
	    partition != kPanelOut331PartSmallOther) {
		return false;
	}
	return partition == kPanelOut331PartSmallAfter ||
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
struct PanelTraceOut331Registry {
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
struct PanelTraceOut331LaneState {
	uint64_t episode   = 0;
	uint64_t offers_ep = 0;
	uint64_t offers_session = 0;
	uint64_t partition_ep[kPanelOut331PartCount] = {};
	uint64_t blend_on_ep       = 0;
	uint64_t vp_full_ep        = 0;
	uint64_t vp_subrect_ep     = 0;
	uint64_t scissor_subrect_ep = 0;
	uint64_t known_tex_ep      = 0;
	uint64_t board_tex_ep      = 0;
	uint64_t known_desc_ep     = 0;
	uint64_t unlearned_ep      = 0;
	uint64_t addrs[kPanelOut331LaneAddrCap] = {};
	uint64_t addr_count        = 0;
	bool     addr_overflow_ep  = false;
	uint64_t cand_logged_ep    = 0;
	uint64_t cand_logged_session = 0;
	uint64_t cand_overflow_ep  = 0;
	uint64_t cand_seen_ep      = 0;
	PanelTraceOut331Registry<kPanelOut331LaneDistinctCap,
	                         kPanelOut331LaneTableSize>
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
		for (uint64_t i = 0; i < kPanelOut331PartCount; i++) {
			partition_ep[i] = 0;
		}
		registry.Begin(ep);
	}
	uint64_t PartitionSum() const noexcept {
		uint64_t sum = 0;
		for (uint64_t i = 0; i < kPanelOut331PartCount; i++) {
			sum += partition_ep[i];
		}
		return sum;
	}
	// Count one offer; returns the registry decision.
	PanelTraceOut331Registry<kPanelOut331LaneDistinctCap,
	                         kPanelOut331LaneTableSize>::Offer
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
				if (addr_count < kPanelOut331LaneAddrCap) {
					addrs[addr_count++] = rt_addr;
				} else {
					addr_overflow_ep = true;
				}
			}
		}
		return registry.OfferSig(
		    ep, sig, partition == kPanelOut331PartLarge,
		    partition == kPanelOut331PartSmallAfter,
		    partition == kPanelOut331PartMatching, order, ms,
		    order_delta, kPanelOut331LaneLogCapEpisode,
		    kPanelOut331LaneLogCapSmall,
		    kPanelOut331LaneLogCapLarge,
		    kPanelOut331LaneLogCapSession, occ_out);
	}
	bool WantCand(uint64_t ep, bool plausible) noexcept {
		if (!plausible) {
			return false;
		}
		Begin(ep);
		++cand_seen_ep;
		if (cand_logged_ep >= kPanelOut331LaneCandCapEpisode ||
		    cand_logged_session >=
		        kPanelOut331LaneCandCapSession) {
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
struct PanelTraceOut331NearState {
	uint64_t episode    = 0;
	uint64_t offers_ep  = 0;
	uint64_t extents[kPanelOut331NearCap]    = {};
	uint64_t counts_ep[kPanelOut331NearCap]  = {};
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
		if (distinct < kPanelOut331NearCap) {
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
inline constexpr uint64_t kPanelOut331CacheCopyIn    = 0;
inline constexpr uint64_t kPanelOut331CacheCopyOut   = 1;
inline constexpr uint64_t kPanelOut331CacheCopyMip   = 2;
inline constexpr uint64_t kPanelOut331CacheClear     = 3;
inline constexpr uint64_t kPanelOut331CacheMaterialize = 4;
inline constexpr uint64_t kPanelOut331CacheUpload    = 5;
inline constexpr uint64_t kPanelOut331CacheRefresh   = 6;
inline constexpr uint64_t kPanelOut331CacheStorage   = 7;
inline constexpr uint64_t kPanelOut331CacheGpuMark   = 8;
inline constexpr uint64_t kPanelOut331CacheInitialize = 9;
inline constexpr uint64_t kPanelOut331CacheOpCount   = 10;
// Cache event signature: op, direction (0 in/single,
// 1 out), src/dst extent+formats, mip/layer, clear-zero
// class, path/aux. Addr excluded, recorded on the line.
[[nodiscard]] constexpr uint64_t PanelTraceOut331CacheSignature(
    uint64_t lane, uint64_t op, uint64_t direction,
    uint32_t src_width, uint32_t src_height,
    uint32_t src_guest_format, uint32_t src_pixel_format,
    uint32_t dst_width, uint32_t dst_height,
    uint32_t dst_guest_format, uint32_t dst_pixel_format,
    uint32_t mip, uint32_t layer, uint64_t clear_class,
    uint64_t path) noexcept {
	uint64_t sig = 0xcbf29ce484222325ull;
	sig = PanelTraceOutFix331Hash(sig, lane + 0x3271ull);
	sig = PanelTraceOutFix331Hash(sig, op);
	sig = PanelTraceOutFix331Hash(sig, direction);
	sig = PanelTraceOutFix331Hash(sig, src_width);
	sig = PanelTraceOutFix331Hash(sig, src_height);
	sig = PanelTraceOutFix331Hash(sig, src_guest_format);
	sig = PanelTraceOutFix331Hash(sig, src_pixel_format);
	sig = PanelTraceOutFix331Hash(sig, dst_width);
	sig = PanelTraceOutFix331Hash(sig, dst_height);
	sig = PanelTraceOutFix331Hash(sig, dst_guest_format);
	sig = PanelTraceOutFix331Hash(sig, dst_pixel_format);
	sig = PanelTraceOutFix331Hash(sig, mip);
	sig = PanelTraceOutFix331Hash(sig, layer);
	sig = PanelTraceOutFix331Hash(sig, clear_class);
	sig = PanelTraceOutFix331Hash(sig, path);
	return sig;
}
struct PanelTraceOut331CacheState {
	uint64_t episode = 0;
	uint64_t counts_ep[kPanelOut331LaneCount]
	                  [kPanelOut331CacheOpCount] = {};
	uint64_t counts_session[kPanelOut331LaneCount]
	                       [kPanelOut331CacheOpCount] = {};
	PanelTraceOut331Registry<kPanelOut331CacheDistinctCap,
	                         kPanelOut331CacheTableSize>
	    registries[kPanelOut331LaneCount];

	void Begin(uint64_t ep) noexcept {
		if (ep == episode) {
			return;
		}
		episode = ep;
		for (uint64_t lane = 0; lane < kPanelOut331LaneCount;
		     lane++) {
			for (uint64_t op = 0;
			     op < kPanelOut331CacheOpCount; op++) {
				counts_ep[lane][op] = 0;
			}
			registries[lane].Begin(ep);
		}
	}
	PanelTraceOut331Registry<kPanelOut331CacheDistinctCap,
	                         kPanelOut331CacheTableSize>::Offer
	Offer(uint64_t ep, uint64_t lane, uint64_t op, uint64_t sig,
	      uint64_t& occ_out) noexcept {
		Begin(ep);
		++counts_ep[lane][op];
		++counts_session[lane][op];
		return registries[lane].OfferSig(
		    ep, sig, false, false, false, 0, -1, -1,
		    kPanelOut331CacheLogCapEpisode,
		    kPanelOut331CacheLogCapEpisode, 0,
		    kPanelOut331CacheLogCapSession, occ_out);
	}
};
// Shared cache counters for the draw-TU outsummary: the
// cache TU publishes under its census mutex, the draw TU
// snapshots. Episode tag guards stale counts: a summary
// whose episode differs from the tag prints cache_ep as
// the tag and zero counts, never the previous episode's.
inline std::atomic<uint64_t> g_panel_out331_cache_episode {0};
inline std::atomic<uint64_t>
    g_panel_out331_cache_ep[kPanelOut331LaneCount]
                           [kPanelOut331CacheOpCount] {};
inline std::atomic<uint64_t>
    g_panel_out331_cache_session[kPanelOut331LaneCount]
                                [kPanelOut331CacheOpCount] {};
inline std::atomic<uint64_t>
    g_panel_out331_cache_logged_ep[kPanelOut331LaneCount] {};
inline std::atomic<uint64_t>
    g_panel_out331_cache_overflow_ep[kPanelOut331LaneCount] {};
inline std::atomic<uint64_t>
    g_panel_out331_cache_full[kPanelOut331LaneCount] {};
inline void PanelTraceOut331PublishCache(
    const PanelTraceOut331CacheState& state) noexcept {
	for (uint64_t lane = 0; lane < kPanelOut331LaneCount;
	     lane++) {
		for (uint64_t op = 0; op < kPanelOut331CacheOpCount;
		     op++) {
			g_panel_out331_cache_ep[lane][op].store(
			    state.counts_ep[lane][op],
			    std::memory_order_relaxed);
			g_panel_out331_cache_session[lane][op].store(
			    state.counts_session[lane][op],
			    std::memory_order_relaxed);
		}
		g_panel_out331_cache_logged_ep[lane].store(
		    state.registries[lane].logged_ep,
		    std::memory_order_relaxed);
		g_panel_out331_cache_overflow_ep[lane].store(
		    state.registries[lane].overflow_distinct_ep,
		    std::memory_order_relaxed);
		g_panel_out331_cache_full[lane].store(
		    state.registries[lane].registry_full ? 1 : 0,
		    std::memory_order_relaxed);
	}
	g_panel_out331_cache_episode.store(
	    state.episode, std::memory_order_release);
}
// Census-bypass state (CopyDepthToColor /
// ResolveColorTargets): success counted in-window at any
// extent (bounding the census hole), exact-extent events
// sampled under a shared cap. Resolve also calls
// MarkGpuWritten, so a resolve appears in both censuses;
// decode must not double-count it as independent compute
// evidence.
struct PanelTraceOut331BypassState {
	uint64_t episode          = 0;
	uint64_t copydepth_ep     = 0;
	uint64_t copydepth_session = 0;
	uint64_t resolve_ep       = 0;
	uint64_t resolve_session  = 0;
	uint64_t exact_ep         = 0;
	PanelTraceOut331Registry<kPanelOut331CacheDistinctCap,
	                         kPanelOut331CacheTableSize>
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
	PanelTraceOut331Registry<kPanelOut331CacheDistinctCap,
	                         kPanelOut331CacheTableSize>::Offer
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
			return PanelTraceOut331Registry<
			    kPanelOut331CacheDistinctCap,
			    kPanelOut331CacheTableSize>::Offer::Repeat;
		}
		++exact_ep;
		return registry.OfferSig(
		    ep, sig, false, false, false, 0, -1, -1,
		    kPanelOut331BypassLogCapEpisode,
		    kPanelOut331BypassLogCapEpisode, 0,
		    kPanelOut331BypassLogCapSession, occ_out);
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
