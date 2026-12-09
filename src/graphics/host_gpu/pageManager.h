#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <memory>

namespace Libs::Graphics {

enum class PageFaultAccess { Read, Write, Execute, Unknown };

// Result of PageManager::TryCopyGuestBytes (NHL27HOSTBUF probe v4.5). Budget is never
// returned by PageManager itself: the v4.6 probe budget layer in bufferCache.cpp returns
// it when the per-frame copy budget is exhausted (inconclusive, like Busy).
enum class GuestCopyResult { Copied, Protected, Busy, TooBig, Budget };

// KYTY_PERF_STATS diagnostics: page-protection changes and GPU-tracking faults.
struct ProtectStats {
	static void Count(uint64_t bytes) noexcept;
	static void CountFault(bool write) noexcept;
	// KYTY_DBG_CP_READS: write faults per page (PrintFaultPages, every 2 s with NHL27PROTECT).
	static void NoteWriteFaultPage(uint64_t vaddr) noexcept;
	static void PrintFaultPages() noexcept;
	// Totals since start: protection calls, bytes, calls made on the GPU thread, read/write faults.
	static void Read(uint64_t& calls, uint64_t& bytes, uint64_t& gpu_calls, uint64_t& read_faults,
	                 uint64_t& write_faults) noexcept;
};

class HostCopyQueue;

class PageManager final {
public:
	// Deferred protection (execution thread, while it synchronizes CPU-dirty buffers for BDA):
	// pages that gain watchers are protected by the host copy thread, in queue order before the
	// copies queued after it, instead of by the calling thread (each protection call took about
	// 7.5 us, 8% of the execution thread). Writes before the protection are in those copies,
	// writes after it fault as before. Losing watchers (fault handling) stays immediate.
	class DeferredProtectionScope {
	public:
		explicit DeferredProtectionScope(HostCopyQueue* queue) noexcept;
		~DeferredProtectionScope();
		KYTY_CLASS_NO_COPY(DeferredProtectionScope);

	private:
		HostCopyQueue* m_previous;
	};
	// Whether the calling thread defers protection (its guest-data copies must then go through
	// the host copy queue, or wait for it).
	[[nodiscard]] static bool DeferringProtection() noexcept;

	PageManager();
	// The owner must stop all PageManager callers before destruction.
	~PageManager();

	KYTY_CLASS_NO_COPY(PageManager);

	[[nodiscard]] uint64_t GetPageSize() const;
	// Whether cache tracking currently restricts access to the page holding vaddr.
	[[nodiscard]] bool IsWatched(uint64_t vaddr) const;
	// Whether reads of the page holding vaddr fault (it holds GPU-written bytes not downloaded).
	[[nodiscard]] bool IsReadWatched(uint64_t vaddr) const;
	// Atomically copies [vaddr, vaddr + size) into out when no page of the range is
	// read-watched: the region guard(s) that watcher updates take (UpdateRegionWatchersLocked
	// and ApplyStale apply Protect() under the same guard) are held across the watcher check
	// and the copy, so the copy can never fault. Try-lock semantics: a contended guard
	// returns Busy instead of spinning; size > cap returns TooBig. NHL27HOSTBUF probe v4.5:
	// the probe hashes the copy, never the guest range directly.
	[[nodiscard]] GuestCopyResult TryCopyGuestBytes(uint64_t vaddr, uint64_t size, uint8_t* out,
	                                                uint64_t cap);

	template <bool track>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size);
	template <bool track, bool is_read = false>
	void UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask);

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
