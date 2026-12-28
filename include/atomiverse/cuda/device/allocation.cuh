/// @file cuda/device/allocation.cuh
/// @brief cuda::device_malloc -- the engine's device allocation call, counted
///        per component build into the profile.
///
/// Every device allocation of the engine goes through `device_malloc`
/// (`cudaMalloc` underneath). While an `AllocationScope` is open on the
/// calling thread, each successful allocation adds one to its tally's
/// `count` and its size to `bytes`. `Backend::build_plan` opens one around
/// each component's `build()` and adds the tally to that component's site as
/// `Metric::allocations` / `Metric::allocation_bytes`. Scopes nest: a closed
/// scope adds its tally to the one it interrupted, so a nested driver slot's
/// site includes the allocations of the plan it builds (as its time includes
/// the nested sites). Allocations of libraries (CUB temporaries, cuFFT plans,
/// thrust containers) are not seen.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ATV
{
namespace cuda
{

/// @brief Device allocations counted while an `AllocationScope` was open.
struct AllocationTally
{
    std::uint64_t count = 0; ///< successful allocations
    std::uint64_t bytes = 0; ///< bytes requested by them [B]
};

namespace detail
{
/// The tally of the innermost open scope on this thread, or null.
inline thread_local AllocationTally* allocation_tally = nullptr;
} // namespace detail

/// @brief Allocate `bytes` of device memory (`cudaMalloc`), counted into the
///        open `AllocationScope` of this thread.
/// @param ptr Receives the device address.
/// @param bytes Size [B].
/// @return The `cudaMalloc` status.
template <typename T>
cudaError_t device_malloc(T** ptr, std::size_t bytes)
{
    const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (status == cudaSuccess && detail::allocation_tally)
    {
        ++detail::allocation_tally->count;
        detail::allocation_tally->bytes += bytes;
    }
    return status;
}

/// @brief RAII: counts this thread's `device_malloc` calls into `tally`
///        until destroyed, then adds `tally` to the scope it interrupted.
class AllocationScope
{
  public:
    /// @brief Open the scope.
    /// @param tally Destination (outlives the scope).
    explicit AllocationScope(AllocationTally& tally) noexcept : tally_(tally), outer_(detail::allocation_tally)
    {
        detail::allocation_tally = &tally_;
    }
    ~AllocationScope()
    {
        detail::allocation_tally = outer_;
        if (outer_)
        {
            outer_->count += tally_.count;
            outer_->bytes += tally_.bytes;
        }
    }
    AllocationScope(const AllocationScope&) = delete;
    AllocationScope& operator=(const AllocationScope&) = delete;

  private:
    AllocationTally& tally_;
    AllocationTally* outer_;
};

} // namespace cuda
} // namespace ATV
