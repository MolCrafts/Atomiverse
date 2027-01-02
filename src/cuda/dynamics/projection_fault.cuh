/// @file cuda/dynamics/projection_fault.cuh
/// @brief Shared fault gate for independent constraint projections.
#pragma once

#include <atomiverse/cuda/device/compat/cuda/atomic.h>

#include "atomiverse/cuda/frame/frame.cuh"

namespace ATV::cuda::md
{

// Independent projection threads can raise kConstraint concurrently,
// including on the other graph branch. Only the flag itself is needed.
// Do not use this nonuniform gate around a grid or block barrier.
__device__ __forceinline__ bool projection_frozen(ForceFault* fault)
{
    if (!fault)
        return false;
#ifdef ATV_GPU_HIP
    return __hip_atomic_load(&fault->kinds, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0;
#else
    ::cuda::atomic_ref<unsigned, ::cuda::thread_scope_device> kinds(fault->kinds);
    return kinds.load(::cuda::memory_order_relaxed) != 0;
#endif
}

} // namespace ATV::cuda::md
