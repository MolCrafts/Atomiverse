#pragma once

#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <atomiverse/cuda/device/compat/cooperative_groups/reduce.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstdint>

namespace ATV::cuda::warp
{

#ifdef ATV_GPU_HIP
using Mask = unsigned long long;
__device__ __forceinline__ int hardware_width() { return warpSize; }
#else
using Mask = unsigned;
__device__ __forceinline__ constexpr int hardware_width() { return 32; }
#endif

inline constexpr int kSubgroupSize = 32;
using SubgroupMask = std::uint32_t;
inline constexpr SubgroupMask kFullSubgroup = ~SubgroupMask{0};

__device__ __forceinline__ auto subgroup()
{
    return cooperative_groups::tiled_partition<kSubgroupSize>(cooperative_groups::this_thread_block());
}

__device__ __forceinline__ int subgroup_offset()
{
#ifdef ATV_GPU_HIP
    return (threadIdx.x % hardware_width()) & ~(kSubgroupSize - 1);
#else
    return 0;
#endif
}

/// @brief Rank of the calling lane in its subgroup.
__device__ __forceinline__ int lane() { return static_cast<int>(threadIdx.x % kSubgroupSize); }

__device__ __forceinline__ Mask subgroup_mask() { return Mask{kFullSubgroup} << subgroup_offset(); }

__host__ __device__ constexpr int subgroups_per_block(int block) { return (block + kSubgroupSize - 1) / kSubgroupSize; }

__host__ __device__ constexpr SubgroupMask lane_bit(int lane) { return SubgroupMask{1} << lane; }

template <class T>
__device__ __forceinline__ T shuffle(T value, int lane)
{
#ifdef ATV_GPU_HIP
    return __shfl_sync(subgroup_mask(), value, lane, kSubgroupSize);
#else
    return __shfl_sync(kFullSubgroup, value, lane);
#endif
}

// Every lane of the calling subgroup must execute the exchange. On HIP the
// subgroup width isolates the two clusters in a wavefront without a sync mask.
#ifdef ATV_GPU_HIP
template <class T>
__device__ __forceinline__ T shuffle_converged(T value, int lane)
{
    return __shfl(value, lane, kSubgroupSize);
}
#else
template <class T>
__device__ __forceinline__ T shuffle_converged(T value, int lane)
{
    return shuffle(value, lane);
}
#endif

template <class T>
__device__ __forceinline__ T shuffle_down(T value, int delta)
{
#ifdef ATV_GPU_HIP
    return __shfl_down_sync(subgroup_mask(), value, delta, kSubgroupSize);
#else
    return __shfl_down_sync(kFullSubgroup, value, delta);
#endif
}

/// @brief Shift down within groups of `width` lanes; the lanes of one group are converged.
template <class T>
__device__ __forceinline__ T shuffle_down(T value, int delta, int width)
{
#ifdef ATV_GPU_HIP
    return __shfl_down(value, delta, width);
#else
    const unsigned group = threadIdx.x % kSubgroupSize / width * width;
    return __shfl_down_sync(((1u << width) - 1) << group, value, delta, width);
#endif
}

/// @brief Exchange with the lane at `lane ^ offset`.
template <class T>
__device__ __forceinline__ T shuffle_xor(T value, int offset)
{
#ifdef ATV_GPU_HIP
    return __shfl_xor(value, offset, kSubgroupSize);
#else
    return __shfl_xor_sync(kFullSubgroup, value, offset);
#endif
}

__device__ __forceinline__ void sync()
{
#ifdef ATV_GPU_HIP
    subgroup().sync();
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ bool any(bool predicate)
{
    return __any_sync(subgroup_mask(), static_cast<int>(predicate)) != 0;
}

__device__ __forceinline__ SubgroupMask ballot(bool predicate)
{
    return static_cast<SubgroupMask>(__ballot_sync(subgroup_mask(), static_cast<int>(predicate)) >> subgroup_offset());
}

__device__ __forceinline__ int popcount(SubgroupMask mask) { return __popc(mask); }

__device__ __forceinline__ int first_set(SubgroupMask mask) { return __ffs(static_cast<int>(mask)); }

#ifdef ATV_GPU_HIP
template <class T>
struct Plus
{
    __device__ T operator()(T a, T b) const { return a + b; }
};
template <class T>
struct Min
{
    __device__ T operator()(T a, T b) const { return b < a ? b : a; }
};
template <class T>
struct Max
{
    __device__ T operator()(T a, T b) const { return a < b ? b : a; }
};
template <class T>
struct BitOr
{
    __device__ T operator()(T a, T b) const { return a | b; }
};
#else
template <class T>
using Plus = cooperative_groups::plus<T>;
template <class T>
using Min = cooperative_groups::less<T>;
template <class T>
using Max = cooperative_groups::greater<T>;
template <class T>
using BitOr = cooperative_groups::bit_or<T>;
#endif

template <class Group, class T, class Op>
__device__ __forceinline__ T reduce(const Group& subgroup, T value, Op op)
{
#ifdef ATV_GPU_HIP
    for (int delta = kSubgroupSize / 2; delta > 0; delta /= 2)
        value = op(value, __shfl_xor(value, delta, kSubgroupSize));
    return value;
#else
    return cooperative_groups::reduce(subgroup, value, op);
#endif
}

} // namespace ATV::cuda::warp
