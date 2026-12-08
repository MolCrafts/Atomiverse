#pragma once

#include "rebuild_gate.cuh"

#ifdef ATV_GPU_HIP
#include <hipcub/block/block_scan.hpp>

namespace ATV::cuda::md::nlist {

// Scan each contiguous block-sized chunk in order, carrying the sum across
// chunks. The two callers scan cluster counts, not per-atom data.
template <int Block>
__global__ void gated_exclusive_sum(const int* counts, int* offsets, int count,
                                     const int* rebuild_gate) {
    ATV_REBUILD_GATE_RETURN;
    using Scan = hipcub::BlockScan<int, Block>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ int carry;
    if (threadIdx.x == 0)
        carry = 0;
    __syncthreads();
    for (int base = 0; base < count; base += Block) {
        const int i = base + threadIdx.x;
        const int input = i < count ? counts[i] : 0;
        int offset;
        Scan(storage).ExclusiveSum(input, offset);
        if (i < count)
            offsets[i] = carry + offset;
        __syncthreads();
        if (threadIdx.x == Block - 1)
            carry += offset + input;
        __syncthreads();
    }
}

} // namespace ATV::cuda::md::nlist
#endif
