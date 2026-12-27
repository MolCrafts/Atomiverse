#pragma once

#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"

namespace ATV::cuda::gpw::internal {
namespace {
constexpr int energy_threads = 256;
using EnergyBlock = cub::BlockReduce<double, energy_threads>;

// Each pass reduces up to energy_threads inputs per block. Intermediate
// levels follow the original partials. Only the final store may alias them.
constexpr long energy_storage(long count) {
    long size = count;
    while (count > energy_threads) {
        count = (count - 1) / energy_threads + 1;
        size += count;
    }
    return size;
}

__global__ void reduce_energy(const double* partial, long count, double weight,
                              double* out) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    __shared__ EnergyBlock::TempStorage temp;
    const double sum = EnergyBlock(temp).Sum(i < count ? partial[i] : 0.0);
    if (threadIdx.x == 0)
        out[blockIdx.x] = weight * sum;
}

inline void finish_energy(double* partial, long count, double weight,
                          double* out, cudaStream_t stream) {
    while (count > energy_threads) {
        const long blocks = (count - 1) / energy_threads + 1;
        reduce_energy<<<blocks, energy_threads, 0, stream>>>(
            partial, count, 1.0, partial + count);
        partial += count;
        count = blocks;
    }
    reduce_energy<<<1, energy_threads, 0, stream>>>(partial, count, weight,
                                                    out);
}

__global__ void energy_products(const double* a, const double* b, long n,
                                double* partial) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    __shared__ EnergyBlock::TempStorage temp;
    const double sum = EnergyBlock(temp).Sum(i < n ? a[i] * b[i] : 0.0);
    if (threadIdx.x == 0)
        partial[blockIdx.x] = sum;
}
} // namespace
} // namespace ATV::cuda::gpw::internal
