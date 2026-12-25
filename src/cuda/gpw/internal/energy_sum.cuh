#pragma once

#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"

namespace ATV::cuda::gpw::internal {
namespace {
// A fixed second reduction replaces scheduling-dependent FP64 block atomics.
// The result can overwrite the first partial once the whole block has read it.
constexpr int energy_threads = 256;
using EnergyBlock = cub::BlockReduce<double, energy_threads>;

__global__ void finish_energy(const double* partial, long count, double weight,
                              double* out) {
    double local = 0;
    for (long i = threadIdx.x; i < count; i += blockDim.x)
        local += partial[i];
    __shared__ EnergyBlock::TempStorage temp;
    const double sum = EnergyBlock(temp).Sum(local);
    if (threadIdx.x == 0)
        *out = weight * sum;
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
