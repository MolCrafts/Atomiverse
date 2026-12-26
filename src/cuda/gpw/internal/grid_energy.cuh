#pragma once

#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"

namespace ATV::cuda::gpw::internal {

// The SCF energy gate must not depend on the arrival order of grid blocks.
// Each lane owns a fixed subsequence. Only lane zero overwrites its own input.
template <int Threads>
__global__ void finish_grid_energy(double* partial, int count, double weight) {
    using Sum = cub::BlockReduce<double, Threads, cub::BLOCK_REDUCE_RAKING>;
    __shared__ typename Sum::TempStorage storage;
    double value = 0.0;
    for (int i = threadIdx.x; i < count; i += Threads)
        value += partial[i];
    const double total = Sum(storage).Sum(value);
    if (threadIdx.x == 0)
        partial[0] = weight * total;
}

} // namespace ATV::cuda::gpw::internal
