#pragma once

#include "atomiverse/cuda/device/launch.cuh"

namespace ATV::cuda::gpw::internal
{

// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): each file that includes these kernels needs its own
namespace
{
// Each block owns a disjoint group and leaves its sum in the group's
// first slot. The next launch reads only those slots, with no extra scratch.
template <int Threads>
__global__ void sum_grid_groups(const double* partial, int count, size_t stride, double weight, double* output)
{
    using Sum = cub::BlockReduce<double, Threads>;
    __shared__ typename Sum::TempStorage storage;
    const int index = blockIdx.x * Threads + threadIdx.x;
    const double value = index < count ? partial[index * stride] : 0.;
    const double total = Sum(storage).Sum(value);
    if (threadIdx.x == 0)
        output[index * stride] = weight * total;
}

template <int Threads>
void finish_grid_energy(double* partial, int count, double weight, cudaStream_t stream, double* result = nullptr)
{
    size_t stride = 1;
    do
    {
        const int blocks = grid_size(count, Threads);
        sum_grid_groups<Threads><<<blocks, Threads, 0, stream>>>(partial, count, stride, blocks == 1 ? weight : 1.,
                                                                 blocks == 1 && result ? result : partial);
        count = blocks;
        stride *= Threads;
    } while (count > 1);
}
} // namespace

} // namespace ATV::cuda::gpw::internal
