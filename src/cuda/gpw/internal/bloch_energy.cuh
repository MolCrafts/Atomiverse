#pragma once

#include "atomiverse/cuda/device/error.cuh"
#include "grid_energy.cuh"

namespace ATV::cuda::gpw::internal {

// One entry per spin and k point. All matrices use interleaved column-major
// complex storage. The physical quadrature weight retains its sign.
struct BlochTerm {
    const double2 *density, *kinetic, *nonlocal;
    double weight;
};

namespace {
__global__ void bloch_partials(const BlochTerm* terms, int elements, int tiles,
                               double* partial) {
    using Pair = ::cuda::std::array<double, 2>;
    using Reduce = cub::BlockReduce<Pair, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage storage;
    const int i = (blockIdx.x % tiles) * kDefaultBlock + threadIdx.x;
    const auto term = terms[blockIdx.x / tiles];
    Pair value{};
    if (i < elements) {
        const auto p = term.density[i];
        const auto t = term.kinetic[i];
        const auto v = term.nonlocal[i];
        // Re(conj(P) M) for both operators in a single density pass.
        value[0] = p.x * t.x + p.y * t.y;
        value[1] = p.x * v.x + p.y * v.y;
    }
    const auto sum = Reduce(storage).Reduce(value, SumComponents<double, 2>{});
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = term.weight * sum[0];
        partial[gridDim.x + blockIdx.x] = term.weight * sum[1];
    }
}

void bloch_energy(const BlochTerm* terms, int count, int elements,
                  double* partial, double* kinetic, double* nonlocal,
                  cudaStream_t stream) {
    const int tiles = grid_size(elements);
    const int blocks = count * tiles;
    bloch_partials<<<blocks, kDefaultBlock, 0, stream>>>(terms, elements, tiles,
                                                         partial);
    finish_grid_energy<kDefaultBlock>(partial, blocks, 1., stream, kinetic);
    finish_grid_energy<kDefaultBlock>(partial + blocks, blocks, 1., stream,
                                      nonlocal);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace
} // namespace ATV::cuda::gpw::internal
