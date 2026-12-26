#pragma once
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/gpw/internal/gpw_forces.cuh"

namespace ATV::cuda::gpw::internal {
namespace {
// One thread owns one sparse grid point. Reproduce the legacy compact-basis
// triangular contraction, including its exact screened chi support and order.
__global__ void compact_density_kernel(DeviceCbgView cbg, int nb,
                                       const double* P, double* rho) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= cbg.n_active)
        return;
    const auto start = cbg.off[a], end = cbg.off[a + 1];
    double total = 0;
    for (auto i = start; i < end; ++i) {
        const int u = cbg.fu[i];
        const double value = cbg.fv[i];
        const double* row = P + static_cast<std::size_t>(u) * nb;
        total += value * value * row[u];
        double upper = 0;
        for (auto j = i + 1; j < end; ++j)
            upper += row[cbg.fu[j]] * cbg.fv[j];
        total += 2 * value * upper;
    }
    rho[cbg.gidx[a]] = total;
}

void compact_density(DeviceCbgView grid, int nb, const double* density,
                     double* rho, cudaStream_t stream) {
    ATV_CUDA_CHECK(cudaMemsetAsync(rho, 0, grid.npts * sizeof(double), stream));
    if (grid.n_active) {
        compact_density_kernel<<<(grid.n_active + 255) / 256, 256, 0, stream>>>(
            grid, nb, density, rho);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace
} // namespace ATV::cuda::gpw::internal
