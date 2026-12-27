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
// Scatter one screened outer product per active grid point. Accumulate
// one triangle so both projections see exactly the same symmetric matrix.
__global__ void compact_potential_kernel(DeviceCbgView cbg, int nb,
                                         double weight, const double* veff,
                                         double* V) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= cbg.n_active)
        return;
    const double vw = weight * veff[cbg.gidx[a]];
    const auto end = cbg.off[a + 1];
    for (auto i = cbg.off[a]; i < end; ++i) {
        const double vi = vw * cbg.fv[i];
        for (auto j = i; j < end; ++j) {
            const int u = cbg.fu[i], v = cbg.fu[j];
            atomicAdd(V + min(u, v) + nb * max(u, v), vi * cbg.fv[j]);
        }
    }
}

__global__ void complete_symmetric_kernel(int nb, double* V) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nb * nb && i % nb > i / nb)
        V[i] = V[(i % nb) * nb + i / nb];
}

} // namespace
} // namespace ATV::cuda::gpw::internal
