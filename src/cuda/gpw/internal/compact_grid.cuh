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

// The adjoint uses the same coalesced, ascending AO indices as the density.
// A block visits its points in order. Within each point every upper-triangle
// entry has one writer. Unordered atomic sums perturb near-dependent DIIS.
__global__ void compact_partial(DeviceCbgView grid, int nb, double weight,
                                const double* potential, double* parts) {
    const long c = blockIdx.x;
    const long end = (c + 1) * grid.n_active / gridDim.x;
    double* part = parts + c * nb * nb;
    for (long a = c * grid.n_active / gridDim.x; a < end; ++a) {
        const auto start = grid.off[a], count = grid.off[a + 1] - start;
        const double vw = potential[grid.gidx[a]] * weight;
        for (auto i = start + threadIdx.y; i < start + count; i += blockDim.y) {
            const auto row = static_cast<std::size_t>(grid.fu[i]) * nb;
            const double v = vw * grid.fv[i];
            for (auto j = i + threadIdx.x; j < start + count; j += blockDim.x)
                part[row + grid.fu[j]] += v * grid.fv[j];
        }
        __syncthreads();
    }
}

__global__ void fold_potential(int nb, int chunks, const double* parts,
                               double* matrix) {
    const auto i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto n = static_cast<std::size_t>(nb) * nb;
    if (i >= n || i / nb > i % nb)
        return;
    double sum = 0;
    for (int c = 0; c < chunks; ++c)
        sum += parts[c * n + i];
    matrix[i] = sum;
    matrix[(i % nb) * nb + i / nb] = sum;
}

inline void compact_potential(DeviceCbgView grid, int nb, double weight,
                              const double* potential, int chunks,
                              double* parts, double* matrix,
                              cudaStream_t stream) {
    const auto n = static_cast<std::size_t>(nb) * nb;
    if (chunks) {
        ATV_CUDA_CHECK(
            cudaMemsetAsync(parts, 0, chunks * n * sizeof(double), stream));
        compact_partial<<<chunks, dim3(16, 8), 0, stream>>>(grid, nb, weight,
                                                            potential, parts);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    fold_potential<<<(n + 255) / 256, 256, 0, stream>>>(nb, chunks, parts,
                                                        matrix);
    ATV_CUDA_CHECK(cudaGetLastError());
}

} // namespace
} // namespace ATV::cuda::gpw::internal
