#pragma once
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/gpw/internal/gpw_forces.cuh"
#include "scatter_sum.cuh"
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>

namespace ATV::cuda::gpw::internal
{
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): each file that includes these kernels needs its own
namespace
{
// A warp shares one point. Lanes read adjacent entries of its screened
// basis and contract distinct columns of the upper triangle.
constexpr int compact_warps = 8;
__global__ void compact_density_kernel(DeviceCbgView cbg, int nb, const double* P, double* rho)
{
    const int a = blockIdx.x * compact_warps + threadIdx.y;
    if (a >= cbg.n_active)
        return;
    const auto start = cbg.off[a];
    const auto end = cbg.off[a + 1];
    using Reduce = cub::WarpReduce<double, 32>;
    __shared__ Reduce::TempStorage scratch[compact_warps];
    double total = 0;
    for (auto j = start + threadIdx.x; j < end; j += 32)
    {
        const int v = cbg.fu[j];
        const double value = cbg.fv[j];
        double upper = 0;
        for (auto i = start; i < j; ++i)
            upper += P[cbg.fu[i] * nb + v] * cbg.fv[i];
        total += value * (value * P[v * nb + v] + 2 * upper);
    }
    total = Reduce(scratch[threadIdx.y]).Sum(total);
    if (threadIdx.x == 0)
        rho[cbg.gidx[a]] = total;
}
// Scatter one screened outer product per active grid point. Accumulate
// one triangle so both projections see exactly the same symmetric matrix.
__global__ void compact_potential_kernel(DeviceCbgView cbg, int nb, double weight, const double* veff, ScatterSum V)
{
    const int a = blockIdx.x * compact_warps + threadIdx.y;
    if (a >= cbg.n_active)
        return;
    const double vw = weight * veff[cbg.gidx[a]];
    const auto start = cbg.off[a];
    const auto end = cbg.off[a + 1];
    for (auto j = start + threadIdx.x; j < end; j += 32)
    {
        const int v = cbg.fu[j];
        const double vj = vw * cbg.fv[j];
        for (auto i = start; i <= j; ++i)
        {
            const int u = cbg.fu[i];
            V.add(min(u, v) + nb * max(u, v), vj * cbg.fv[i]);
        }
    }
}

__global__ void complete_symmetric_kernel(int nb, double* V)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nb * nb && i % nb > i / nb)
        V[i] = V[(i % nb) * nb + i / nb];
}

} // namespace
} // namespace ATV::cuda::gpw::internal
