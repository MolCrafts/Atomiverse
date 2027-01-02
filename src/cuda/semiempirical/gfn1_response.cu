/// @file cuda/semiempirical/gfn1_response.cu
/// @brief Fixed-count first-order Fermi density in the reference orbital basis.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_response.cuh"

namespace ATV::cuda::semiempirical::internal
{
namespace
{
// Occupations include both spins. The chemical potential shift is the
// weighted mean of the orbital shifts, so Tr(delta D) vanishes.
__device__ double susceptibility(double f) { return f * (1. - 0.5 * f); }

__global__ void response_trace(int n, const double* occ, const double* projected, double* moments)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    using Pair = ::cuda::std::array<double, 2>;
    using Reduction = cub::BlockReduce<Pair, kDefaultBlock>;
    __shared__ Reduction::TempStorage storage;
    Pair local{};
    if (i < n)
    {
        local[0] = susceptibility(occ[i]);
        local[1] = local[0] * projected[i * (n + 1)];
    }
    const auto sum = Reduction(storage).Reduce(local, SumComponents<double, 2>{});
    if (!threadIdx.x)
    {
        atomicAdd(moments, sum[0]);
        atomicAdd(moments + 1, sum[1]);
    }
}

// In the orbital basis delta H is the symmetric part of (SC)^T delta V C.
// Apply the divided difference of f, using its derivative at degeneracy.
__global__ void response_matrix(int n, double width, const double* eps, const double* occ, const double* projected,
                                const double* moments, double* density)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * n)
        return;
    const int i = k % n;
    const int j = k / n;
    if (i == j)
    {
        const double mu = moments[0] > 0 ? moments[1] / moments[0] : 0.;
        density[k] = occ[i] - susceptibility(occ[i]) * (projected[k] - mu) / width;
    }
    else if (i > j)
    {
        const double gap = eps[i] - eps[j];
        const double slope = gap < 1e-6 * width ? -0.5 * (susceptibility(occ[i]) + susceptibility(occ[j])) / width
                                                : (occ[i] - occ[j]) / gap;
        const int other = i * n + j;
        density[k] = density[other] = 0.5 * (projected[k] + projected[other]) * slope;
    }
}
} // namespace

void fermi_response(int n, double width, const double* eps, const double* occ, const double* projected, double* moments,
                    double* density, cudaStream_t stream)
{
    ATV_CUDA_CHECK(cudaMemsetAsync(moments, 0, 2 * sizeof(double), stream));
    response_trace<<<grid_size(n), kDefaultBlock, 0, stream>>>(n, occ, projected, moments);
    response_matrix<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(n, width, eps, occ, projected, moments, density);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
