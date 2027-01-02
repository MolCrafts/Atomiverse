/// @file cuda/semiempirical/gfn1_spin_curvature.cu
/// @brief Chebyshev correction to the fixed-spin Newton step.
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_spin_response.cuh"

namespace ATV::cuda::semiempirical::internal
{
namespace
{
__global__ void projected_shift(int n, const int* shell, const double* shift, const double* sc, double* scaled)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n * n)
        scaled[k] = shift[shell[k % n]] * sc[k];
}

__device__ double slope(double f) { return f * (f - 1.); }

// Trace conservation fixes the first-order chemical potential of each spin.
__global__ void chemical_shifts(int n, const double* h, const double* alpha, const double* beta, double* mu)
{
    const auto* occ = blockIdx.x ? beta : alpha;
    using Pair = ::cuda::std::array<double, 2>;
    Pair pair{};
    for (int i = threadIdx.x; i < n; i += kDefaultBlock)
    {
        const double w = slope(occ[i]);
        pair[0] += w;
        pair[1] += w * h[i * (n + 1)];
    }
    using Sum = cub::BlockReduce<Pair, kDefaultBlock>;
    __shared__ Sum::TempStorage buffer;
    const auto sums = Sum(buffer).Reduce(pair, SumComponents<double, 2>{});
    if (!threadIdx.x)
    {
        mu[blockIdx.x] = sums[0] != 0. ? sums[1] / sums[0] : 0.;
        mu[blockIdx.x + 2] = sums[0];
    }
}

__device__ double divided(double a, double b, double gap, double width)
{
    return fabs(gap) < 1e-6 * width ? .5 * (slope(a) + slope(b)) / width : (a - b) / gap;
}

__global__ void linear_density(int n, double width, const double* eps, const double* alpha, const double* beta,
                               const double* mu, const double* projected, double* h, double* density)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * n)
        return;
    const int i = k % n;
    const int j = k / n;
    const double v = .5 * (projected[k] + projected[i * n + j]);
    h[k] = v;
    const double gap = eps[i] - eps[j];
    density[k] = divided(alpha[i], alpha[j], gap, width) * (i == j ? v - mu[0] : v) +
                 divided(beta[i], beta[j], gap, width) * (i == j ? v - mu[1] : v);
}

// f[e_i,e_k,e_i] is the repeated-node second divided difference of f.
// At a triple node it becomes f''/2.
__device__ double repeated(double a, double b, double gap, double width)
{
    if (fabs(gap) < 1e-5 * width)
        return .5 * slope(a) * (2. * a - 1.) / (width * width);
    return ((b - a) / gap - slope(a) / width) / gap;
}

// D2 = sum_k f[e_i,e_k,e_j] B_ik B_kj, B = H1 - mu1 I.
// For distinct end points use [H0,D2]=[D1,H1], one matrix product for
// both spins. At coincidence take the limit separately for each trace.
__global__ void quadratic_density(int n, double width, const double* eps, const double* alpha, const double* beta,
                                  const double* mu, const double* h, const double* product, double* density,
                                  double* trace)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * n)
        return;
    const int i = k % n;
    const int j = k / n;
    const double gap = eps[i] - eps[j];
    if (fabs(gap) > 1e-6 * width)
    {
        density[k] = (product[k] - product[i * n + j]) / gap;
        return;
    }
    double total = 0.;
    for (int spin = 0; spin < 2; ++spin)
    {
        const auto* occ = spin ? beta : alpha;
        double value = 0.;
        for (int l = 0; l < n; ++l)
        {
            const double a = h[i * n + l] - (i == l ? mu[spin] : 0.);
            const double b = h[j * n + l] - (j == l ? mu[spin] : 0.);
            const double weight = repeated(occ[i], occ[l], eps[l] - eps[i], width);
            value += a * b * weight;
        }
        if (i == j)
            atomicAdd(trace + spin, value);
        total += value;
    }
    density[k] = total;
}

__global__ void conserve(int n, const double* alpha, const double* beta, const double* mu, const double* trace,
                         double* density)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const double a = mu[2] != 0. ? slope(alpha[i]) * trace[0] / mu[2] : 0.;
        const double b = mu[3] != 0. ? slope(beta[i]) * trace[1] / mu[3] : 0.;
        density[i * (n + 1)] -= a + b;
    }
}

__global__ void curvature(int n, Gfn1Shells layout, const int* offsets, const double* sc, const double* cd,
                          const double* step, const double* cubic, const double* negative_chi, double* rhs)
{
    const int i = blockIdx.x;
    double total = 0.;
    for (int j = threadIdx.x; j < n; j += kDefaultBlock)
    {
        for (int k = offsets[i]; k < offsets[i + 1]; ++k)
            total += sc[j * n + k] * cd[j * n + k];
    }
    // The second-order potential from the on-site cubic energy.
    const int m = layout.count;
    for (int j = threadIdx.x; j < m; j += kDefaultBlock)
    {
        const int a = layout.atom[j];
        double dq = 0.;
        for (int l = layout.first[a]; l < layout.first[a + 1]; ++l)
            dq += step[l];
        total -= negative_chi[i * m + j] * cubic[a] * dq * dq;
    }
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Sum::TempStorage buffer;
    total = Sum(buffer).Sum(total);
    if (!threadIdx.x)
        rhs[i] = total;
}

// Use the local expansion only while its terms decrease in norm.
__global__ void correct_step(int m, double* step, const double* change)
{
    using Pair = ::cuda::std::array<double, 2>;
    Pair pair{};
    for (int i = threadIdx.x; i < m; i += kDefaultBlock)
    {
        pair[0] += step[i] * step[i];
        pair[1] += change[i] * change[i];
    }
    using Sum = cub::BlockReduce<Pair, kDefaultBlock>;
    __shared__ Sum::TempStorage buffer;
    __shared__ bool accept;
    const auto norms = Sum(buffer).Reduce(pair, SumComponents<double, 2>{});
    if (!threadIdx.x)
        accept = norms[1] < norms[0];
    __syncthreads();
    if (accept)
    {
        for (int i = threadIdx.x; i < m; i += kDefaultBlock)
            step[i] += change[i];
    }
}
} // namespace

void Gfn1SpinResponse::correct(cublasHandle_t blas, cudaStream_t stream, const int* offsets, const int* shell,
                               const double* cubic, const double* c, const double* sc, const double* eps,
                               const double* alpha, const double* beta)
{
    const int size = n_ * n_;
    auto* h = work_.data().get();
    auto* projected = h + size;
    auto* density = projected + size;
    auto* product = density + size;
    auto* shift = product + size;
    auto* mu = shift + n_;
    auto* trace = mu + 4;
    const double one = 1.;
    const double zero = 0.;
    auto* dq = step_.data().get();
    check_blas(cublasDgemv(blas, CUBLAS_OP_N, m_, m_, &one, potential_.data().get(), m_, dq, 1, &zero, shift, 1));
    projected_shift<<<grid_size(size), kDefaultBlock, 0, stream>>>(n_, shell, shift, sc, h);
    check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_, n_, n_, &one, c, n_, h, n_, &zero, projected, n_));
    chemical_shifts<<<2, kDefaultBlock, 0, stream>>>(n_, projected, alpha, beta, mu);
    linear_density<<<grid_size(size), kDefaultBlock, 0, stream>>>(n_, width_, eps, alpha, beta, mu, projected, h,
                                                                  density);
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n_, n_, n_, &one, density, n_, h, n_, &zero, product, n_));
    ATV_CUDA_CHECK(cudaMemsetAsync(trace, 0, 2 * sizeof(double), stream));
    quadratic_density<<<grid_size(size), kDefaultBlock, 0, stream>>>(n_, width_, eps, alpha, beta, mu, h, product,
                                                                     density, trace);
    conserve<<<grid_size(n_), kDefaultBlock, 0, stream>>>(n_, alpha, beta, mu, trace, density);
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n_, n_, n_, &one, c, n_, density, n_, &zero, product, n_));
    auto* change = correction_.data().get();
    curvature<<<m_, kDefaultBlock, 0, stream>>>(n_, layout_, offsets, sc, product, dq, cubic,
                                                negative_chi_.data().get(), change);
    backsolve(blas, 2);
    correct_step<<<1, kDefaultBlock, 0, stream>>>(m_, dq, change);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
