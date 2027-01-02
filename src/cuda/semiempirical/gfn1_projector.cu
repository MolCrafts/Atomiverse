/// @file cuda/semiempirical/gfn1_projector.cu
/// @brief Trace-correcting density estimates for the early GFN1 charge iterations.
#include "gfn1_workspace.cuh"

#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include <type_traits>

namespace ATV::cuda::semiempirical::gfn1
{
// Niklasson, Phys. Rev. B 66, 155115 (2002). An incomplete projection is
// only a charge guess. The final SCC stage always solves the thermal problem.
namespace
{
__global__ void radius_bound(int n, const double* h, Projection* projection)
{
    double norm = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        norm += fabs(h[i + n * blockIdx.x]);
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Sum::TempStorage tmp;
    const double bound = Sum(tmp).Sum(norm);
    if (!threadIdx.x)
        atomic_max_nonneg(&projection->radius, bound);
}

template <typename T>
__global__ void seed(int n, const double* h, T* x, Projection* projection)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    const bool diagonal = i % (n + 1) == 0;
    const double radius = projection->radius;
    x[i] = static_cast<T>(0.5 * (static_cast<double>(diagonal) - (radius > 0. ? h[i] / radius : 0.)));
    if (diagonal)
        atomicAdd(projection->trace, static_cast<double>(x[i]));
}

// Alternate polynomials close to the target trace to avoid amplifying roundoff.
template <typename T>
__device__ bool lower_trace(double delta, int step)
{
    constexpr double noise = std::is_same_v<T, float> ? 1e-4 : 1e-11;
    return fabs(delta) < noise ? (step & 1) : delta > 0;
}

// Read only the triangle written by SYRK. The next iterate must be symmetric
// even if the two triangles of a dense product would round differently.
template <typename T>
__global__ void project(int n, int occupied, int step, T* x, const T* square, Projection* projection, double* density)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    const int row = i % n;
    const int col = i / n;
    const T a = x[i];
    const T b = square[row >= col ? i : col + row * n];
    const double delta = projection->trace[step] - occupied;
    const bool lower = lower_trace<T>(delta, step);
    const T y = lower ? b : 2 * a - b;
    x[i] = y;
    if (row == col)
        atomicAdd(projection->trace + step + 1, static_cast<double>(y));
    if (step + 1 == Projection::steps)
    {
        const double defect = fabs(static_cast<double>(b - a));
        if (!isfinite(defect) || defect > 1e-4)
            atomicExch(&projection->defect, 1);
        density[i] = isfinite(y) ? 2. * static_cast<double>(y) : 0.;
    }
}
// Perturbed projection with the same polynomial sequence as the FP64
// reference. Subtract the two Hamiltonians before casting so the precision
// of the change scales with the size of the charge update.
__global__ void seed_change(int n, const double* h, const double* reference, float* x, float* delta, float* middle,
                            Projection* projection)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    if (!i)
        projection->trace_change = 0.;
    const double scale = projection->radius > 0. ? 0.5 / projection->radius : 0.;
    x[i] = static_cast<float>(0.5 * static_cast<double>(i % (n + 1) == 0) - scale * reference[i]);
    delta[i] = static_cast<float>(scale * (reference[i] - h[i]));
    middle[i] = x[i] + 0.5f * delta[i];
}

// (X+D)^2 - X^2 = M D + (M D)^T for M = X + D/2 and symmetric X,D.
// Keep the quadratic term even as the shift becomes small.
__global__ void project_change(int n, int occupied, int step, float* x, float* delta, float* middle,
                               const float* square, const float* product, const double* reference, double* density,
                               Projection* projection)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    const int row = i % n;
    const int col = i / n;
    const int j = col + row * n;
    const bool lower = lower_trace<double>(projection->trace[step] - occupied, step);
    const float a = square[row >= col ? i : j];
    const float b = product[i] + product[j];
    const float d = lower ? b : 2 * delta[i] - b;
    if (step + 1 == Projection::steps)
    {
        if (!isfinite(d) || fabsf(b - delta[i]) > 1e-7f)
            atomicExch(&projection->defect, 1);
        if (row == col)
            atomicAdd(&projection->trace_change, static_cast<double>(d));
        density[i] = isfinite(d) ? reference[i] + 2. * d : 0.;
    }
    else
    {
        x[i] = lower ? a : 2 * x[i] - a;
        delta[i] = d;
        middle[i] = x[i] + 0.5f * d;
    }
}

template <typename T>
void project_density(cublasHandle_t blas, int n, int occupied, const double* h, T* x, T* square, double* density,
                     Projection* projection, cudaStream_t stream)
{
    ATV_CUDA_CHECK(cudaMemsetAsync(projection, 0, sizeof(Projection), stream));
    radius_bound<<<n, kDefaultBlock, 0, stream>>>(n, h, projection);
    const int grid = grid_size(n * n);
    seed<<<grid, kDefaultBlock, 0, stream>>>(n, h, x, projection);
    const T one = 1.;
    const T zero = 0.;
    for (int step = 0; step < Projection::steps; ++step)
    {
        if constexpr (std::is_same_v<T, double>)
        {
            check_blas(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, x, n, &zero, square, n));
        }
        else
        {
            check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, x, n, x, n, &zero, square, n));
        }
        project<<<grid, kDefaultBlock, 0, stream>>>(n, occupied, step, x, square, projection, density);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace
} // namespace ATV::cuda::semiempirical::gfn1

namespace ATV::cuda::semiempirical
{
void internal::Gfn1Workspace::predict(cudaStream_t stream)
{
    // The eigenvectors and coefficients are scratch until diagonalization.
    const int pairs = static_cast<int>(n_alpha);
    const int n = s.n;
    auto* projection = &s.state->projection;
    auto* values = reinterpret_cast<float*>(u);
    auto* square = reinterpret_cast<float*>(c);
    if (loop.spectrum_step() == gfn1::SpectrumStep::coarse)
    {
        gfn1::project_density(blas, n, pairs, orth, values, square, w, projection, stream);
    }
    else if (loop.spectrum_step() == gfn1::SpectrumStep::reference)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(reference_h, orth, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
        gfn1::project_density(blas, n, pairs, orth, u, c, w, projection, stream);
    }
    else
    {
        auto* delta = reinterpret_cast<float*>(h);
        auto* middle = reinterpret_cast<float*>(tmp);
        auto* change = reinterpret_cast<float*>(p);
        const int blocks = grid_size(n * n);
        gfn1::seed_change<<<blocks, kDefaultBlock, 0, stream>>>(n, orth, reference_h, values, delta, middle,
                                                                projection);
        const float one = 1.f;
        const float zero = 0.f;
        for (int step = 0; step < gfn1::Projection::steps; ++step)
        {
            check_blas(
                cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, values, n, values, n, &zero, square, n));
            check_blas(
                cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, middle, n, delta, n, &zero, change, n));
            gfn1::project_change<<<blocks, kDefaultBlock, 0, stream>>>(n, pairs, step, values, delta, middle, square,
                                                                       change, w, orth, projection);
        }
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    product(x, loop.spectrum_step() == gfn1::SpectrumStep::refine ? orth : w, tmp);
    product(tmp, x, p, CUBLAS_OP_N, CUBLAS_OP_T);
}
} // namespace ATV::cuda::semiempirical
