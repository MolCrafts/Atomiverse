/// @file cuda/semiempirical/gfn1_spin_response.cu
/// @brief Thermal Mulliken response and Newton correction for the GFN1 shell equations.
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_spin_response.cuh"

#include <cmath>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
// dH_ij/dV_s in the orbital basis is the symmetrized Mulliken transition
// population. The same matrix elements measure the change in N_s.
__device__ double population(int begin, int end, const double* c, const double* sc, int i, int j)
{
    double value = 0;
    for (int k = begin; k < end; ++k)
        value += c[i + k] * sc[j + k] + sc[i + k] * c[j + k];
    return 0.5 * value;
}

// In each spin channel, dmu/dV_s is the mean diagonal population with
// weights f(1-f). Centering on this mean projects out the count mode.
// A saturated spin channel has zero weight and needs no chemical potential.
__global__ void diagonal(int n, int m, double width, const int* offsets, const double* c, const double* sc,
                         const double* alpha, const double* beta, double* columns)
{
    const int shell = blockIdx.x;
    const auto* occ = blockIdx.y ? beta : alpha;
    auto* dst = columns + blockIdx.y * n * m + shell;
    using Moments = ::cuda::std::array<double, 2>;
    using Sum = cub::BlockReduce<Moments, kDefaultBlock>;
    __shared__ Sum::TempStorage storage;
    __shared__ double mean;
    Moments local{};
    for (int i = threadIdx.x; i < n; i += kDefaultBlock)
    {
        const double p = population(offsets[shell], offsets[shell + 1], c, sc, n * i, n * i);
        const double w = occ[i] * (1. - occ[i]);
        dst[i * m] = p;
        local[0] += w;
        local[1] += w * p;
    }
    const auto sum = Sum(storage).Reduce(local, SumComponents<double, 2>{});
    if (!threadIdx.x)
        mean = sum[0] > 0 ? sum[1] / sum[0] : 0.;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kDefaultBlock)
        dst[i * m] = (dst[i * m] - mean) * sqrt(occ[i] * (1. - occ[i]) / width);
}

// For i < j, (f_i - f_j) = f_i (1-f_j) (1-exp(-(eps_j-eps_i)/kT)).
// This divided difference has a finite limit even for exactly equal levels.
// Fold both orientations and both spin channels into one Gram column.
__global__ void transition_weights(int n, double width, const double* eps, const double* alpha, const double* beta,
                                   double* weights)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = k % n;
    const int j = k / n;
    if (j >= n || i >= j)
        return;
    const double gap = eps[j] - eps[i];
    const double ratio = gap > 0 ? -expm1(-gap / width) / gap : 1. / width;
    const double weight = alpha[i] * (1. - alpha[j]) + beta[i] * (1. - beta[j]);
    weights[k] = sqrt(2. * weight * ratio);
}

__global__ void transitions(int n, int m, const int* offsets, const double* c, const double* sc, const double* weights,
                            double* columns)
{
    const int i = blockIdx.y;
    const int j = blockIdx.z;
    const int shell = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= j || shell >= m)
        return;
    const double p = population(offsets[shell], offsets[shell + 1], c, sc, i * n, j * n);
    columns[(j * (j - 1) / 2 + i) * m + shell] = weights[j * n + i] * p;
}

__global__ void potential_derivative(Gfn1Shells layout, const double* gamma, const double* cubic, const double* q,
                                     const double* out, double* derivative, double* jacobian, double* rhs)
{
    const int m = layout.count;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m * m)
        return;
    const int i = k % m;
    const int j = k / m;
    const int a = layout.atom[i];
    // All shells on a site feel the same derivative of gamma3 * q_atom^2.
    double correction = 0.;
    if (a == layout.atom[j])
    {
        for (int l = layout.first[a]; l < layout.first[a + 1]; ++l)
            correction += 2. * cubic[a] * q[l];
    }
    derivative[k] = gamma[k] + correction;
    jacobian[k] = static_cast<double>(i == j);
    if (!j)
        rhs[i] = out[i] - q[i];
}

// Reject the whole trial if any component of the correction is invalid.
__global__ void validate_step(int m, const double* step, int* status)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && !isfinite(step[i]))
        atomicExch(status, -1);
}
} // namespace

Gfn1SpinResponse::Gfn1SpinResponse(int orbitals, Gfn1Shells layout, double width)
    : n_(orbitals), m_(layout.count), layout_(layout), width_(width)
{
    if (n_ < 1 || n_ > max_orbitals || m_ < 2 || m_ > n_ || !layout.first || !layout.atom || !(width > 0.) ||
        !std::isfinite(width))
        throw std::invalid_argument("GFN1: invalid thermal shell response dimensions or width");
    transitions_.resize(m_ * (n_ * (n_ + 3) / 2));
    negative_chi_.resize(m_ * m_);
    potential_.resize(m_ * m_);
    jacobian_.resize(m_ * m_);
    step_.resize(m_);
    correction_.resize(m_);
    work_.resize(4 * n_ * n_ + 2 * n_ + 4);
    pivots_.resize(m_);
    status_.resize(1);
    double* pointers[] = {jacobian_.data().get(), step_.data().get(), correction_.data().get()};
    system_.resize(3);
    ATV_CUDA_CHECK(cudaMemcpy(system_.data().get(), pointers, sizeof(pointers), cudaMemcpyHostToDevice));
}

const double* Gfn1SpinResponse::susceptibility(cublasHandle_t blas, cudaStream_t stream, const int* offsets,
                                               const double* c, const double* sc, const double* eps,
                                               const double* alpha, const double* beta)
{
    double* columns = transitions_.data().get();
    diagonal<<<dim3(m_, 2), kDefaultBlock, 0, stream>>>(n_, m_, width_, offsets, c, sc, alpha, beta, columns);
    // Compute the divided difference once per pair of levels. Reuse
    // the curvature scratch before it holds the projected potential.
    auto* weights = work_.data().get();
    transition_weights<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(n_, width_, eps, alpha, beta, weights);
    constexpr int threads = 128;
    transitions<<<dim3(grid_size(m_, threads), n_, n_), threads, 0, stream>>>(n_, m_, offsets, c, sc, weights,
                                                                              columns + 2 * n_ * m_);
    ATV_CUDA_CHECK(cudaGetLastError());
    const double one = 1.;
    const double zero = 0.;
    // The contraction dimension is much longer than either shell axis.
    // GEMM can split it among thread blocks even for a small shell count.
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m_, m_, n_ * (n_ + 3) / 2, &one, columns, m_, columns, m_,
                           &zero, negative_chi_.data().get(), m_));
    return negative_chi_.data().get();
}

void Gfn1SpinResponse::solve(cublasHandle_t blas, cudaStream_t stream, const double* gamma, const double* cubic,
                             const double* q, const double* out)
{
    potential_derivative<<<grid_size(m_ * m_), kDefaultBlock, 0, stream>>>(
        layout_, gamma, cubic, q, out, potential_.data().get(), jacobian_.data().get(), step_.data().get());
    ATV_CUDA_CHECK(cudaGetLastError());
    const double one = 1.;
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, m_, m_, m_, &one, negative_chi_.data().get(), m_,
                           potential_.data().get(), m_, &one, jacobian_.data().get(), m_));
    auto** system = system_.data().get();
    check_blas(cublasDgetrfBatched(blas, m_, system, m_, pivots_.data().get(), status_.data().get(), 1));
    apply(blas, stream);
}

void Gfn1SpinResponse::apply(cublasHandle_t blas, cudaStream_t stream)
{
    backsolve(blas, 1);
    validate_step<<<grid_size(m_), kDefaultBlock, 0, stream>>>(m_, step_.data().get(), status_.data().get());
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1SpinResponse::backsolve(cublasHandle_t blas, int rhs)
{
    auto** system = system_.data().get();
    int argument = 0;
    check_blas(cublasDgetrsBatched(blas, CUBLAS_OP_N, m_, 1, system, m_, pivots_.data().get(), system + rhs, m_,
                                   &argument, 1));
    if (argument)
        throw std::runtime_error("GFN1: invalid Newton linear solve arguments");
}
} // namespace ATV::cuda::semiempirical::internal
