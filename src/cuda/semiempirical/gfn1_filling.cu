/// @file cuda/semiempirical/gfn1_filling.cu
/// @brief Device Fermi solve and signed density contractions for GFN1.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_filling.cuh"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal {
namespace {
__global__ void occupations(int n, int pairs, double width, const double* eps,
                            double* occ, double* entropy) {
    const int t = threadIdx.x;
    bool bad = false;
    for (int i = t; i < n; i += kDefaultBlock) {
        bad |= !isfinite(eps[i]) || (i && eps[i] < eps[i - 1]);
        occ[i] = i < pairs ? 2. : 0.;
    }
    if (__syncthreads_or(bad)) {
        if (!t)
            *entropy = HUGE_VAL;
        return;
    }
    if (!width || !pairs || pairs == n) {
        if (!t)
            *entropy = 0.;
        return;
    }
    // Solve in kT units relative to the HOMO to retain precision at low T.
    using Moments = ::cuda::std::array<double, 2>;
    using Reduce = cub::BlockReduce<Moments, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ double mu;
    __shared__ int done;
    const double ref = eps[pairs - 1];
    double lo = (eps[0] - ref) / width - 50;
    double hi = (eps[n - 1] - ref) / width + 50;
    if (!t)
        mu = 0.5 * (eps[pairs] - ref) / width;
    __syncthreads();
    for (int step = 0; step < 96; ++step) {
        Moments local{};
        for (int i = t; i < n; i += kDefaultBlock) {
            const double x = (eps[i] - ref) / width - mu;
            const double tail = fabs(x) > 50 ? 0. : 1. / (1. + exp(fabs(x)));
            const double f = x < 0 ? 1. - tail : tail;
            occ[i] = 2. * f;
            local[0] += f - (i < pairs);
            local[1] += tail * (1. - tail);
        }
        const auto sum =
            Reduce(storage).Reduce(local, SumComponents<double, 2>{});
        __syncthreads();
        if (!t) {
            done = fabs(sum[0]) <= 5e-14;
            if (!done) {
                if (sum[0] < 0)
                    lo = mu;
                else
                    hi = mu;
                const double next = sum[1] > 0 ? mu - sum[0] / sum[1] : mu;
                mu = next > lo && next < hi ? next : 0.5 * (lo + hi);
            }
        }
        __syncthreads();
        if (done)
            break;
    }
    double s = 0;
    for (int i = t; i < n; i += kDefaultBlock) {
        const double x = fabs((eps[i] - ref) / width - mu);
        if (x <= 50)
            s += 2. * (log1p(exp(-x)) + x / (1. + exp(x)));
    }
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Sum::TempStorage buffer;
    const double total = Sum(buffer).Sum(s);
    if (!t)
        *entropy = done ? total : HUGE_VAL;
}

// Symmetric P and S give (PS)_ii as a dot product of contiguous columns.
__global__ void shell_excess(int n, const int* offsets, const double* neutral,
                             const double* p, const double* s, double* result) {
    const int shell = blockIdx.x;
    double pop = 0;
    for (int i = n * offsets[shell] + threadIdx.x; i < n * offsets[shell + 1];
         i += kDefaultBlock)
        pop += p[i] * s[i];
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Sum::TempStorage buffer;
    const double total = Sum(buffer).Sum(pop);
    if (!threadIdx.x)
        result[shell] = total - neutral[shell];
}

__global__ void scale_columns(int n, const double* c, const double* occ,
                              const double* eps, double* scaled) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n) {
        const int j = i / n;
        scaled[i] = c[i] * (eps ? occ[j] * eps[j] : occ[j]);
    }
}
} // namespace

Gfn1Filling::Gfn1Filling(int n, int pairs, double kelvin)
    : n_(n), pairs_(pairs),
      width_(kelvin > 0.1 ? kelvin * units::kB_ev_per_k * units::kEvInHartree
                          : 0.) {
    if (n <= 0 || n > std::numeric_limits<int>::max() / n || pairs < 0
        || pairs > n || !std::isfinite(kelvin) || kelvin < 0)
        throw std::invalid_argument(
            "GFN1: invalid orbital count, filling or temperature");
}

void Gfn1Filling::fill(const double* spectrum, double* occ, double* entropy,
                       cudaStream_t stream) const {
    occupations<<<1, kDefaultBlock, 0, stream>>>(n_, pairs_, width_, spectrum,
                                                 occ, entropy);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Filling::excess(int shells, const int* offsets, const double* neutral,
                         const double* density, const double* overlap,
                         double* result, cudaStream_t stream) const {
    shell_excess<<<shells, kDefaultBlock, 0, stream>>>(
        n_, offsets, neutral, density, overlap, result);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Filling::density(cublasHandle_t blas, const double* coefficients,
                          const double* occ, const double* spectrum,
                          double* scratch, double* result,
                          cudaStream_t stream) const {
    scale_columns<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(
        n_, coefficients, occ, spectrum, scratch);
    ATV_CUDA_CHECK(cudaGetLastError());
    const double one = 1, zero = 0;
    if (cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n_, n_, n_, &one, scratch,
                    n_, coefficients, n_, &zero, result, n_)
        != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("GFN1: density contraction failed");
}
} // namespace ATV::cuda::semiempirical::internal
