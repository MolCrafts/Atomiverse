/// @file cuda/semiempirical/gfn1_filling.cu
/// @brief Device Fermi solve and signed density contractions for GFN1.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_filling.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal {
namespace {
// One cooperative grid shares count, susceptibility and entropy. The
// safeguarded scalar update is broadcast between parallel spectrum passes.
constexpr int threads = 64;
__global__ void occupations(int n, int pairs, double width, const double* eps,
                            double* occ, double* entropy, double* stats) {
    auto grid = cooperative_groups::this_grid();
    const int t = grid.thread_rank(), stride = grid.size();
    if (!t) {
        *entropy = 0;
        stats[0] = stats[1] = 0;
    }
    grid.sync();
    for (int i = t; i < n; i += stride) {
        if (!isfinite(eps[i]) || (i && eps[i] < eps[i - 1]))
            atomic_max_nonneg(entropy, HUGE_VAL);
        occ[i] = i < pairs ? 2. : 0.;
    }
    grid.sync();
    if (!width || !pairs || pairs == n || !isfinite(*entropy))
        return;
    using Moments = ::cuda::std::array<double, 3>;
    using Reduce = cub::BlockReduce<Moments, threads>;
    __shared__ Reduce::TempStorage storage;
    const double ref = eps[pairs - 1];
    double lo = (eps[0] - ref) / width - 50,
           hi = (eps[n - 1] - ref) / width + 50;
    double mu = 0.5 * (eps[pairs] - ref) / width;
    grid.sync();
    for (int step = 0; step < 96; ++step) {
        Moments local{};
        for (int i = t; i < n; i += stride) {
            const double x = (eps[i] - ref) / width - mu;
            const double tail = fabs(x) > 50 ? 0. : 1. / (1. + exp(fabs(x)));
            const double f = x < 0 ? 1. - tail : tail;
            occ[i] = 2 * f;
            local[0] += f - (i < pairs);
            local[1] += tail * (1. - tail);
            if (fabs(x) <= 50)
                local[2] += 2. * (log1p(exp(-fabs(x))) + fabs(x) * tail);
        }
        const auto sum =
            Reduce(storage).Reduce(local, SumComponents<double, 3>{});
        if (!threadIdx.x) {
            atomicAdd(stats, sum[0]);
            atomicAdd(stats + 1, sum[1]);
            atomicAdd(entropy, sum[2]);
        }
        grid.sync();
        const double error = stats[0], slope = stats[1];
        grid.sync();
        if (fabs(error) <= 5e-14)
            return;
        if (error < 0)
            lo = mu;
        else
            hi = mu;
        const double next = slope > 0 ? mu - error / slope : mu;
        mu = next > lo && next < hi ? next : 0.5 * (lo + hi);
        if (!t) {
            stats[0] = stats[1] = 0;
            *entropy = step == 95 ? HUGE_VAL : 0.;
        }
        grid.sync();
    }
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
    int device, sms, resident;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, occupations, threads, 0));
    blocks_ = std::min(grid_size(n, threads), sms * resident);
    ATV_CUDA_CHECK(device_malloc(&moments_, 2 * sizeof(double)));
}

Gfn1Filling::~Gfn1Filling() { cudaFree(moments_); }

void Gfn1Filling::fill(const double* spectrum, double* occ, double* entropy,
                       cudaStream_t stream) const {
    int n = n_, pairs = pairs_;
    double width = width_;
    auto* stats = moments_;
    void* args[] = {&n, &pairs, &width, &spectrum, &occ, &entropy, &stats};
#ifdef ATV_GPU_HIP
    ATV_CUDA_CHECK(
        hipLaunchCooperativeKernel(reinterpret_cast<void*>(occupations),
                                   blocks_, threads, args, 0, stream));
#else
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(occupations, blocks_, threads,
                                               args, 0, stream));
#endif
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
