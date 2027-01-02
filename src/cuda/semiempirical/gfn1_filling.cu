/// @file cuda/semiempirical/gfn1_filling.cu
/// @brief Device Fermi solve and signed density contractions for GFN1.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_filling.cuh"
#include "atomiverse/electronic/internal/gfn1_fermi.h"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
// One cooperative grid shares count, susceptibility and entropy. The
// safeguarded scalar update is broadcast between parallel spectrum passes.
constexpr int threads = 64;
__device__ void channel(int n, int count, int degeneracy, double width, const double* eps, double* occ, double* entropy,
                        double* stats)
{
    auto grid = cooperative_groups::this_grid();
    const int t = static_cast<int>(grid.thread_rank());
    const int stride = static_cast<int>(grid.size());
    if (!count || count == n)
    {
        for (int i = t; i < n; i += stride)
            occ[i] = count ? degeneracy : 0.;
        return;
    }
    using Moments = ::cuda::std::array<double, 3>;
    using Reduce = cub::BlockReduce<Moments, threads>;
    __shared__ Reduce::TempStorage storage;
    electronic::internal::Gfn1Fermi fermi(eps, n, count, width);
    for (int step = 0; step < 96; ++step)
    {
        if (!t)
            stats[0] = stats[1] = stats[2] = 0;
        grid.sync();
        Moments local{};
        for (int i = t; i < n; i += stride)
        {
            const double x = (eps[i] - fermi.ref) / width - fermi.mu;
            const double tail = fabs(x) > 50 ? 0. : 1. / (1. + exp(fabs(x)));
            const double f = x < 0 ? 1. - tail : tail;
            occ[i] = degeneracy * f;
            local[0] += f - static_cast<double>(i < count);
            local[1] += tail * (1. - tail);
            if (fabs(x) <= 50)
                local[2] += log1p(exp(-fabs(x))) + fabs(x) * tail;
        }
        const auto sum = Reduce(storage).Reduce(local, SumComponents<double, 3>{});
        if (!threadIdx.x)
        {
            atomicAdd(stats, sum[0]);
            atomicAdd(stats + 1, sum[1]);
            atomicAdd(stats + 2, sum[2]);
        }
        grid.sync();
        const double error = stats[0];
        const double slope = stats[1];
        if (fabs(error) * degeneracy <= 1e-13)
        {
            if (!t)
                *entropy += degeneracy * stats[2];
            return;
        }
        fermi.advance(error, slope);
        grid.sync();
    }
    if (!t)
        *entropy = HUGE_VAL;
}

__global__ void occupations(int n, int pairs, int unpaired, double width, const double* eps, double* occ,
                            double* entropy, double* stats)
{
    auto grid = cooperative_groups::this_grid();
    const int t = static_cast<int>(grid.thread_rank());
    const int stride = static_cast<int>(grid.size());
    if (!t)
        *entropy = 0;
    grid.sync();
    for (int i = t; i < n; i += stride)
    {
        if (!isfinite(eps[i]) || (i && eps[i] < eps[i - 1]))
            atomic_max_nonneg(entropy, HUGE_VAL);
        occ[i] = static_cast<double>(i < pairs) + static_cast<double>(i < pairs + unpaired);
    }
    grid.sync();
    if (width == 0. || !isfinite(*entropy))
        return;

    // Only unequal populations need a second solve on the shared spectrum.
    // Each thread owns the same orbitals in both passes and in the sum.
    if (!unpaired)
    {
        channel(n, pairs, 2, width, eps, occ, entropy, stats);
        return;
    }
    double* alpha = stats + 3;
    channel(n, pairs + unpaired, 1, width, eps, alpha, entropy, stats);
    grid.sync();
    double* beta = alpha + n;
    channel(n, pairs, 1, width, eps, beta, entropy, stats);
    for (int i = t; i < n; i += stride)
        occ[i] = alpha[i] + beta[i];
}

__global__ void spin_occupations(int n, int pairs, int unpaired, const double* alpha, double* result)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        result[i] = alpha ? alpha[i] - alpha[n + i] : static_cast<double>(i >= pairs && i < pairs + unpaired);
}

// Symmetric P and S give (PS)_ii as a dot product of contiguous columns.
__global__ void shell_excess(int n, const int* offsets, const double* neutral, const double* p, const double* s,
                             double* result)
{
    const int shell = blockIdx.x;
    double pop = 0;
    for (int i = n * offsets[shell] + threadIdx.x; i < n * offsets[shell + 1]; i += kDefaultBlock)
        pop += p[i] * s[i];
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Sum::TempStorage buffer;
    const double total = Sum(buffer).Sum(pop);
    if (!threadIdx.x)
        result[shell] = total - neutral[shell];
}

__global__ void scale_columns(int n, const double* c, const double* occ, const double* eps, double* scaled)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
    {
        const int j = i / n;
        scaled[i] = c[i] * (eps ? occ[j] * eps[j] : occ[j]);
    }
}
} // namespace

Gfn1Filling::Gfn1Filling(int n, int pairs, double kelvin, int unpaired)
    : n_(n), pairs_(pairs), unpaired_(unpaired), width_(electronic::internal::Gfn1Fermi::width(kelvin, unpaired))
{
    if (n <= 0 || n > std::numeric_limits<int>::max() / n || pairs < 0 || pairs > n || unpaired < 0 ||
        unpaired > n - pairs)
        throw std::invalid_argument("GFN1: invalid orbital count or filling");
    int device = 0;
    int sms = 0;
    int resident = 0;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, occupations, threads, 0));
    blocks_ = std::min(grid_size(n, threads), sms * resident);
    ATV_CUDA_CHECK(device_malloc(&moments_, (3 + (unpaired && width_ > 0 ? 2 * n : 0)) * sizeof(double)));
}

Gfn1Filling::~Gfn1Filling() { cudaFree(moments_); }

void Gfn1Filling::fill(const double* spectrum, double* occ, double* entropy, cudaStream_t stream) const
{
    int n = n_;
    int pairs = pairs_;
    int unpaired = unpaired_;
    double width = width_;
    auto* stats = moments_;
    void* args[] = {&n, &pairs, &unpaired, &width, &spectrum, &occ, &entropy, &stats};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(occupations, blocks_, threads, args, 0, stream));
}

void Gfn1Filling::excess(int shells, const int* offsets, const double* neutral, const double* density,
                         const double* overlap, double* result, cudaStream_t stream) const
{
    shell_excess<<<shells, kDefaultBlock, 0, stream>>>(n_, offsets, neutral, density, overlap, result);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Filling::spin(double* result, cudaStream_t stream) const
{
    // Integer fillings leave no separate spin arrays.
    spin_occupations<<<grid_size(n_), kDefaultBlock, 0, stream>>>(
        n_, pairs_, unpaired_, open_shell() && width_ > 0 ? alpha() : nullptr, result);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Filling::density(cublasHandle_t blas, const double* coefficients, const double* occ, const double* spectrum,
                          double* scratch, double* result, cudaStream_t stream) const
{
    scale_columns<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(n_, coefficients, occ, spectrum, scratch);
    ATV_CUDA_CHECK(cudaGetLastError());
    const double one = 1;
    const double zero = 0;
    if (cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n_, n_, n_, &one, scratch, n_, coefficients, n_, &zero, result,
                    n_) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("GFN1: density contraction failed");
}
} // namespace ATV::cuda::semiempirical::internal
