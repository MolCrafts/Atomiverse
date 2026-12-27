#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cooperative_groups.h"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/gpw/internal/metallic.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ATV::cuda::gpw::internal {
namespace {
using electronic::Smearing;
constexpr int threads = 256;

// The three lanes hold either bounds, (N,N',N''), or spin totals and -TS.
struct Combine {
    bool bounds;
    __device__ double3 operator()(double3 a, double3 b) const {
        if (bounds)
            return {fmin(a.x, b.x), fmax(a.y, b.y), a.z + b.z};
        return {a.x + b.x, a.y + b.y, a.z + b.z};
    }
};

__device__ double3 reduce(double3 local, double3* partial,
                          bool bounds = false) {
    using Reduce = cub::BlockReduce<double3, threads>;
    __shared__ typename Reduce::TempStorage tmp;
    __shared__ double3 total;
    Combine combine{bounds};
    auto sum = Reduce(tmp).Reduce(local, combine);
    if (threadIdx.x == 0)
        total = sum;
    __syncthreads();
#ifndef ATV_GPU_HIP
    if (gridDim.x > 1) {
        auto grid = cooperative_groups::this_grid();
        if (threadIdx.x == 0)
            partial[blockIdx.x] = total;
        grid.sync();
        // At most one partial per lane. Replicate the small second reduction
        // so every block makes the same branch decision without polling.
        double3 identity = bounds ? make_double3(INFINITY, -INFINITY, 0)
                                  : make_double3(0, 0, 0);
        auto item = threadIdx.x < gridDim.x ? partial[threadIdx.x] : identity;
        sum = Reduce(tmp).Reduce(item, combine);
        if (threadIdx.x == 0)
            total = sum;
        grid.sync();
    }
#endif
    auto value = total;
    __syncthreads();
    return value;
}

// Weighted Hermite recurrence from electronic/smearing.cpp. Keep MP tails signed.
struct Law {
    double f, s, delta, odd;
    __device__ Law(double x, Smearing kind, int order)
        : s(0), delta(0), odd(0) {
        if (kind == Smearing::fermi_dirac) {
            f = x > 200 ? 0 : x < -200 ? 1 : 1 / (1 + exp(x));
            if (f > 0 && f < 1 && fabs(x) <= 36)
                s = -f * log(f) - (1 - f) * log1p(-f);
            return;
        }
        f = .5 * erfc(x);
        if (fabs(x) > 40)
            return;
        double even = exp(-x * x) / 1.77245385090551602729, previous = 0;
        delta = even;
        odd = 2 * x * even;
        if (kind == Smearing::methfessel_paxton)
            for (int n = 1; n <= order; ++n) {
                previous = -x * even / (2. * n) + (n - 1.) / n * previous;
                even = 2 * x * previous + (1 - .5 / n) * even;
                f += previous;
                delta += even;
                odd += 2 * x * even - 4. * n * previous;
            }
        s = .5 * even;
    }
};

struct Spectrum {
    int size, g, order;
    double target, width, tolerance;
    Smearing kind;
    const double *levels, *weights;
    const int* spin;
    double* q;
    double3* partial;

    __device__ double3 evaluate(double mu, Smearing mode,
                                bool publish = false) const {
        double3 v{};
        for (size_t i = blockIdx.x * threads + threadIdx.x; i < size;
             i += gridDim.x * threads) {
            Law law((levels[i] - mu) / width, mode, order);
            double w = weights[i] * g;
            if (publish) {
                q[i] = g * law.f;
                (spin[i] ? v.y : v.x) += w * law.f;
                v.z -= width * w * law.s;
            } else {
                v.x += w * law.f;
                if (mode == Smearing::methfessel_paxton) {
                    v.y += w * law.delta / width;
                    v.z += w * law.odd / (width * width);
                }
            }
        }
        return reduce(v, partial);
    }

    __device__ double bisect(double lo, double hi, Smearing mode) const {
        for (int step = 0; step <= 20; ++step) {
            if (evaluate(lo, mode).x <= target
                && evaluate(hi, mode).x >= target)
                break;
            if (step == 20)
                return NAN;
            lo -= 20 * width;
            hi += 20 * width;
        }
        for (int it = 0; it < 300; ++it) {
            double mid = .5 * lo + .5 * hi;
            double r = evaluate(mid, mode).x - target;
            if (fabs(r) <= tolerance)
                return mid;
            if (mid == lo || mid == hi)
                break;
            (r < 0 ? lo : hi) = mid;
        }
        return NAN;
    }

    __device__ double solve(double lo, double hi) const {
        if (kind != Smearing::methfessel_paxton)
            return bisect(lo, hi, kind);
        double mu = bisect(lo, hi, Smearing::gaussian);
        if (!isfinite(mu))
            return NAN;
        auto v = evaluate(mu, kind);
        for (int it = 0; it < 300; ++it) {
            double r = v.x - target;
            if (fabs(r) <= tolerance)
                return mu;
            double denom = fabs(v.y * v.y + r * v.z);
            if (!(denom > 0 && isfinite(denom)))
                break;
            double step = r * v.y / denom;
            bool accepted = false;
            for (int j = 0; j < 30; ++j, step *= .5) {
                double next = mu - step;
                if (!isfinite(next) || next < lo || next > hi)
                    continue;
                auto trial = evaluate(next, kind);
                if (fabs(trial.x - target) < fabs(r)) {
                    mu = next;
                    v = trial;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                break;
        }
        return bisect(lo, hi, kind);
    }
};

__global__ void solve_level(Spectrum spectrum, Filling* out,
                            const int* active) {
    if (active && !*active)
        return;
    double3 bounds = {INFINITY, -INFINITY, 0};
    for (size_t i = blockIdx.x * threads + threadIdx.x; i < spectrum.size;
         i += threads * gridDim.x) {
        double e = spectrum.levels[i];
        bounds = Combine{true}(bounds, {e, e, double(!isfinite(e))});
    }
    bounds = reduce(bounds, spectrum.partial, true);
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    if (bounds.z != 0) {
        if (leader)
            *out = {Filling::invalid_spectrum};
        return;
    }
    double mu = spectrum.solve(bounds.x - 10 * spectrum.width,
                               bounds.y + 10 * spectrum.width);
    if (!isfinite(mu)) {
        if (leader)
            *out = {Filling::no_root};
        return;
    }
    auto sums = spectrum.evaluate(mu, spectrum.kind, true);
    if (leader)
        *out = {Filling::success, mu, sums.x, sums.y, sums.z};
}

__global__ void scale(const cuDoubleComplex* c, cuDoubleComplex* scaled, int n,
                      size_t length, const double* q, const double* eps,
                      const Filling* result, const int* active) {
    size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i >= length)
        return;
    double a = 0;
    if ((!active || *active) && result->status == Filling::success) {
        a = q[i / n];
        if (eps)
            a = fabs(a) > 1e-14 ? a * eps[i / n] : 0;
    }
    scaled[i] = {a * c[i].x, a * c[i].y};
}

__global__ void publish(const cuDoubleComplex* trial, cuDoubleComplex* matrix,
                        size_t length, const Filling* result,
                        const int* active) {
    size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i < length && (!active || *active)
        && result->status == Filling::success)
        matrix[i] = trial[i];
}
} // namespace

Metallic::Metallic(int nao, std::span<const int> ranks,
                   std::span<const double> weights, double electrons,
                   double sigma, Smearing kind, int order, double count_tol)
    : nao_(nao), degeneracy_(ranks.size() == weights.size() ? 2 : 1),
      order_(order), electrons_(electrons), sigma_(sigma),
      count_tol_(count_tol), kind_(kind) {
    if (nao < 1 || weights.empty() || !(count_tol > 0 && count_tol <= 1e-10)
        || ranks.size() * degeneracy_ != 2 * weights.size()
        || !(sigma > 0 && std::isfinite(sigma) && electrons > 0)
        || !(kind == Smearing::fermi_dirac
             || (kind == Smearing::methfessel_paxton && order > 0)))
        throw std::invalid_argument(
            "GPW metallic filling: invalid spectrum shape or smearing");
    // Count each k point once, independently of spin multiplicity and rank.
    if (std::abs(std::accumulate(weights.begin(), weights.end(), 0.L) - 1.L)
        > 1e-12L)
        throw std::invalid_argument(
            "GPW metallic filling: weights must sum to one");
    std::vector<double> w;
    std::vector<int> spin;
    double capacity = 0;
    int max_rank = 0;
    for (size_t i = 0; i < ranks.size(); ++i) {
        int m = ranks[i];
        double weight = weights[i * degeneracy_ / 2];
        if (m < 1 || m > nao
            || m > std::numeric_limits<int>::max() - offsets_.back()
            || !std::isfinite(weight) || weight < 0)
            throw std::invalid_argument(
                "GPW metallic filling: invalid rank or weight");
        max_rank = std::max(max_rank, m);
        offsets_.push_back(offsets_.back() + m);
        w.insert(w.end(), m, weight);
        spin.insert(spin.end(), m, degeneracy_ == 1 && i % 2);
        capacity += m * weight * degeneracy_;
    }
    if (electrons > capacity)
        throw std::invalid_argument("GPW metallic filling: insufficient bands");
#ifndef ATV_GPU_HIP
    int dev, cooperative;
    ATV_CUDA_CHECK(cudaGetDevice(&dev));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative,
                                          cudaDevAttrCooperativeLaunch, dev));
    if (cooperative && w.size() > threads) {
        int sms, resident;
        ATV_CUDA_CHECK(
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, solve_level, threads, 0));
        blocks_ = std::min(
            {sms * resident, threads, 1 + (offsets_.back() - 1) / threads});
    }
#endif
    auto allocate = []<class T>(Device<T>& buffer, size_t count) {
        T* ptr;
        ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(T)));
        buffer.reset(ptr);
    };
    allocate(levels_, w.size());
    allocate(occ_, w.size());
    allocate(weights_, w.size());
    allocate(spin_, spin.size());
    allocate(result_, 1);
    // The initial UKS density has integer occupations and zero entropy.
    ATV_CUDA_CHECK(cudaMemset(result_.get(), 0, sizeof(Filling)));
    allocate(partial_, blocks_);
    allocate(scaled_, size_t(nao) * max_rank);
    allocate(trial_, size_t(nao) * nao);
    ATV_CUDA_CHECK(cudaMemcpy(weights_.get(), w.data(),
                              w.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(spin_.get(), spin.data(),
                              spin.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
}

void Metallic::fill(cudaStream_t stream, const int* active) const {
    Spectrum spectrum{offsets_.back(), degeneracy_, order_,     electrons_,
                      sigma_,          count_tol_,  kind_,      levels_.get(),
                      weights_.get(),  spin_.get(), occ_.get(), partial_.get()};
#ifndef ATV_GPU_HIP
    if (blocks_ > 1) {
        auto out = result_.get();
        void* args[] = {&spectrum, &out, &active};
        ATV_CUDA_CHECK(
            cudaLaunchCooperativeKernel(reinterpret_cast<void*>(solve_level),
                                        blocks_, threads, args, 0, stream));
        return;
    }
#endif
    solve_level<<<1, threads, 0, stream>>>(spectrum, result_.get(), active);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Metallic::project(cublasHandle_t handle, int block,
                       const cuDoubleComplex* columns, bool energy_weighted,
                       cuDoubleComplex* matrix, const int* active) const {
    int m = offsets_.at(block + 1) - offsets_.at(block);
    size_t length = size_t(nao_) * m, square = size_t(nao_) * nao_;
    cudaStream_t stream;
    if (cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("GPW metallic stream");
    scale<<<(length + threads - 1) / threads, threads, 0, stream>>>(
        columns, scaled_.get(), nao_, length, occupations(block),
        energy_weighted ? levels(block) : nullptr, result(), active);
    ATV_CUDA_CHECK(cudaGetLastError());
    const cuDoubleComplex one{1, 0}, zero{0, 0};
    if (cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_C, nao_, nao_, m, &one,
                    scaled_.get(), nao_, columns, nao_, &zero, trial_.get(),
                    nao_)
        != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("GPW metallic projection failed");
    publish<<<(square + threads - 1) / threads, threads, 0, stream>>>(
        trial_.get(), matrix, square, result(), active);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::gpw::internal
