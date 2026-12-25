#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/scf/internal/krhf_fermi.cuh"
#include <cmath>
#include <limits>

namespace ATV::cuda::scf::internal {
namespace {
constexpr int threads = 256;
using Reduce = cub::BlockReduce<double, threads>;
constexpr double inf = std::numeric_limits<double>::infinity();

__device__ double fraction(double e, double mu, double sigma) {
    const double x = (e - mu) / sigma;
    return x >= 40 ? 0 : 1 / (1 + exp(x));
}

__global__ void bracket(KrhfBands a, const int* infos) {
    auto& r = *a.state;
    if (r.accepted || r.failed)
        return;
    __shared__ Reduce::TempStorage tmp;
    double lo = inf, hi = -inf;
    int bad = 0;
    for (int k = threadIdx.x; k < a.nk; k += threads)
        bad |= infos[k] != 0;
    for (int i = threadIdx.x; i < a.count; i += threads) {
        double e = a.eps[a.valid[i]];
        bad |= !isfinite(e);
        lo = fmin(lo, e);
        hi = fmax(hi, e);
    }
    int invalid = __syncthreads_or(bad);
    lo = Reduce(tmp).Reduce(lo, [](double x, double y) { return fmin(x, y); });
    __syncthreads();
    hi = Reduce(tmp).Reduce(hi, [](double x, double y) { return fmax(x, y); });
    if (threadIdx.x == 0) {
        r.failed = invalid;
        r.active = !invalid && a.sigma > 0 && a.pairs < a.count;
        if (!r.active)
            return;
        double margin = fmax(10., a.sigma * log(2. * a.count));
        r.lo = lo - margin;
        r.hi = hi + margin;
        r.low_error = r.high_error = inf;
        if (!isfinite(r.lo) || !isfinite(r.hi)) {
            r.failed = 1;
            r.active = 0;
        }
    }
}

__device__ double midpoint(const KrhfState& r) {
    return fabs(r.lo) > 1e307 || fabs(r.hi) > 1e307 ? r.lo * .5 + r.hi * .5
                                                    : (r.lo + r.hi) * .5;
}

__device__ double count_block(KrhfBands a, Reduce::TempStorage& tmp) {
    double sum = 0, mu = midpoint(*a.state);
    for (int i = blockIdx.x * threads + threadIdx.x; i < a.count;
         i += gridDim.x * threads)
        sum += fraction(a.eps[a.valid[i]], mu, a.sigma);
    return Reduce(tmp).Sum(sum);
}

__global__ void partial_counts(KrhfBands a) {
    if (!a.state->active)
        return;
    __shared__ Reduce::TempStorage tmp;
    double n = count_block(a, tmp);
    if (!threadIdx.x)
        a.partial[blockIdx.x] = n;
}

// One block completes bisection, including the adjacent-double case.
// A wide spectrum first distributes the expensive count across blocks.
__global__ void solve(KrhfBands a, int partials) {
    auto& r = *a.state;
    __shared__ Reduce::TempStorage tmp;
    while (r.active) {
        double n = 0;
        if (partials) {
            for (int i = threadIdx.x; i < partials; i += threads)
                n += a.partial[i];
            n = Reduce(tmp).Sum(n);
        } else
            n = count_block(a, tmp);
        __syncthreads();
        if (!threadIdx.x) {
            double mid = midpoint(r), error = n - a.pairs;
            if (error == 0 || mid == r.lo || mid == r.hi) {
                r.current.mu =
                    error == 0 ? mid
                               : (r.low_error <= r.high_error ? r.lo : r.hi);
                r.active = 0;
            } else if (error < 0) {
                r.lo = mid;
                r.low_error = -error;
            } else {
                r.hi = mid;
                r.high_error = error;
            }
        }
        __syncthreads();
        if (partials)
            return;
    }
}

__global__ void scatter(KrhfBands a) {
    auto& r = *a.state;
    if (r.failed || r.accepted)
        return;
    __shared__ Reduce::TempStorage tmp;
    double entropy = 0, electrons = 0;
    for (int i = threadIdx.x; i < a.count; i += threads) {
        int j = a.valid[i];
        double f =
            a.pairs == a.count ? 1. : fraction(a.eps[j], r.current.mu, a.sigma);
        a.occ[j] = 2 * f;
        electrons += 2 * f;
        if (f > 0 && f < 1)
            entropy -= f * log(f) + (1 - f) * log1p(-f);
    }
    electrons = Reduce(tmp).Sum(electrons);
    __syncthreads();
    entropy = Reduce(tmp).Sum(entropy);
    if (!threadIdx.x) {
        r.current.electrons = electrons / a.nk;
        r.current.entropy = 2 * entropy / a.nk;
        if (!(fabs(electrons - 2. * a.pairs) <= 1e-12 * a.nk))
            r.failed = 1;
    }
}

__global__ void save_occupations(KrhfBands a) {
    auto& r = *a.state;
    if (r.accepted || r.failed)
        return;
    int i = blockIdx.x * threads + threadIdx.x;
    if (i < a.count)
        a.snapshot[i] = a.occ[a.valid[i]];
    if (i == 0) {
        r.evaluated = r.current;
        if (!a.sigma)
            r.evaluated.electrons = 2. * a.pairs / a.nk;
    }
}

__global__ void criterion(KrhfBands a, const double* electronic, double enuc,
                          double tol) {
    auto& r = *a.state;
    if (r.accepted || r.failed)
        return;
    __shared__ Reduce::TempStorage tmp;
    double change = 0;
    if (a.sigma > 0)
        for (int i = threadIdx.x; i < a.count; i += threads)
            change = fmax(change, fabs(a.occ[a.valid[i]] - a.snapshot[i]));
    change = Reduce(tmp).Reduce(change,
                                [](double x, double y) { return fmax(x, y); });
    if (!threadIdx.x) {
        r.energy = *electronic + enuc;
        double free_energy = r.energy - a.sigma * r.evaluated.entropy;
        r.delta = r.iteration ? fabs(free_energy - r.free_energy) : inf;
        r.free_energy = free_energy;
        r.residual = change;
        ++r.iteration;
        r.failed = !isfinite(free_energy);
        r.accepted = !r.failed && r.delta < tol && change < 1e-10;
    }
}
} // namespace
void KrhfBands::fill(const int* infos, cudaStream_t stream) const {
    bracket<<<1, threads, 0, stream>>>(*this, infos);
    if (!sigma)
        return;
    if (count > threads * 8) {
        int blocks = (count - 1) / threads + 1;
        for (int i = 0; i < 64; i++) {
            partial_counts<<<blocks, threads, 0, stream>>>(*this);
            solve<<<1, threads, 0, stream>>>(*this, blocks);
        }
    }
    solve<<<1, threads, 0, stream>>>(*this, 0);
    scatter<<<1, threads, 0, stream>>>(*this);
}
void KrhfBands::save(cudaStream_t stream) const {
    save_occupations<<<(count - 1) / threads + 1, threads, 0, stream>>>(*this);
}
void KrhfBands::check(const double* electronic, double enuc, double tol,
                      cudaStream_t stream) const {
    criterion<<<1, threads, 0, stream>>>(*this, electronic, enuc, tol);
}
} // namespace ATV::cuda::scf::internal
