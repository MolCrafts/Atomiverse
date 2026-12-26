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

// Monotone binary64 keys allow atomic extrema across signed energies.
using Key = unsigned long long;
constexpr Key sign_bit = 1ULL << 63;
__device__ Key ordered(double x) {
    Key bits = __double_as_longlong(x);
    return bits & sign_bit ? ~bits : bits ^ sign_bit;
}
__device__ double value(Key key) {
    return __longlong_as_double(key & sign_bit ? key ^ sign_bit : ~key);
}

__global__ void reset_bounds(KrhfBands a) {
    auto& r = *a.state;
    r.minimum = ordered(inf);
    r.maximum = ordered(-inf);
    r.change = 0;
    r.sum = 0;
}

// One pair of extrema per block. Mark invalid input with reversed
// infinities so that it survives the final min/max reduction.
__global__ void bounds(KrhfBands a, const int* infos) {
    if (a.state->accepted || a.state->failed)
        return;
    int i = blockIdx.x * threads + threadIdx.x;
    bool bad = i < a.nk && infos[i] != 0;
    bool valid = i < a.count;
    double e = valid ? a.eps[a.valid[i]] : 0.;
    bad |= valid && !isfinite(e);
    double lo = bad ? -inf : (valid ? e : inf),
           hi = bad ? inf : (valid ? e : -inf);
    __shared__ Reduce::TempStorage tmp;
    lo = Reduce(tmp).Reduce(lo, [](double x, double y) { return fmin(x, y); });
    __syncthreads();
    hi = Reduce(tmp).Reduce(hi, [](double x, double y) { return fmax(x, y); });
    if (!threadIdx.x) {
        atomicMin(&a.state->minimum, ordered(lo));
        atomicMax(&a.state->maximum, ordered(hi));
    }
}

__global__ void bracket(KrhfBands a) {
    auto& r = *a.state;
    if (r.accepted || r.failed)
        return;
    double lo = value(r.minimum), hi = value(r.maximum);
    bool invalid = !isfinite(lo) || !isfinite(hi);
    r.current = {};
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

// Ordinary arithmetic bisection matches the CPU on gapped plateaux.
// Across extreme exponents halve the remaining representable interval
// after 96 rounds. At most 64 halvings plus an endpoint check remain.
__device__ double midpoint(const KrhfState& r, bool discrete) {
    if (discrete) {
        Key lo = ordered(r.lo), hi = ordered(r.hi);
        return value(lo + (hi - lo) / 2);
    }
    return fabs(r.lo) > 1e307 || fabs(r.hi) > 1e307 ? r.lo * .5 + r.hi * .5
                                                    : (r.lo + r.hi) * .5;
}

__global__ void partial_counts(KrhfBands a, bool discrete) {
    if (!a.state->active)
        return;
    __shared__ Reduce::TempStorage tmp;
    int i = blockIdx.x * threads + threadIdx.x;
    double f = i < a.count ? fraction(a.eps[a.valid[i]],
                                      midpoint(*a.state, discrete), a.sigma)
                           : 0;
    double n = Reduce(tmp).Sum(f);
    if (!threadIdx.x)
        atomicAdd(&a.state->sum, n);
}

__global__ void solve(KrhfBands a, bool discrete) {
    auto& r = *a.state;
    if (!r.active)
        return;
    double mid = midpoint(r, discrete), error = r.sum - a.pairs;
    r.sum = 0;
    if (error == 0 || mid == r.lo || mid == r.hi) {
        r.current.mu =
            error == 0 ? mid : (r.low_error <= r.high_error ? r.lo : r.hi);
        r.active = 0;
    } else if (error < 0) {
        r.lo = mid;
        r.low_error = -error;
    } else {
        r.hi = mid;
        r.high_error = error;
    }
}

__global__ void scatter(KrhfBands a) {
    auto& r = *a.state;
    if (r.failed || r.accepted)
        return;
    __shared__ Reduce::TempStorage tmp;
    double entropy = 0, electrons = 0;
    int i = blockIdx.x * threads + threadIdx.x;
    if (i < a.count) {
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
        atomicAdd(&r.current.electrons, electrons);
        atomicAdd(&r.current.entropy, entropy);
    }
}

__global__ void normalize(KrhfBands a) {
    auto& r = *a.state;
    if (r.failed || r.accepted)
        return;
    if (!(fabs(r.current.electrons - 2. * a.pairs) <= 1e-12 * a.nk))
        r.failed = 1;
    r.current.electrons /= a.nk;
    r.current.entropy *= 2. / a.nk;
    r.residual = 0;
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

__global__ void changes(KrhfBands a) {
    if (a.state->accepted || a.state->failed)
        return;
    int i = blockIdx.x * threads + threadIdx.x;
    double change = i < a.count ? fabs(a.occ[a.valid[i]] - a.snapshot[i]) : 0.;
    __shared__ Reduce::TempStorage tmp;
    change = Reduce(tmp).Reduce(change,
                                [](double x, double y) { return fmax(x, y); });
    if (!threadIdx.x)
        atomicMax(&a.state->change,
                  static_cast<Key>(__double_as_longlong(change)));
}

__global__ void criterion(KrhfBands a, const double* electronic, double enuc,
                          double tol) {
    auto& r = *a.state;
    if (r.accepted || r.failed)
        return;
    double change = __longlong_as_double(r.change);
    r.energy = *electronic + enuc;
    double free_energy = r.energy - a.sigma * r.evaluated.entropy;
    r.delta = r.iteration ? fabs(free_energy - r.free_energy) : inf;
    r.free_energy = free_energy;
    r.residual = change;
    ++r.iteration;
    r.failed = !isfinite(free_energy);
    r.accepted = !r.failed && r.delta < tol && (!a.sigma || change < 1e-10);
}
} // namespace
void KrhfBands::fill(const int* infos, cudaStream_t stream) const {
    int blocks = (count - 1) / threads + 1;
    reset_bounds<<<1, 1, 0, stream>>>(*this);
    bounds<<<blocks, threads, 0, stream>>>(*this, infos);
    bracket<<<1, 1, 0, stream>>>(*this);
    if (!sigma)
        return;
    for (int i = 0; i < 96 + 65; ++i) {
        partial_counts<<<blocks, threads, 0, stream>>>(*this, i >= 96);
        solve<<<1, 1, 0, stream>>>(*this, i >= 96);
    }
    scatter<<<blocks, threads, 0, stream>>>(*this);
    normalize<<<1, 1, 0, stream>>>(*this);
}
void KrhfBands::save(cudaStream_t stream) const {
    save_occupations<<<(count - 1) / threads + 1, threads, 0, stream>>>(*this);
}
void KrhfBands::check(const double* electronic, double enuc, double tol,
                      cudaStream_t stream) const {
    int blocks = (count - 1) / threads + 1;
    changes<<<blocks, threads, 0, stream>>>(*this);
    criterion<<<1, 1, 0, stream>>>(*this, electronic, enuc, tol);
}
} // namespace ATV::cuda::scf::internal
