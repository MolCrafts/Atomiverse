/// Gauss–Stanton spin-orbital equations, as in cpu/scf/internal/uccsd_cycle.cpp.
/// PySCF cc/uccsd.py: update_amps, energy, amplitudes_to_vector.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/ccsd.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include "atomiverse/cuda/scf/internal/uccsd.cuh"
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <climits>
#include <cmath>
#include <functional>

namespace ATV::cuda {
template <>
struct PhaseTraits<ATV::cc::Phase> {
    static constexpr auto eval_phase = ATV::cc::Phase::energy;
    static constexpr auto neighbor_phase = ATV::cc::Phase::energy;
    static constexpr auto end_phase = ATV::cc::Phase::check;
};
} // namespace ATV::cuda

namespace ATV::cuda::scf {
namespace {
constexpr int depth = 8;
struct Result {
    int scf_steps, iterations, failed;
    double reference, corr, total, norm, maximum;
};
struct History {
    ConvergenceMetrics metrics;
    Verdict vote;
    int active, count;
    double weights[depth], gram[depth * depth], change, incoming;
};
using internal::Excitation;
struct Tensor {
    double* data;
    int y, z, w;
    __device__ double& operator()(int i, int j, int a, int b) const {
        return data[((i * y + j) * z + a) * w + b];
    }
    __device__ double& operator()(int i, int j) const {
        return data[i * y + j];
    }
};
struct Orbitals {
    int n, o, na;
    const double *ca, *cb;
    double* mo[3];
    __device__ bool beta(int p) const {
        return p < o ? p >= na : p >= o + n - na;
    }
    __device__ int spatial(int p) const {
        return p < o ? (beta(p) ? p - na : p) : (beta(p) ? p - n : p - o + na);
    }
    __device__ double direct(int p, int q, int r, int s) const {
        if (beta(p) != beta(r) || beta(q) != beta(s))
            return 0;
        int x = spatial(p) * n + spatial(r), y = spatial(q) * n + spatial(s);
        return mo[int(beta(p)) + int(beta(q))]
                 [beta(p) && !beta(q) ? y * n * n + x : x * n * n + y];
    }
    __device__ double g(int p, int q, int r, int s) const {
        return direct(p, q, r, s) - direct(p, q, s, r);
    }
};
struct Cycle {
    int o, v, length;
    Tensor f, t, doubles, tau, half, g, interaction, ovov, ooov, ovvv;
    Tensor fv, fo, fm, occupied, ladder, left, right, ring;
    Excitation* entries;
    double *gap, *vectors, *errors, *terms, *absolute;
    History* history;
    Result* result;
    __device__ bool stopped() const {
        return result->failed || result->iterations;
    }
};
__device__ int lane() { return blockDim.x * blockIdx.x + threadIdx.x; }
__global__ void start(Result* r, const internal::DeltaStatus* s) {

    r->reference = s->energy / units::kHartreeInEv;
    r->failed = s->failed || !s->iterations || !isfinite(r->reference);
    r->scf_steps = r->failed ? 0 : s->iterations;
}
__global__ void fock(Cycle c, Orbitals u, const double* core) {
    int n = u.n, p = blockIdx.x / (2 * n), q = blockIdx.x % (2 * n);
    if (c.stopped() || u.beta(p) != u.beta(q))
        return;
    using Sum = cub::BlockReduce<double, 64>;
    __shared__ Sum::TempStorage scratch;
    double value = 0;
    for (int i = threadIdx.x; i < c.o; i += blockDim.x)
        value += u.g(p, i, q, i);
    double occupied = Sum(scratch).Sum(value);
    if (threadIdx.x == 0)
        c.f(p, q) = core[(int(u.beta(p)) * n + u.spatial(p)) * n + u.spatial(q)]
                    + occupied;
}
__global__ void integrals(Cycle c, Orbitals u) {
    int k = lane(), o = c.o, v = c.v;
    if (c.stopped())
        return;
    if (k < o * o * v * v) {
        int i = k / (o * v * v), j = k / (v * v) % o, a = k / v % v, b = k % v;
        c.interaction(i, a, j, b) = c.g(i, j, a, b) = u.g(i, j, o + a, o + b);
        c.ovov(i, a, j, b) = u.g(i, o + a, j, o + b);
    }
    if (k < o * o * o * v)
        c.ooov.data[k] =
            u.g(k / (o * o * v), k / (o * v) % o, k / v % o, o + k % v);
    if (k < o * v * v * v)
        c.ovvv.data[k] =
            u.g(k / (v * v * v), o + k / (v * v) % v, o + k / v % v, o + k % v);
}
__device__ void store(Cycle c, Excitation x, double value) {
    auto [i, j, a, b] = x;
    if (j < 0)
        c.t(i, a) = value;
    else {
        c.doubles(i, j, a, b) = c.doubles(j, i, b, a) = value;
        c.doubles(j, i, a, b) = c.doubles(i, j, b, a) = -value;
    }
}
__global__ void initialize(Cycle c, Orbitals u) {
    int k = lane();
    if (k >= c.length || c.result->scf_steps == 0)
        return;
    c.entries[k] = Excitation::unpack(k, u.n, u.na, u.o - u.na);
    auto [i, j, a, b] = c.entries[k];
    int o = c.o;
    double d = c.f(i, i) - c.f(o + a, o + a);
    if (j >= 0)
        d += c.f(j, j) - c.f(o + b, o + b);
    if (!(d < 0) || !isfinite(d)) {
        atomicExch(&c.result->failed, 3);
        return;
    }
    c.gap[k] = d;
    store(c, c.entries[k], (j < 0 ? c.f(i, o + a) : c.g(i, j, a, b)) / d);
}
__global__ void dress(Cycle c) {
    int k = lane(), o = c.o, v = c.v;
    if (k >= o * o * v * v || c.stopped())
        return;
    int i = k / (o * v * v), j = k / (v * v) % o, a = k / v % v, b = k % v;
    double x = c.t(i, a) * c.t(j, b) - c.t(i, b) * c.t(j, a);
    c.tau.data[k] = c.doubles.data[k] + x;
    c.half.data[k] = c.doubles.data[k] + .5 * x;
    c.left(i, a, j, b) = .5 * c.doubles(i, j, b, a) + c.t(i, b) * c.t(j, a);
    double s = -c.ovov(i, b, j, a);
    for (int f = 0; f < v; ++f)
        s += c.t(j, f) * c.ovvv(i, b, a, f);
    for (int n = 0; n < o; ++n)
        s += c.t(n, b) * c.ooov(i, n, j, a);
    c.right(i, a, j, b) = s;
}
__global__ void permute(Cycle c, bool singles) {
    int k = lane(), o = c.o, v = c.v;
    if (k >= o * o * v * v || c.stopped())
        return;
    int i = k / (o * v * v), j = k / (v * v) % o, a = k / v % v, b = k % v;
    c.left(i, a, j, b) = singles ? c.t(i, b) * c.t(j, a) : c.doubles.data[k];
    if (singles)
        c.right(i, a, j, b) = c.ovov(i, b, j, a);
}
// The tau contributions are GEMMs over (m,n,f) or (n,e,f).
__global__ void one_body(Cycle c) {
    int k = lane(), o = c.o, v = c.v;
    if (c.stopped())
        return;
    if (k < v * v) {
        int a = k / v, e = k % v;
        double s = a == e ? 0 : c.f(o + a, o + e);
        for (int m = 0; m < o; ++m) {
            s -= .5 * c.f(m, o + e) * c.t(m, a);
            for (int f = 0; f < v; ++f)
                s += c.t(m, f) * c.ovvv(m, a, f, e);
        }
        c.fv.data[k] += s;
    }
    if (k < o * o) {
        int m = k / o, i = k % o;
        double s = m == i ? 0 : c.f(m, i);
        for (int e = 0; e < v; ++e) {
            s += .5 * c.f(m, o + e) * c.t(i, e);
            for (int n = 0; n < o; ++n)
                s += c.t(n, e) * c.ooov(m, n, i, e);
        }
        c.fo.data[k] += s;
    }
    if (k < o * v)
        c.fm.data[k] += c.f(k / v, o + k % v);
}
__global__ void occupied_ladder(Cycle c, Orbitals u) {
    int k = lane(), o = c.o;
    if (k >= o * o * o * o || c.stopped())
        return;
    int m = k / (o * o * o), n = k / (o * o) % o, i = k / o % o, j = k % o;
    double s = u.g(m, n, i, j);
    for (int e = 0; e < c.v; ++e)
        s += c.t(j, e) * c.ooov(m, n, i, e) - c.t(i, e) * c.ooov(m, n, j, e);
    c.occupied.data[k] += s;
}
__global__ void virtual_ladder(Cycle c, Orbitals u, double* w, int ab,
                               int rows) {
    int k = lane(), v = c.v, cols = v * v;
    if (k >= rows * cols || c.stopped())
        return;
    int x = ab + k / cols, y = k % cols, a = x / v, b = x % v, e = y / v,
        f = y % v;
    double s = u.g(c.o + a, c.o + b, c.o + e, c.o + f);
    for (int m = 0; m < c.o; ++m)
        s += c.t(m, a) * c.ovvv(m, b, f, e) - c.t(m, b) * c.ovvv(m, a, f, e);
    w[k] += s;
}
// Reduce over (m,e) in parallel for each (i,a). Adjacent lanes read
// adjacent e entries of the occupied contraction.
__global__ void singles(Cycle c, double* out) {
    if (c.stopped())
        return;
    int o = c.o, v = c.v, i = blockIdx.x / v, a = blockIdx.x % v;
    using Sum = cub::BlockReduce<double, 256>;
    __shared__ Sum::TempStorage scratch;
    double s = 0;
    for (int k = threadIdx.x; k < o * v; k += blockDim.x) {
        int m = k / v, e = k % v;
        s +=
            c.doubles(i, m, a, e) * c.fm(m, e) - c.t(m, e) * c.ovov(m, a, i, e);
        for (int f = 0; f < v; ++f)
            s -= .5 * c.doubles(i, m, f, e) * c.ovvv(m, a, f, e);
        for (int n = 0; n < o; ++n)
            s -= .5 * c.doubles(m, n, a, e) * c.ooov(m, n, i, e);
    }
    double total = Sum(scratch).Sum(s);
    if (threadIdx.x == 0)
        out[blockIdx.x] = total;
}
__global__ void update(Cycle c, int slot, const double* contracted) {
    int k = lane(), o = c.o, v = c.v;
    if (k >= c.length || c.stopped())
        return;
    auto [i, j, a, b] = c.entries[k];
    double s;
    auto t = c.t, d = c.doubles;
    if (j < 0) {
        s = c.f(i, o + a) + contracted[i * v + a];
        for (int e = 0; e < v; ++e)
            s += t(i, e) * c.fv(a, e);
        for (int m = 0; m < o; ++m)
            s -= t(m, a) * c.fo(m, i);
    } else {
        s = c.g(i, j, a, b) + c.ladder(i, j, a, b) + c.ring(i, a, j, b)
            - c.ring(j, a, i, b) - c.ring(i, b, j, a) + c.ring(j, b, i, a);
        for (int e = 0; e < v; ++e) {
            s += d(i, j, a, e) * c.left.data[b * v + e]
                 - d(i, j, b, e) * c.left.data[a * v + e];
            s += t(i, e) * c.ovvv(j, e, b, a) - t(j, e) * c.ovvv(i, e, b, a);
        }
        for (int m = 0; m < o; ++m) {
            s += d(j, m, a, b) * c.right.data[m * o + i]
                 - d(i, m, a, b) * c.right.data[m * o + j];
            s += t(m, b) * c.ooov(i, j, m, a) - t(m, a) * c.ooov(i, j, m, b);
        }
    }
    double next = s / c.gap[k],
           delta = next - (j < 0 ? t(i, a) : d(i, j, a, b));
    c.vectors[slot * c.length + k] = next;
    c.errors[slot * c.length + k] = delta;
    c.absolute[k] = fabs(delta);
}
// History order is dynamic on device. A fixed-width cuBLAS Gram matrix
// permits dropping singular prefixes without inspecting a pivot on host.
__global__ void weights(Cycle c, int slot, const double* maximum, bool diis) {
    if (c.stopped())
        return;
    auto& h = *c.history;
    h.incoming = sqrt(h.gram[slot * depth + slot]);
    if (!isfinite(h.incoming) || !isfinite(*maximum)) {
        c.result->failed = 2;
        return;
    }
    h.count = diis ? min(depth, h.count + 1) : 1;
    while (h.count > 1) {
        int n = h.count;
        double a[depth + 1][depth + 2]{};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j)
                a[i][j] = h.gram[((slot - i + depth) % depth) * depth
                                 + (slot - j + depth) % depth];
            a[n][i] = a[i][n] = -1;
        }
        a[n][n + 1] = -1;
        bool ok = true;
        for (int i = 0; i <= n; ++i) {
            int p = i;
            for (int j = i + 1; j <= n; ++j)
                if (fabs(a[j][i]) > fabs(a[p][i]))
                    p = j;
            if (!a[p][i]) {
                ok = false;
                break;
            }
            for (int j = i; j <= n + 1; ++j) {
                double tmp = a[p][j];
                a[p][j] = a[i][j];
                a[i][j] = tmp;
            }
            for (int j = i + 1; j <= n; ++j) {
                double f = a[j][i] / a[i][i];
                for (int k = i + 1; k <= n + 1; ++k)
                    a[j][k] -= f * a[i][k];
            }
        }
        if (ok) {
            double x[depth + 1];
            for (int i = n; i >= 0; --i) {
                double s = a[i][n + 1];
                for (int j = i + 1; j <= n; ++j)
                    s -= a[i][j] * x[j];
                x[i] = s / a[i][i];
                ok = ok && isfinite(x[i]);
                if (i < n)
                    h.weights[i] = x[i];
            }
            if (ok)
                return;
        }
        --h.count;
    }
    h.weights[0] = 1;
}
__global__ void mix(Cycle c, int slot) {
    int k = lane();
    if (k >= c.length || c.stopped())
        return;
    double x = 0;
    for (int j = 0; j < c.history->count; ++j)
        x += c.history->weights[j]
             * c.vectors[((slot - j + depth) % depth) * c.length + k];
    store(c, c.entries[k], x);
}
__global__ void energy(Cycle c) {
    int k = lane();
    if (k >= c.length || c.stopped())
        return;
    auto [i, j, a, b] = c.entries[k];
    c.terms[k] = j < 0 ? c.f(i, c.o + a) * c.t(i, a)
                       : c.g(i, j, a, b)
                             * (c.doubles(i, j, a, b) + c.t(i, a) * c.t(j, b)
                                - c.t(i, b) * c.t(j, a));
}
__global__ void record(Cycle c, const double* sum) {
    if (c.stopped())
        return;
    auto& r = *c.result;
    if (!isfinite(*sum)) {
        r.failed = 2;
        return;
    }
    c.history->change = fabs(*sum - r.corr);
    r.corr = *sum;
    r.total = r.reference + r.corr;
}

// The look-ahead Jacobi update tests the returned amplitudes and supplies
// the next DIIS vector if the criterion asks for another iteration.
__global__ void measure(Cycle c, int slot, const double* maximum) {
    auto& h = *c.history;
    h.active = !c.stopped();
    if (!h.active)
        return;
    auto& r = *c.result;
    r.norm = sqrt(h.gram[slot * depth + slot]);
    r.maximum = *maximum;
    if (!isfinite(r.norm) || !isfinite(r.maximum)) {
        r.failed = 2;
        h.active = 0;
        return;
    }
    h.metrics.residual = fmax(h.incoming, r.norm);
    h.metrics.energy_change = h.change * units::kHartreeInEv;
}

__host__ __device__ Verdict amplitude_vote(const ConvergenceMetrics& m,
                                           double tol) {
    return m.residual < tol && m.energy_change < 1e-12 * units::kHartreeInEv
               ? Verdict::Converged
               : Verdict::Continue;
}
__global__ void vote_amplitudes(const ConvergenceMetrics* m, double tol,
                                const int* active, Verdict* vote) {
    if (*active)
        *vote = amplitude_vote(*m, tol);
}
class AmplitudeConverged final : public cuda::Criterion {
    double tol_;

  public:
    explicit AmplitudeConverged(double tol) : tol_(tol) {}
    std::string name() const override { return "uccsd_amplitude"; }
    bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const cuda::LoopState& state) override {
        return amplitude_vote(state.metrics, tol_);
    }
    DevicePolicy device_policy() const override {
        return [tol = tol_](const ConvergenceMetrics* m, BigInt,
                            const int* active, Verdict* vote, void* stream) {
            vote_amplitudes<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
                m, tol, active, vote);
        };
    }
};
__global__ void accept(Cycle c, int completed) {
    if (c.history->active && c.history->vote == Verdict::Converged)
        c.result->iterations = completed;
}

class AmplitudeStage final : public cuda::Component {
    const char* name_;
    std::function<void(int)> submit_;

  public:
    AmplitudeStage(const char* name, std::function<void(int)> submit)
        : name_(name), submit_(std::move(submit)) {}
    std::string name() const override { return name_; }
    void launch(const cuda::LaunchContext& ctx) override { submit_(ctx.step); }
};

class AmplitudeDriver final : public cuda::Driver<ATV::cc::Phase> {
    void validate_components() const override {}
    bool uses_electronic_frame() const override { return true; }

  public:
    explicit AmplitudeDriver(double tol) {
        add_criterion(AmplitudeConverged{tol});
    }
    void run(cuda::Context& ctx, cuda::Frame& frame, Cycle c, int cap,
             internal::UccsdWindow<Result>& window, int chunk) {
        auto stream = static_cast<cudaStream_t>(ctx.stream);
        auto policy = criteria_.front()->device_policy();
        build_borrowed_(ctx, frame);
        try {
            for (BigInt step = 0; step < cap; ++step) {
                if (step % chunk == 0 && !window.next())
                    break;
                step_borrowed_(ctx, frame, step);
                policy(&c.history->metrics, step, &c.history->active,
                       &c.history->vote, stream);
                accept<<<1, 1, 0, stream>>>(c, step + 1);
                if (step % chunk == chunk - 1)
                    window.publish(c.result);
            }
        } catch (...) {
            destroy_borrowed_(ctx, frame);
            throw;
        }
        destroy_borrowed_(ctx, frame);
    }
};

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("UCCSD cuBLAS failure "
                                 + std::to_string(status));
}
struct Resources {
    cublasHandle_t handle = nullptr;
    Result* host = nullptr;
    ~Resources() {
        if (handle)
            cublasDestroy(handle);
        if (host)
            cudaFreeHost(host);
    }
};
int blocks(int n) { return (n + 255) / 256; }
} // namespace

CCSD<UHF>::CCSD(UHF& mf, bool mix, int core, double tolerance, int cap)
    : diis(mix), frozen(core), tol(tolerance), max_iter(cap), mf_(mf) {
    if (core || !(tol > 0) || !std::isfinite(tol) || cap < 1)
        throw std::invalid_argument(
            "UCCSD requires frozen=0, positive finite tol and max_iter >= 1");
}
cpu::scf::CCSDResult CCSD<UHF>::run(const cpu::Frame& frame) {
    cpu::Frame copy(frame);
    return run(copy);
}
cpu::scf::CCSDResult CCSD<UHF>::run(cpu::Frame& frame) {
    result_ = {};
    norm_ = maximum_ = 0;
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return run(native);
        });
    cpu::Frame work(frame);
    mf_.ground_state_(work, *this);
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) =
        result_.e_tot * units::kHartreeInEv;
    return result_;
}

void CCSD<UHF>::solve(cuda::Context& ctx, cuda::Frame& frame,
                      const SCFWorkspace& ws,
                      const internal::DeltaScf& snapshot) {
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    int n = ws.n, na = mf_.n_alpha, nb = mf_.n_beta, o = na + nb, v = 2 * n - o;
    // Check flattened indices before evaluating products in cuBLAS integer widths.
    if (16LL * n * n * n * n > INT_MAX - 256)
        throw std::length_error("UCCSD spin tensor exceeds 32-bit indexing");
    int oo = o * o, vv = v * v, ov = o * v, n4 = n * n * n * n;
    using E = Excitation;
    int length = na * (n - na) + nb * (n - nb) + E::pairs(na) * E::pairs(n - na)
                 + E::pairs(nb) * E::pairs(n - nb)
                 + na * nb * (n - na) * (n - nb);
    size_t count = 5ULL * n4 + 4 * n * n + ov * 2 + 10ULL * ov * ov
                   + ov * (oo + vv) + oo + vv + oo * oo
                   + (2 * depth + 3ULL) * length + 2;
    size_t free_bytes, total_bytes;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    constexpr size_t workspace = 8 << 20;
    if (count * sizeof(double) + length * sizeof(Excitation) + workspace
        > free_bytes)
        throw std::length_error("Insufficient CUDA memory for UCCSD");
    thrust::device_vector<Excitation> index(length);
    thrust::device_vector<Result> result(1, Result{});
    thrust::device_vector<History> history(1, History{});
    thrust::device_vector<double> buffer(count, 0.);
    double* cursor = buffer.data().get();
    auto take = [&](size_t size) {
        if (size > count - static_cast<size_t>(cursor - buffer.data().get()))
            throw std::logic_error("UCCSD scratch overflow");
        auto p = cursor;
        cursor += size;
        return p;
    };
    auto tensor = [&](int x, int y, int z = 1, int w = 1) {
        return Tensor{take(x * y * z * w), y, z, w};
    };
    Orbitals u{n,
               o,
               na,
               snapshot.spins_[0].coefficients.data().get(),
               snapshot.spins_[1].coefficients.data().get(),
               {take(n4), take(n4), take(n4)}};
    auto tmp1 = take(n4), tmp2 = take(n4);
    Cycle c{o,
            v,
            length,
            tensor(2 * n, 2 * n),
            tensor(o, v),
            tensor(o, o, v, v),
            tensor(o, o, v, v),
            tensor(o, o, v, v),
            tensor(o, o, v, v),
            tensor(o, v, o, v),
            tensor(o, v, o, v),
            tensor(o, o, o, v),
            tensor(o, v, v, v),
            tensor(v, v),
            tensor(o, o),
            tensor(o, v),
            tensor(o, o, o, o),
            tensor(o, o, v, v),
            tensor(o, v, o, v),
            tensor(o, v, o, v),
            tensor(o, v, o, v),
            index.data().get(),
            take(length),
            take(length * depth),
            take(length * depth),
            take(length),
            take(length),
            history.data().get(),
            result.data().get()};
    auto sum = take(1), maximum = take(1);
    if (cursor != buffer.data().get() + count)
        throw std::logic_error("UCCSD scratch size mismatch");
    size_t bs = 0, bm = 0;
    ATV_CUDA_CHECK(
        cub::DeviceReduce::Sum(nullptr, bs, c.terms, sum, length, stream));
    ATV_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, bm, c.absolute, maximum,
                                          length, stream));
    thrust::device_vector<char> scratch(std::max(bs, bm)), blas(workspace);
    Resources res;
    ATV_CUDA_CHECK(cudaMallocHost(&res.host, sizeof(Result)));
    check(cublasCreate(&res.handle));
    check(cublasSetStream(res.handle, stream));
#ifndef ATV_GPU_HIP
    check(cublasSetWorkspace(res.handle, blas.data().get(), workspace));
#endif
    // Row-major products. Reversing operands gives cuBLAS column-major views.
    auto gemm = [&](int m, int p, int k, const double* a, const double* b,
                    double* out, bool ta = false, bool tb = false,
                    double alpha = 1, double beta = 0, int lda = 0, int ldb = 0,
                    int ldc = 0) {
        check(cublasDgemm(res.handle, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                          ta ? CUBLAS_OP_T : CUBLAS_OP_N, p, m, k, &alpha, b,
                          ldb ? ldb : (tb ? k : p), a, lda ? lda : (ta ? m : k),
                          &beta, out, ldc ? ldc : p));
    };
    internal::UccsdWindow<internal::DeltaStatus> scf(stream);
    internal::UccsdWindow<Result> cc(stream);
    constexpr int chunk = 4;
    for (int i = 0; i < mf_.max_iter; ++i) {
        if (i % chunk == 0 && !scf.next())
            break;
        mf_.step_stages_(ctx, frame, i);
        if (i % chunk == chunk - 1)
            scf.publish(snapshot.status_.data().get());
    }
    start<<<1, 1, 0, stream>>>(c.result, snapshot.status_.data().get());
    if (length) {
        // A transpose on each GEMM rotates the leading AO index to the
        // trailing MO index. Four rotations restore chemist order.
        for (int block = 0; block < 3; ++block) {
            const double* src = ws.ERI;
            for (int axis = 0; axis < 4; ++axis) {
                auto dest = axis == 3 ? u.mo[block] : axis % 2 ? tmp2 : tmp1;
                gemm(n * n * n, n, n, src,
                     block == 2 || (block == 1 && axis >= 2) ? u.cb : u.ca,
                     dest, true, true);
                src = dest;
            }
        }
        // Reuse the two rotation buffers for C H C^T, then the virtual ladder.
        for (int spin = 0; spin < 2; ++spin) {
            auto coeff = spin ? u.cb : u.ca;
            gemm(n, n, n, coeff, ws.Hcore, tmp1);
            gemm(n, n, n, tmp1, coeff, tmp2 + spin * n * n, false, true);
        }
        fock<<<4 * n * n, 64, 0, stream>>>(c, u, tmp2);
        integrals<<<blocks(std::max(oo, vv) * ov), 256, 0, stream>>>(c, u);
        initialize<<<blocks(length), 256, 0, stream>>>(c, u);
        auto evaluate = [&]() {
            energy<<<blocks(length), 256, 0, stream>>>(c);
            ATV_CUDA_CHECK(cub::DeviceReduce::Sum(
                scratch.data().get(), bs, c.terms, sum, length, stream));
            record<<<1, 1, 0, stream>>>(c, sum);
        };
        evaluate();
        auto jacobi = [&](int slot) {
            dress<<<blocks(ov * ov), 256, 0, stream>>>(c);
            gemm(v, v, oo * v, c.half.data, c.g.data, c.fv.data, true, false,
                 -.5);
            gemm(o, o, o * vv, c.g.data, c.half.data, c.fo.data, false, true,
                 .5);
            gemm(ov, 1, ov, c.interaction.data, c.t.data, c.fm.data);
            one_body<<<blocks(std::max(oo, vv)), 256, 0, stream>>>(c);
            gemm(oo, oo, vv, c.g.data, c.tau.data, c.occupied.data, false, true,
                 .25);
            occupied_ladder<<<blocks(oo * oo), 256, 0, stream>>>(c, u);
            gemm(oo, vv, oo, c.occupied.data, c.tau.data, c.ladder.data, true,
                 false, .5);
            // Fuse independent ab tiles in both contiguous rotation buffers.
            // Contract all ef at once so no two products share an output.
            const int slab = 2 * n4 / vv;
            for (int ab = 0; ab < vv; ab += slab) {
                int rows = std::min(slab, vv - ab);
                gemm(rows, vv, oo, c.tau.data + ab, c.g.data, tmp1, true, false,
                     .25, 0, vv);
                virtual_ladder<<<blocks(rows * vv), 256, 0, stream>>>(
                    c, u, tmp1, ab, rows);
                gemm(oo, rows, vv, c.tau.data, tmp1, c.ladder.data + ab, false,
                     true, .5, 1, vv, vv, vv);
            }
            gemm(ov, ov, ov, c.interaction.data, c.left.data, c.right.data,
                 false, true, -1, 1);
            permute<<<blocks(ov * ov), 256, 0, stream>>>(c, false);
            gemm(ov, ov, ov, c.left.data, c.right.data, c.ring.data);
            permute<<<blocks(ov * ov), 256, 0, stream>>>(c, true);
            gemm(ov, ov, ov, c.left.data, c.right.data, c.ring.data, false,
                 false, 1, 1);
            // Reuse dead ring operands for the doubles-only dressed F blocks.
            ATV_CUDA_CHECK(cudaMemcpyAsync(c.left.data, c.fv.data,
                                           vv * sizeof(double),
                                           cudaMemcpyDeviceToDevice, stream));
            ATV_CUDA_CHECK(cudaMemcpyAsync(c.right.data, c.fo.data,
                                           oo * sizeof(double),
                                           cudaMemcpyDeviceToDevice, stream));
            gemm(v, v, o, c.t.data, c.fm.data, c.left.data, true, false, -.5,
                 1);
            gemm(o, o, v, c.fm.data, c.t.data, c.right.data, false, true, .5,
                 1);
            singles<<<ov, 256, 0, stream>>>(c, tmp1);
            update<<<blocks(length), 256, 0, stream>>>(c, slot, tmp1);
            gemm(depth, depth, length, c.errors, c.errors, c.history->gram,
                 false, true);
            ATV_CUDA_CHECK(cub::DeviceReduce::Max(
                scratch.data().get(), bm, c.absolute, maximum, length, stream));
        };
        AmplitudeDriver amplitudes(tol);
        using Phase = ATV::cc::Phase;
        amplitudes.on(Phase::update)
            .add(AmplitudeStage{"uccsd_update", [&](int step) {
                                    if (!step)
                                        jacobi(0);
                                    weights<<<1, 1, 0, stream>>>(
                                        c, step % depth, maximum, diis);
                                }});
        amplitudes.on(Phase::mix)
            .add(AmplitudeStage{"uccsd_mix", [&](int step) {
                                    mix<<<blocks(length), 256, 0, stream>>>(
                                        c, step % depth);
                                }});
        amplitudes.on(Phase::energy)
            .add(AmplitudeStage{"uccsd_energy", [&](int) { evaluate(); }});
        amplitudes.on(Phase::check)
            .add(AmplitudeStage{"uccsd_check", [&](int step) {
                                    int next = (step + 1) % depth;
                                    jacobi(next);
                                    measure<<<1, 1, 0, stream>>>(c, next,
                                                                 maximum);
                                }});
        amplitudes.run(ctx, frame, c, max_iter, cc, chunk);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(res.host, c.result, sizeof(Result),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto& r = *res.host;
    if (r.failed == 1)
        throw std::runtime_error(
            "CUDA UCCSD: UHF did not converge or eigensolver failed");
    if (r.failed == 3)
        throw std::invalid_argument(
            "CUDA UCCSD: invalid spin-conserving denominator");
    if (r.failed)
        throw std::runtime_error("CUDA UCCSD: nonfinite increment or energy");
    if (length && !r.iterations)
        throw std::invalid_argument("CCSD: amplitudes did not converge");
    mf_.energy_ha_ = r.reference;
    mf_.iterations_ = r.scf_steps;
    result_ = {r.corr, length ? r.total : r.reference, r.iterations, true};
    norm_ = r.norm;
    maximum_ = r.maximum;
}
} // namespace ATV::cuda::scf
