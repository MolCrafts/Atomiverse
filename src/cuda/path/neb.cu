#include "../potentials/internal/topology_types.cuh"
#include "atomiverse/core/compensated_sum.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/path/internal/neb.h"
#include "atomiverse/cuda/path/path_driver.cuh"
#include "atomiverse/potentials/class2/terms.h"
#include <cub/device/device_reduce.cuh>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

namespace ATV::cuda::internal {
namespace {
constexpr int block = 256;
using Peak = cub::KeyValuePair<int, double>;
using ATV::internal::CompensatedSum;

struct Combine {
    __device__ CompensatedSum operator()(CompensatedSum a,
                                         CompensatedSum b) const {
        return a += b;
    }
};

struct Image {
    double stress[6], forward, backward, norm, dot, wn, wp;
    unsigned long long max2;
};
struct Control {
    int count, next, climber, error;
    double sy, ss, yy, gamma;
    unsigned long long maximum;
};
struct Work {
    int n, dim, h;
    double *energy, *x, *g, *tau, *q, *oldx, *oldg, *s, *y, *rho, *alpha, *dot;
    Image* images;
    Control* state;
    Peak* peak;
};

template <int N>
__device__ auto reduce(::cuda::std::array<double, N> values) {
    using R = cub::BlockReduce<::cuda::std::array<double, N>, block>;
    __shared__ typename R::TempStorage temp;
    return R(temp).Reduce(values, SumComponents<double, N>{});
}

__global__ void clear_band(ReplicaBand band, Work w) {
    int i = blockIdx.x * block + threadIdx.x, j = blockIdx.y;
    if (i >= w.n)
        return;
    auto& a = band.frames[j].atoms;
    int k = 3 * (j * w.n + i);
    w.g[k] = w.g[k + 1] = w.g[k + 2] = 0;
    w.x[k] = load_position(a.x, a.x_corr, i);
    w.x[k + 1] = load_position(a.y, a.y_corr, i);
    w.x[k + 2] = load_position(a.z, a.z_corr, i);
    if (!i) {
        w.images[j] = {};
        w.energy[j] = 0;
        if (!j) {
            auto& c = *w.state;
            c.maximum = 0;
            c.ss = c.sy = c.yy = 0;
        }
    }
}

__global__ void bonded(ReplicaBand band, Work w, Box box,
                       const BondClass2Coeff* rows, bool harmonic) {
    int k = blockIdx.x * block + threadIdx.x, j = blockIdx.y;
    auto& f = band.frames[j];
    auto& b = f.bonds;
    ::cuda::std::array<double, 7> sum{};
    if (k < *b.n_bonds) {
        int i = b.atomi[k], l = b.atomj[k];
        auto x = w.x + 3 * j * w.n;
        double dx = x[3 * i] - x[3 * l], dy = x[3 * i + 1] - x[3 * l + 1],
               dz = x[3 * i + 2] - x[3 * l + 2];
        box.min_image(dx, dy, dz);
        using namespace potentials::class2;
        Vec leg[1] = {{dx, dy, dz}};
        auto row = rows[b.type[k]];
        auto term = Tuple<BondClass2Coeff>::eval(row, leg);
        if (harmonic && row.r0 == 0) {
            term.energy = row.k2 * (dx * dx + dy * dy + dz * dz);
            term.f[0] = leg[0] * (-2 * row.k2);
        }
        auto v = term.f[0];
        sum = {term.energy, dx * v.x, dy * v.y, dz * v.z,
               dx * v.y,    dx * v.z, dy * v.z};
        // The optimizer consumes gradients directly. Quantizing the
        // physical force before projection perturbs small residuals.
        if (j && j + 1 < band.size) {
            auto g = w.g + 3 * j * w.n;
            atomicAdd(g + 3 * i, -v.x);
            atomicAdd(g + 3 * i + 1, -v.y);
            atomicAdd(g + 3 * i + 2, -v.z);
            atomicAdd(g + 3 * l, v.x);
            atomicAdd(g + 3 * l + 1, v.y);
            atomicAdd(g + 3 * l + 2, v.z);
        }
    }
    auto total = reduce<7>(sum);
    if (!threadIdx.x) {
        atomicAdd(w.energy + j, total[0]);
        for (int d = 0; d < 6; ++d)
            atomicAdd(w.images[j].stress + d, total[d + 1]);
    }
}

__global__ void weights(ReplicaBand band, Work w, const long long* step,
                        bool climb, int after) {
    int j = blockIdx.x * block + threadIdx.x;
    if (j >= band.size)
        return;
    double e = w.energy[j];
    band.frames[j].scalars->energy = e;
    if (!isfinite(e))
        atomicExch(&w.state->error, 2);
    if (!j)
        w.state->climber = climb && *step >= after ? w.peak->key + 1 : -1;
    if (!j || j == band.size - 1)
        return;
    auto& r = w.images[j];
    double a = w.energy[j + 1], b = w.energy[j - 1];
    r.wn = r.wp = 1;
    if (a > e && e > b)
        r.wp = 0;
    else if (a < e && e < b)
        r.wn = 0;
    else {
        double u = fabs(a - e), v = fabs(b - e), m = fmax(u, v);
        if (!(m > 0) || !isfinite(m)) {
            atomicExch(&w.state->error, 1);
            return;
        }
        (a > b ? r.wp : r.wn) = fmin(u, v) / m;
    }
}

__global__ void tangent(Work w) {
    int i = blockIdx.x * block + threadIdx.x, j = blockIdx.y + 1;
    auto& r = w.images[j];
    ::cuda::std::array<double, 3> sum{};
    if (i < w.n) {
        for (int d = 0; d < 3; ++d) {
            int k = 3 * (j * w.n + i) + d;
            double u = w.x[k + 3 * w.n] - w.x[k], v = w.x[k] - w.x[k - 3 * w.n];
            double t = r.wn * u + r.wp * v;
            w.tau[k] = t;
            sum[0] += u * u;
            sum[1] += v * v;
            sum[2] += t * t;
        }
    }
    auto total = reduce<3>(sum);
    if (!threadIdx.x) {
        atomicAdd(&r.forward, total[0]);
        atomicAdd(&r.backward, total[1]);
        atomicAdd(&r.norm, total[2]);
    }
}

// Normalize before taking the dot product. Projecting an almost
// parallel force subtracts two large terms and is sensitive to rounding.
__global__ void normalize(Work w) {
    int i = blockIdx.x * block + threadIdx.x, j = blockIdx.y + 1;
    auto& r = w.images[j];
    double norm = sqrt(r.norm), dot = 0;
    if (i < w.n && norm > 0) {
        for (int d = 0; d < 3; ++d) {
            int k = 3 * (j * w.n + i) + d;
            w.tau[k] /= norm;
            dot -= w.tau[k] * w.g[k];
        }
    }
    using R = cub::BlockReduce<double, block>;
    __shared__ R::TempStorage temp;
    double sum = R(temp).Sum(dot);
    if (!threadIdx.x)
        atomicAdd(&r.dot, sum);
}

__global__ void project(ReplicaBand band, Work w, double spring) {
    int i = blockIdx.x * block + threadIdx.x, j = blockIdx.y + 1;
    auto& r = w.images[j];
    double norm = sqrt(r.norm), a = sqrt(r.forward), b = sqrt(r.backward);
    if (norm <= 1e-12 * (r.wn * a + r.wp * b) || !isfinite(norm)) {
        if (!threadIdx.x)
            atomicExch(&w.state->error, 1);
        return;
    }
    double correction =
        j == w.state->climber ? -2 * r.dot : spring * (a - b) - r.dot;
    double m = 0;
    if (i < w.n) {
        for (int d = 0; d < 3; ++d) {
            int k = 3 * (j * w.n + i) + d;
            double g = w.g[k] - correction * w.tau[k];
            w.g[k] = g;
            m += g * g;
        }
        if (!isfinite(m))
            atomicExch(&w.state->error, 2);
    }
    using R = cub::BlockReduce<double, block>;
    __shared__ R::TempStorage temp;
    double mx = R(temp).Reduce(m, ::cuda::maximum<>{});
    if (!threadIdx.x)
        atomicMax(&r.max2, __double_as_longlong(mx));
}

// An extra ring slot holds the candidate until the curvature check accepts it.
__global__ void difference(Work w, const long long* step) {
    int k = blockIdx.x * block + threadIdx.x;
    double s = 0, y = 0;
    if (k < w.dim) {
        if (*step) {
            s = w.x[k] - w.oldx[k];
            y = w.g[k] - w.oldg[k];
            size_t offset = size_t(w.state->next) * w.dim + k;
            w.s[offset] = s;
            w.y[offset] = y;
        }
        w.oldx[k] = w.x[k];
        w.oldg[k] = w.q[k] = w.g[k];
    }
    using R = cub::BlockReduce<CompensatedSum, block>;
    __shared__ R::TempStorage temp;
    auto sy = R(temp).Reduce(CompensatedSum{s * y}, Combine{});
    __syncthreads();
    auto yy = R(temp).Reduce(CompensatedSum{y * y}, Combine{});
    __syncthreads();
    auto ss = R(temp).Reduce(CompensatedSum{s * s}, Combine{});
    if (!threadIdx.x) {
        atomicAdd(&w.state->sy, double(sy));
        atomicAdd(&w.state->ss, double(ss));
        atomicAdd(&w.state->yy, double(yy));
    }
}

__global__ void accept(Work w) {
    auto& c = *w.state;
    if (c.sy > 1e-12 * sqrt(c.ss) * sqrt(c.yy) && c.sy > 0) {
        w.rho[c.next] = 1 / c.sy;
        c.gamma = c.yy > 1e-30 ? 1 / (w.rho[c.next] * c.yy) : 1;
        c.next = (c.next + 1) % (w.h + 1);
        c.count = min(c.count + 1, w.h);
    }
}

// Sweep from newest to oldest and back. Each update also accumulates
// the next inner product, with separate outputs to avoid a grid barrier.
__global__ void recursion(Work w, int pass) {
    auto& c = *w.state;
    int age = pass < w.h ? pass : 2 * w.h - 1 - pass;
    if (age >= c.count)
        return;
    int k = blockIdx.x * block + threadIdx.x;
    int slot = pass < 0 ? 0 : (c.next + w.h - age) % (w.h + 1);
    size_t index = size_t(slot) * w.dim + k;
    double value = 0;
    if (k < w.dim) {
        double q = w.q[k];
        if (pass >= 0) {
            double coeff = w.rho[slot] * w.dot[pass];
            if (pass < w.h) {
                if (!k)
                    w.alpha[slot] = coeff;
                q -= coeff * w.y[index];
                if (age == c.count - 1)
                    q *= c.gamma;
            } else
                q += (w.alpha[slot] - coeff) * w.s[index];
            w.q[k] = q;
        }
        if (pass < 0)
            value =
                c.count
                    ? q * w.s[size_t((c.next + w.h) % (w.h + 1)) * w.dim + k]
                    : 0;
        else if (pass < w.h && age + 1 < c.count)
            value = q * w.s[size_t((slot + w.h) % (w.h + 1)) * w.dim + k];
        else if (pass < w.h)
            value = q * w.y[index];
        else if (age)
            value = q * w.y[size_t((slot + 1) % (w.h + 1)) * w.dim + k];
    }
    using R = cub::BlockReduce<CompensatedSum, block>;
    __shared__ R::TempStorage temp;
    double sum = double(R(temp).Reduce(CompensatedSum{value}, Combine{}));
    if (!threadIdx.x && pass < 2 * w.h - 1) {
        int next = pass >= 0 && pass < w.h && age == c.count - 1
                       ? 2 * w.h - c.count
                       : pass + 1;
        atomicAdd(w.dot + next, sum);
    }
}

__global__ void maximum(Work w) {
    int k = blockIdx.x * block + threadIdx.x;
    using R = cub::BlockReduce<double, block>;
    __shared__ R::TempStorage temp;
    double m =
        R(temp).Reduce(k < w.dim ? fabs(w.q[k]) : 0., ::cuda::maximum<>{});
    if (!threadIdx.x)
        atomicMax(&w.state->maximum, __double_as_longlong(m));
}

__global__ void move_band(ReplicaBand band, Work w, double limit) {
    int i = blockIdx.x * block + threadIdx.x, j = blockIdx.y + 1;
    if (i >= w.n)
        return;
    double m = __longlong_as_double(w.state->maximum),
           scale = m > limit ? limit / m : 1;
    auto& a = band.frames[j].atoms;
    int k = 3 * (j * w.n + i);
    store_position(a.x, a.x_corr, i, w.x[k] - scale * w.q[k]);
    store_position(a.y, a.y_corr, i, w.x[k + 1] - scale * w.q[k + 1]);
    store_position(a.z, a.z_corr, i, w.x[k + 2] - scale * w.q[k + 2]);
}

__global__ void verdict(ReplicaBand band, Work w, double tolerance,
                        bool climb) {
    int j = blockIdx.x * block + threadIdx.x;
    if (j < band.size)
        band.converged[j] =
            w.state->error
            || ((!climb || w.state->climber >= 0)
                && sqrt(__longlong_as_double(w.images[j].max2)) < tolerance);
}

struct BandBonds final : Potential, BandOperation {
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    Work w{};
    thrust::device_vector<BondClass2Coeff> rows;
    bool harmonic;
    std::string name() const override { return "neb_bonds"; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override {
        require_topology_types("NEB", ctx.frame.bonds.type, ctx.frame.n_bonds(),
                               rows.size());
    }
    void launch(const LaunchContext& ctx) override {
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        auto band = *ctx.runtime.replicas;
        clear_band<<<dim3((w.n - 1) / block + 1, band.size), block, 0,
                     stream>>>(band, w);
        int count = ctx.frame.n_bonds();
        if (count)
            bonded<<<dim3((count - 1) / block + 1, band.size), block, 0,
                     stream>>>(band, w, ctx.runtime.host_box, rows.data().get(),
                               harmonic);
    }
};

struct BandStep final : Optimizer, BandOperation {
    Work w{};
    double spring, tolerance, limit;
    bool climb;
    int after;
    size_t bytes = 0;
    thrust::device_vector<char> scratch;
    std::string name() const override { return "neb_lbfgs"; }
    bool graph_capturable() const override { return true; }
    void launch(const LaunchContext& ctx) override {
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        auto band = *ctx.runtime.replicas;
        int m = band.size, tiles = (w.dim - 1) / block + 1;
        dim3 grid((w.n - 1) / block + 1, m - 2);
        ATV_CUDA_CHECK(cub::DeviceReduce::ArgMax(
            scratch.data().get(), bytes, w.energy + 1, w.peak, m - 2, stream));
        weights<<<(m + block - 1) / block, block, 0, stream>>>(
            band, w, ctx.runtime.device_step, climb, after);
        tangent<<<grid, block, 0, stream>>>(w);
        normalize<<<grid, block, 0, stream>>>(w);
        project<<<grid, block, 0, stream>>>(band, w, spring);
        difference<<<tiles, block, 0, stream>>>(w, ctx.runtime.device_step);
        ATV_CUDA_CHECK(
            cudaMemsetAsync(w.dot, 0, sizeof(double) * 2 * w.h, stream));
        accept<<<1, 1, 0, stream>>>(w);
        for (int p = -1; p < 2 * w.h; ++p)
            recursion<<<tiles, block, 0, stream>>>(w, p);
        maximum<<<tiles, block, 0, stream>>>(w);
        move_band<<<grid, block, 0, stream>>>(band, w, limit);
        verdict<<<(m + block - 1) / block, block, 0, stream>>>(
            band, w, tolerance, climb);
    }
};
} // namespace

void EvaluatedBand::run(cpu::Frame& initial,
                        const cpu::LinearInterpolation& expansion,
                        const std::vector<BondClass2Coeff>& rows, bool harmonic,
                        double spring, bool climbing, int warmup,
                        double tolerance, double limit, int memory,
                        int budget) {
    int n = initial.nlocal(), m = expansion.n_replicas();
    if (m > 65535 || memory > INT_MAX / 2 || n > INT_MAX / 3 / m)
        throw std::invalid_argument("NEB band too large");
    int dim = n * 3 * m;
    size_t slots = size_t(memory) + 1;
    if (slots > SIZE_MAX / sizeof(double) / dim / 4)
        throw std::invalid_argument("NEB history too large");
    thrust::device_vector<double> data(m + size_t(dim) * (6 + 2 * slots)
                                       + 4 * slots);
    thrust::device_vector<Image> images(m);
    thrust::device_vector<Control> state(1);
    thrust::device_vector<Peak> peak(1);
    double* a = data.data().get() + m;
    double* s = a + 6 * size_t(dim);
    double* rho = s + 2 * slots * dim;
    Work w{n,
           dim,
           memory,
           data.data().get(),
           a,
           a + dim,
           a + 2LL * dim,
           a + 3LL * dim,
           a + 4LL * dim,
           a + 5LL * dim,
           s,
           s + slots * dim,
           rho,
           rho + slots,
           rho + 2 * slots,
           images.data().get(),
           state.data().get(),
           peak.data().get()};
    BandBonds bonds;
    bonds.w = w;
    bonds.harmonic = harmonic;
    bonds.rows = rows;
    BandStep step;
    step.w = w;
    step.spring = spring;
    step.climb = climbing;
    step.after = warmup;
    step.tolerance = tolerance;
    step.limit = limit;
    ATV_CUDA_CHECK(cub::DeviceReduce::ArgMax(nullptr, step.bytes, w.energy + 1,
                                             w.peak, m - 2));
    step.scratch.resize(step.bytes);
    PathDriver driver;
    driver.set_units(units::frame_profile(initial));
    driver.on(ATV::path::Phase::force).add_ref(bonds);
    driver.on(ATV::path::Phase::search_direction).add_ref(step);
    driver.build();
    auto staging = initial;
    steps = driver.run(staging, expansion, budget);
    Control c = state[0];
    if (c.error == 1)
        throw std::invalid_argument(
            "NEB: undefined tangent; check image spacing and energies");
    if (c.error)
        throw std::runtime_error("NEB: nonfinite energy or force");
    climber = c.climber;
    converged = driver.converged();
    thrust::host_vector<Image> result = images;
    stress.resize(m);
    for (int j = 0; j < m; ++j)
        std::copy_n(result[j].stress, 6, stress[j].begin());
    x.resize(dim);
    g.resize(dim);
    energy.resize(m);
    ATV_CUDA_CHECK(cudaMemcpy(x.data(), w.x, sizeof(double) * dim,
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(g.data(), w.g, sizeof(double) * dim,
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(energy.data(), w.energy, sizeof(double) * m,
                              cudaMemcpyDeviceToHost));
}
} // namespace ATV::cuda::internal
