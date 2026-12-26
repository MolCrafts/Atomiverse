/// @file cuda/dynamics/qeq.cu
/// @brief Paired Jacobi-PCG on the full geometric neighbor CSR.
#include "atomiverse/core/internal/qeq_pcg.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/qeq.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ATV::cuda::md {
namespace {
namespace pcg = ATV::internal::qeq;
using Vec = ::cuda::std::array<double, 2>;
struct Param {
    int type;
    double chi, eta;
};
struct Control {
    Vec initial, rho, alpha, beta;
    bool active[2];
    int failed;
    double u, energy;
};
struct Work {
    int n;
    Vec *x, *r, *p, *hp, *coeff, *partial;
    Control* c;
};

enum class Stage { initial, curvature, residual, check, constraint, objective };

// Two fixed CUB block reductions. Only the first pass needs global scratch,
// one pair per block, so there is no DeviceReduce temporary storage to query.
__device__ void partial(Vec v, Vec* out) {
    using Reduce = cub::BlockReduce<Vec, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    Vec sum = Reduce(temp).Reduce(v, SumComponents<double, 2>{});
    if (threadIdx.x == 0)
        out[blockIdx.x] = sum;
}

__global__ void finish(Work w, int blocks, Stage stage, double total) {
    Control& c = *w.c;
    if ((stage == Stage::curvature || stage == Stage::residual) && !c.active[0]
        && !c.active[1])
        return;
    Vec v{};
    for (int i = threadIdx.x; i < blocks; i += blockDim.x)
        v = SumComponents<double, 2>{}(v, w.partial[i]);
    using Reduce = cub::BlockReduce<Vec, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage temp;
    const Vec sum = Reduce(temp).Reduce(v, SumComponents<double, 2>{});
    if (threadIdx.x != 0)
        return;
    if (stage == Stage::constraint) {
        c.u = (sum[0] - total) / sum[1];
        if (!(sum[1] < 0) || !isfinite(sum[1]) || !isfinite(c.u))
            c.failed = 1;
        return;
    }
    if (stage == Stage::objective) {
        c.energy = 0.5 * (sum[0] + c.u * total);
        if (sum[1] != 0 || !isfinite(c.energy))
            c.failed = 1;
        return;
    }
    for (int d = 0; d < 2; ++d) {
        double a = sum[d];
        if (!isfinite(a))
            c.failed = 1;
        switch (stage) {
        case Stage::initial:
            c.initial[d] = c.rho[d] = a;
            c.active[d] = a > 0;
            break;
        case Stage::curvature:
            if (c.active[d]) {
                if (!(a > 0))
                    c.failed = 1;
                c.alpha[d] = c.rho[d] / a;
                if (!isfinite(c.alpha[d]))
                    c.failed = 1;
            }
            break;
        case Stage::residual:
            if (c.active[d]) {
                c.beta[d] = a / c.rho[d];
                c.rho[d] = a;
                c.active[d] = a > pcg::residual_tol_sq * c.initial[d];
            }
            break;
        case Stage::check:
            if (c.active[d] && !c.failed)
                c.failed = 2;
            else if (!c.failed && a > pcg::recomputed_tol_sq * c.initial[d])
                c.failed = 1;
            break;
        default:
            break;
        }
    }
}

__global__ void initialize(Work w, const Param* params, int count,
                           const int* types) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Vec dot{};
    if (i < w.n) {
        int t = 0;
        while (t < count && params[t].type != types[i])
            ++t;
        if (t == count) {
            w.coeff[i] = {NAN, NAN};
            w.x[i] = w.r[i] = w.p[i] = {};
            atomicExch(&w.c->failed, 1);
        } else {
            const Param a = params[t];
            w.coeff[i] = {a.chi, a.eta};
            w.x[i] = {};
            w.r[i] = {-a.chi, -1};
            for (int d = 0; d < 2; ++d) {
                w.p[i][d] = w.r[i][d] / a.eta;
                dot[d] = w.r[i][d] * w.p[i][d];
            }
        }
    }
    partial(dot, w.partial);
}

// Slot order changes at rebuild. All Krylov vectors stay in Frame order.
// Every lane participates in the broadcasts, including padding lanes.
__global__ void multiply(Work w, PairList list, Box geometry, double k,
                         double rc2, bool check) {
    if (!check && !w.c->active[0] && !w.c->active[1])
        return;
    constexpr int width = kOpenmmClusterSize;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int ci = slot / width;
    Vec dot{};
    if (ci < list.num_clusters) {
        const int i = list.cl_orig_index[slot];
        const Vec* v = check ? w.x : w.p;
        const Box box = geometry.current();
        const double x = list.cl_x[slot], y = list.cl_y[slot],
                     z = list.cl_z[slot];
        Vec hv{};
        if (i >= 0) {
            if (!isfinite(x) || !isfinite(y) || !isfinite(z))
                atomicExch(&w.c->failed, 1);
            for (int d = 0; d < 2; ++d)
                hv[d] = w.coeff[i][1] * v[i][d];
        }
        for (int e = list.cl_row_ptr[ci]; e < list.cl_row_ptr[ci + 1]; ++e) {
            int s = list.cl_col_idx[e] * width + slot % width;
            int j = list.cl_orig_index[s];
            Vec b = j >= 0 ? v[j] : Vec{};
            const double bx = list.cl_x[s], by = list.cl_y[s],
                         bz = list.cl_z[s];
            for (int lane = 0; lane < width; ++lane) {
                int row = warp::shuffle(j, lane);
                double dx = x - warp::shuffle(bx, lane),
                       dy = y - warp::shuffle(by, lane),
                       dz = z - warp::shuffle(bz, lane);
                Vec q{warp::shuffle(b[0], lane), warp::shuffle(b[1], lane)};
                if (i < 0 || row < 0 || i == row)
                    continue;
                box.min_image(dx, dy, dz);
                double r2 = dx * dx + dy * dy + dz * dz;
                if (!(r2 > 0) || !isfinite(r2))
                    atomicExch(&w.c->failed, 1);
                else if (r2 <= rc2) {
                    const double h = k / sqrt(r2);
                    for (int d = 0; d < 2; ++d)
                        hv[d] += h * q[d];
                }
            }
        }
        if (i >= 0) {
            w.hp[i] = hv;
            for (int d = 0; d < 2; ++d) {
                const double r = hv[d] + (d == 0 ? w.coeff[i][0] : 1.);
                dot[d] = check ? r * r / w.coeff[i][1] : hv[d] * v[i][d];
            }
        }
    }
    partial(dot, w.partial);
}

__global__ void advance(Work w) {
    if (!w.c->active[0] && !w.c->active[1])
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Vec dot{};
    if (i < w.n) {
        for (int d = 0; d < 2; ++d) {
            if (!w.c->active[d])
                continue;
            w.x[i][d] += w.c->alpha[d] * w.p[i][d];
            double r = w.r[i][d] - w.c->alpha[d] * w.hp[i][d];
            w.r[i][d] = r;
            dot[d] = r * r / w.coeff[i][1];
        }
    }
    partial(dot, w.partial);
}

__global__ void direction(Work w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n)
        return;
    for (int d = 0; d < 2; ++d)
        if (w.c->active[d])
            w.p[i][d] = w.r[i][d] / w.coeff[i][1] + w.c->beta[d] * w.p[i][d];
}

__global__ void sums(Work w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    partial(i < w.n ? w.x[i] : Vec{}, w.partial);
}

__global__ void objective(Work w, double* solution) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Vec value{};
    if (i < w.n && !w.c->failed) {
        double q = w.x[i][0] - w.c->u * w.x[i][1];
        solution[i] = q;
        if (!isfinite(static_cast<force_t>(q)))
            value[1] = 1;
        value[0] = q * w.coeff[i][0];
    }
    partial(value, w.partial);
}

// No Frame row may change until the whole candidate passes both checks.
__global__ void publish(Work w, force_t* charge, const double* solution) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.n && !w.c->failed)
        charge[i] = static_cast<force_t>(solution[i]);
}
} // namespace

struct QEq::State {
    std::vector<Param> params;
    Param* types = nullptr;
    Work w{};
    double* solution = nullptr;
    int blocks = 0;
    void release() {
        if (types)
            cudaFree(types);
        if (w.x)
            cudaFree(w.x);
        if (w.c)
            cudaFree(w.c);
        if (solution)
            cudaFree(solution);
        types = nullptr;
        solution = nullptr;
        w = {};
    }
    ~State() { release(); }
};

QEq::QEq(double radius) : cutoff(radius), state_(std::make_unique<State>()) {
    if (!(cutoff > 0) || !std::isfinite(cutoff))
        throw std::invalid_argument("QEq: invalid cutoff");
}
QEq::~QEq() = default;
QEq::QEq(QEq&&) noexcept = default;
QEq& QEq::operator=(QEq&&) noexcept = default;

QEq& QEq::set_type(int type, double chi, double eta) & {
    if (!std::isfinite(chi) || !(eta > 0) || !std::isfinite(eta))
        throw std::invalid_argument(
            "QEq: require finite chi and positive finite eta");
    if (state_->types)
        throw std::logic_error("QEq: register types before building the run");
    auto& params = state_->params;
    auto it = std::find_if(params.begin(), params.end(),
                           [&](Param p) { return p.type == type; });
    if (it == params.end())
        params.push_back({type, chi, eta});
    else
        *it = {type, chi, eta};
    return *this;
}
QEq QEq::set_type(int type, double chi, double eta) && {
    set_type(type, chi, eta);
    return std::move(*this);
}

std::uint64_t QEq::graph_epoch() const {
    return std::bit_cast<std::uint64_t>(cutoff) * 0x9E3779B97F4A7C15ull
           ^ std::bit_cast<std::uint64_t>(qtot);
}

void QEq::build(const BuildContext& ctx) {
    auto& s = *state_;
    auto& md = ctx.runtime.md;
    const int n = ctx.frame.n_atoms();
    if (!(cutoff > 0) || !std::isfinite(cutoff) || !std::isfinite(qtot))
        throw std::invalid_argument("QEq: invalid cutoff or total charge");
    if (n != ctx.frame.n_local() || ctx.frame.n_ghost())
        throw std::runtime_error("QEq: requires the full Frame on one device");
    if (!md.pair_list || md.neighbor_cutoff < cutoff)
        throw std::runtime_error(
            "QEq: set a neighbor list covering the QEq cutoff");
    if (s.params.empty()
        || (n && (!ctx.frame.atoms.type || !ctx.frame.atoms.charge)))
        throw std::runtime_error(
            "QEq: supply Frame types, charges and set_type parameters");
    if (!n)
        return;
    std::vector<int> types(n);
    ATV_CUDA_CHECK(cudaMemcpy(types.data(), ctx.frame.atoms.type,
                              n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int type : types)
        if (std::none_of(s.params.begin(), s.params.end(),
                         [&](Param p) { return p.type == type; }))
            throw std::runtime_error("QEq: missing set_type for type "
                                     + std::to_string(type));
    s.release();
    auto& w = s.w;
    w.n = n;
    const size_t cap = ctx.frame.capacity();
    s.blocks = grid_size(md.pair_list->num_clusters * kOpenmmClusterSize);
    ATV_CUDA_CHECK(device_malloc(&s.types, s.params.size() * sizeof(Param)));
    ATV_CUDA_CHECK(cudaMemcpy(s.types, s.params.data(),
                              s.params.size() * sizeof(Param),
                              cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(device_malloc(&w.c, sizeof(Control)));
    ATV_CUDA_CHECK(cudaMemset(w.c, 0, sizeof(Control)));
    ATV_CUDA_CHECK(device_malloc(&s.solution, cap * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&w.x, (5 * cap + s.blocks) * sizeof(Vec)));
    w.r = w.x + cap;
    w.p = w.r + cap;
    w.hp = w.p + cap;
    w.coeff = w.hp + cap;
    w.partial = w.coeff + cap;
    md.dynamic_charges = true;
}

void QEq::launch(const LaunchContext& ctx) {
    auto& s = *state_;
    Work w = s.w;
    if (!w.n)
        return;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    if (!(cutoff > 0 && cutoff <= ctx.runtime.md.neighbor_cutoff)
        || !std::isfinite(qtot))
        throw std::invalid_argument(
            "QEq: invalid total charge or uncovered cutoff");
    const auto& list = *ctx.runtime.md.pair_list;
    const double k = ctx.runtime.units.coulomb_constant();
    auto reduce = [&](Stage stage) {
        finish<<<1, kDefaultBlock, 0, stream>>>(w, s.blocks, stage, qtot);
    };
    initialize<<<s.blocks, kDefaultBlock, 0, stream>>>(
        w, s.types, s.params.size(), ctx.frame.atoms.type);
    reduce(Stage::initial);
    // A fixed graph shape. Inactive right-hand sides stay frozen independently.
    for (int iter = 0; iter < pcg::max_iterations; ++iter) {
        multiply<<<s.blocks, kDefaultBlock, 0, stream>>>(
            w, list, ctx.runtime.host_box, k, cutoff * cutoff, false);
        reduce(Stage::curvature);
        advance<<<s.blocks, kDefaultBlock, 0, stream>>>(w);
        reduce(Stage::residual);
        direction<<<s.blocks, kDefaultBlock, 0, stream>>>(w);
    }
    multiply<<<s.blocks, kDefaultBlock, 0, stream>>>(
        w, list, ctx.runtime.host_box, k, cutoff * cutoff, true);
    reduce(Stage::check);
    sums<<<s.blocks, kDefaultBlock, 0, stream>>>(w);
    reduce(Stage::constraint);
    objective<<<s.blocks, kDefaultBlock, 0, stream>>>(w, s.solution);
    reduce(Stage::objective);
    publish<<<s.blocks, kDefaultBlock, 0, stream>>>(w, ctx.frame.atoms.charge,
                                                    s.solution);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void QEq::on_retrieve(const BuildContext&) {
    const auto& s = *state_;
    Control result{};
    if (s.w.n) {
        ATV_CUDA_CHECK(
            cudaMemcpy(&result, s.w.c, sizeof(result), cudaMemcpyDeviceToHost));
        if (result.failed) {
            // The driver can retry after restoring the last good input.
            ATV_CUDA_CHECK(cudaMemset(s.w.c, 0, sizeof(Control)));
            if (result.failed == 2)
                throw std::runtime_error("QEq: iteration limit exceeded");
            throw std::runtime_error("QEq: invalid input, nonpositive "
                                     "curvature or failed residual check");
        }
    }
    energy_ = result.energy;
    charges_.resize(s.w.n);
    if (s.w.n)
        ATV_CUDA_CHECK(cudaMemcpy(charges_.data(), s.solution,
                                  s.w.n * sizeof(double),
                                  cudaMemcpyDeviceToHost));
}

double QEq::net_charge() const {
    return std::accumulate(charges_.begin(), charges_.end(), 0.);
}
void QEq::destroy(const DestroyContext& ctx) {
    ctx.runtime.md.dynamic_charges = false;
    state_->release();
}
} // namespace ATV::cuda::md
