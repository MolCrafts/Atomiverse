/// @file cuda/semiempirical/gfn1.cu
/// @brief Isolated thermal SCC with device-resident acceptance and mixing.
#include "../../cpu/semiempirical/gfn1_basis.h"
#include "../../cpu/semiempirical/gfn1_mixing.h"
#include "../../cpu/semiempirical/gfn1_single_point.h"
#include "../../cpu/semiempirical/gfn1_symmetry.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/semiempirical/internal/ipea_basis.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/evaluate/single_point.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_filling.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_residual.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_scc.cuh"
#include "atomiverse/cuda/semiempirical/ipea.cuh"
#include "atomiverse/cuda/units/electronic_frame.cuh"
#include "atomiverse/electronic/internal/gfn1_fermi.h"
#include <algorithm>
#include <cub/device/device_scan.cuh>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace ATV::cuda::semiempirical {
namespace {
using namespace ATV::cpu::semiempirical::basis_data;
namespace basis = ATV::cpu::semiempirical::internal::basis;
using G = internal::Gfn1Geometry;
using Vec = G::Vector;
using cpu::semiempirical::internal::gfn1_max_history;

// Only the four immutable element rows are expanded on the host.
struct Element {
    G::Atom atom;
    G::Shell shell[3];
    double neutral[3], cubic, scale[3][9][3];
    int references;
    double radius, r2r4, cn[7], c6[9][49];
};
struct Weights {
    double w[7], dw[7], dedcn;
    Vec gradient;
};
struct State {
    cpu::semiempirical::internal::Gfn1Symmetry symmetry;
    unsigned rejected;
    int error, iterations, count, first;
    bool more;
    ConvergenceMetrics metrics;
    Verdict vote;
    double entropy, trace, internal, energy, previous_energy, nuclear;
    double gram[gfn1_max_history][gfn1_max_history], coef[gfn1_max_history + 1];
};
struct System {
    int atoms, n, depth, shells;
    State* state;
    const Element* table;
    int *z, *offset, *ao_shell, *size;
    G g;
    G::Atom* atom;
    G::Shell* shell;
    double *scale, *neutral, *cubic, *q, *out, *v, *charges, *occ, *eps;
    double *history, *diff;
    Vec *xyz, *grad;
    const driver::internal::InputGeometry::Position* input = nullptr;
    double input_to_bohr = 0;
    Weights* weights;
};

__global__ void sizes(System s) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < s.atoms)
        s.size[i] =
            1 + s.table[s.z[i]].shell[1].size + s.table[s.z[i]].shell[2].size;
}
__global__ void metadata(System s, const int* start) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= s.shells)
        return;
    int a = s.g.ipea.atom(i), l = i - s.g.ipea.first(a);
    const auto& e = s.table[s.z[a]];
    auto sh = e.shell[l];
    sh.ao = start[a] + (l == 2 ? 4 : l);
    s.shell[i] = sh;
    s.offset[i] = sh.ao;
    s.neutral[i] = e.neutral[l];
    for (int j = 0; j < sh.size; ++j)
        s.ao_shell[sh.ao + j] = i;
    if (!l) {
        s.atom[a] = e.atom;
        s.cubic[a] = e.cubic;
    }
    if (!i)
        s.offset[s.shells] = s.n;
}
__global__ void scales(System s) {
    const int k = blockDim.x * blockIdx.x + threadIdx.x, m = s.shells;
    if (k < m * m) {
        int i = k / m, j = k % m;
        const auto map = s.g.ipea;
        int a = map.atom(i), b = map.atom(j);
        s.scale[k] =
            s.table[s.z[a]].scale[i - map.first(a)][s.z[b]][j - map.first(b)];
    }
}
// Residual of the accepted generalized eigenproblem in AO order.
__global__ void orbital_residual(System s, double* hc, const double* sc) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < s.n * s.n)
        hc[i] -= sc[i] * s.eps[i / s.n];
}

// First-order occupied-to-virtual rotation. Equal occupations have no
// projector response. Leave unresolved degeneracies in the solver basis.
__global__ void projector_rotation(System s, double* rotation) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= s.n * s.n)
        return;
    int i = k % s.n, j = k / s.n;
    double gap = s.eps[j] - s.eps[i];
    rotation[k] =
        s.occ[j] > s.occ[i] && fabs(gap) > 0x1p-26 ? rotation[k] / gap : 0.;
}

__global__ void coordinates(System s, Frame f) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= s.atoms)
        return;
    const auto& a = f.atoms;
    Vec r;
    if (s.input) {
        for (int k = 0; k < 3; ++k)
            r.x[k] = s.input[i].x[k] * s.input_to_bohr;
    } else
        r = Vec{{load_position(a.x, a.x_corr, i) * units::kAngstromInBohr,
                 load_position(a.y, a.y_corr, i) * units::kAngstromInBohr,
                 load_position(a.z, a.z_corr, i) * units::kAngstromInBohr}};
    if (s.z[i] != a.atomic_number[i] || !isfinite(r.x[0]) || !isfinite(r.x[1])
        || !isfinite(r.x[2]))
        atomicCAS(&s.state->error, 0, -1);
    s.xyz[i] = r;
}

__device__ double separation(System s, int i, int j, Vec& d) {
    double r2 = 0;
    for (int k = 0; k < 3; ++k) {
        d.x[k] = s.xyz[i].x[k] - s.xyz[j].x[k];
        r2 += d.x[k] * d.x[k];
    }
    return r2;
}
__device__ double count(double r2, double rc) {
    return 1. / (1. + exp(-16. * (rc / sqrt(r2) - 1.)));
}
// Molecular BJ uses a different CN cutoff from the electronic Hamiltonian.
__global__ void reference_weights(System s) {
    int i = blockIdx.x;
    const auto& e = s.table[s.z[i]];
    double cn = 0;
    for (int j = threadIdx.x; j < s.atoms; j += blockDim.x) {
        if (j == i)
            continue;
        Vec d;
        double r2 = separation(s, i, j, d);
        if (r2 < 1e-12)
            atomicCAS(&s.state->error, 0, -1);
        if (r2 <= (s.g.ipea.count ? 625 : 1600))
            cn += count(r2, e.radius + s.table[s.z[j]].radius);
    }
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Sum::TempStorage tmp;
    cn = Sum(tmp).Sum(cn);
    if (threadIdx.x)
        return;
    auto& w = s.weights[i];
    double minimum = HUGE_VAL, norm = 0, mean = 0;
    for (int a = 0; a < e.references; ++a) {
        double dc = e.cn[a] - cn;
        minimum = fmin(minimum, dc * dc);
    }
    for (int a = 0; a < e.references; ++a) {
        double dc = e.cn[a] - cn;
        w.w[a] = exp(-4 * (dc * dc - minimum));
        norm += w.w[a];
    }
    for (int a = 0; a < e.references; ++a) {
        w.w[a] /= norm;
        mean += w.w[a] * 8 * (e.cn[a] - cn);
    }
    for (int a = 0; a < e.references; ++a)
        w.dw[a] = w.w[a] * (8 * (e.cn[a] - cn) - mean);
}
template <bool Chain>
__global__ void dispersion(System s) {
    int i = blockIdx.x;
    const auto& e = s.table[s.z[i]];
    auto& w = s.weights[i];
    using Part = ::cuda::std::array<double, 5>;
    Part term{};
    for (int j = threadIdx.x; j < s.atoms; j += blockDim.x) {
        if (i == j)
            continue;
        Vec d;
        double r2 = separation(s, i, j, d);
        const auto& b = s.table[s.z[j]];
        double slope;
        if constexpr (Chain) {
            if (r2 > (s.g.ipea.count ? 625 : 1600))
                continue;
            double rc = e.radius + b.radius, c = count(r2, rc);
            slope = -(w.dedcn + s.weights[j].dedcn) * c * (1 - c) * 16 * rc
                    / (r2 * sqrt(r2));
        } else {
            if (r2 > (s.g.ipea.count ? 2500. : 94.2 * 94.2))
                continue;
            double c6 = 0, dc = 0;
            for (int a = 0; a < e.references; ++a)
                for (int t = 0; t < b.references; ++t) {
                    double ref = e.c6[s.z[j]][7 * a + t] * s.weights[j].w[t];
                    c6 += w.w[a] * ref;
                    dc += w.dw[a] * ref;
                }
            double rr = 3 * e.r2r4 * b.r2r4,
                   r0 = (s.g.ipea.count ? kIpeaD3a1 : kGfn1D3a1) * sqrt(rr)
                        + (s.g.ipea.count ? kIpeaD3a2 : kGfn1D3a2);
            double u = r0 * r0, u6 = u * u * u, r4 = r2 * r2;
            double t6 = 1 / (r4 * r2 + u6), t8 = 1 / (r4 * r4 + u6 * u);
            double energy =
                (s.g.ipea.count ? kIpeaD3s6 : kGfn1D3s6) * t6
                + (s.g.ipea.count ? kIpeaD3s8 : kGfn1D3s8) * rr * t8;
            slope =
                c6
                * (6 * (s.g.ipea.count ? kIpeaD3s6 : kGfn1D3s6) * r4 * t6 * t6
                   + 8 * (s.g.ipea.count ? kIpeaD3s8 : kGfn1D3s8) * rr * r4 * r2
                         * t8 * t8);
            if (s.g.ipea.count && r2 > 49.95 * 49.95) {
                const double r = sqrt(r2), x = (50. - r) / .05;
                const double weight = x * x * x * (10 + x * (-15 + 6 * x));
                slope =
                    weight * slope
                    + c6 * energy * 30 * x * x * (1 - x) * (1 - x) / (.05 * r);
                energy *= weight;
            }
            term[3] -= 0.5 * c6 * energy;
            term[4] -= dc * energy;
        }
        for (int k = 0; k < 3; ++k)
            term[k] += slope * d.x[k];
    }
    using Sum = cub::BlockReduce<Part, kDefaultBlock>;
    __shared__ Sum::TempStorage tmp;
    auto total = Sum(tmp).Reduce(term, SumComponents<double, 5>{});
    if (threadIdx.x)
        return;
    if constexpr (Chain) {
        for (int k = 0; k < 3; ++k)
            s.grad[i].x[k] += w.gradient.x[k] + total[k];
    } else {
        w.dedcn = total[4];
        for (int k = 0; k < 3; ++k)
            w.gradient.x[k] = total[k];
        atomicAdd(&s.state->nuclear, total[3] + s.g.repulsion[i]);
    }
}
__global__ void inverse_root(System s, const double* u, double* scaled) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n * s.n)
        return;
    double x = s.eps[i / s.n];
    if (!(x > 0) || !isfinite(x))
        atomicCAS(&s.state->error, 0, -2);
    scaled[i] = x > 0 ? u[i] / sqrt(x) : 0;
}
// Accumulate the new Gram row while the shell residual is in registers.
// Each block contributes one partial per live history entry.
constexpr int shell_threads = 64;
__global__ void residual(System s, double beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, m = s.shells;
    auto& st = *s.state;
    const int depth = s.depth;
    const int row = st.iterations % depth;
    using Products = ::cuda::std::array<double, gfn1_max_history>;
    Products products{};
    if (i < m) {
        double d = s.out[i] - s.q[i];
        if (!isfinite(d))
            atomicCAS(&st.error, 0, -3);
        else
            atomic_max_nonneg(&st.metrics.residual, fabs(d));
        atomicAdd(&st.trace, s.out[i] + s.neutral[i]);
        // Only GFN1 has two shells per atom. IPEA mixes the raw residual,
        // including the third shell on C, N and O.
        if (!s.g.ipea.count) {
            const int partner = i ^ 1;
            const double other = s.out[partner] - s.q[partner];
            d += (1 - beta) * (d - 0.5 * (d + other));
        }
        int slot = row * m + i;
        s.diff[slot] = d;
        s.history[slot] = s.q[i] + beta * d;
        for (int j = 0; j < depth && j <= st.iterations; ++j)
            products[j] = d * s.diff[j * m + i];
    }
    using Sum = cub::BlockReduce<Products, shell_threads>;
    __shared__ Sum::TempStorage tmp;
    const auto dots =
        Sum(tmp).Reduce(products, SumComponents<double, gfn1_max_history>{});
    if (!threadIdx.x)
        for (int j = 0; j < depth && j <= st.iterations; ++j)
            atomicAdd(&st.gram[row][j], dots[j]);
}
// Bounded bordered system. Match ChargeMixer's pivot floor and
// discard only the oldest residual on a rank-deficient history.
__device__ bool coefficients(State& st, int depth) {
    int m = st.count;
    double a[gfn1_max_history + 1][gfn1_max_history + 2] = {}, scale = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            a[i][j] = st.gram[(st.first + i) % depth][(st.first + j) % depth];
            scale = fmax(scale, fabs(a[i][j]));
        }
        a[m][i] = a[i][m] = -1;
    }
    // Normalize only the local Gram copy. The ring stores raw dot products.
    if (!(scale > 0) || !isfinite(scale))
        return false;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            a[i][j] /= scale;
    a[m][m + 1] = -1;
    for (int c = 0; c <= m; ++c) {
        int p = c;
        for (int r = c + 1; r <= m; ++r)
            if (fabs(a[r][c]) > fabs(a[p][c]))
                p = r;
        if (fabs(a[p][c]) < 1e-14)
            return false;
        for (int j = c; j <= m + 1; ++j) {
            double tmp = a[p][j];
            a[p][j] = a[c][j];
            a[c][j] = tmp;
        }
        for (int r = c + 1; r <= m; ++r) {
            double f = a[r][c] / a[c][c];
            for (int j = c + 1; j <= m + 1; ++j)
                a[r][j] -= f * a[c][j];
        }
    }
    for (int i = m; i >= 0; --i) {
        double x = a[i][m + 1];
        for (int j = i + 1; j <= m; ++j)
            x -= a[i][j] * st.coef[j];
        st.coef[i] = x / a[i][i];
        if (!isfinite(st.coef[i]))
            return false;
    }
    return true;
}
} // namespace
namespace internal {
__global__ void vote_residual(ResidualThreshold threshold,
                              const ConvergenceMetrics* metrics,
                              const int* active, Verdict* vote) {
    if (!active || *active)
        *vote = threshold(*metrics);
}

Verdict SccResidual::verdict(const LoopState& state) {
    const auto vote = threshold_(state.metrics);
    if (vote == Verdict::Stop)
        throw std::runtime_error("SCC: invalid or unpublished charge residual");
    return vote;
}

Criterion::DevicePolicy SccResidual::device_policy() const {
    return [threshold = threshold_](const ConvergenceMetrics* metrics, BigInt,
                                    const int* active, Verdict* vote,
                                    void* stream) {
        vote_residual<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
            threshold, metrics, active, vote);
    };
}
} // namespace internal
namespace {
__global__ void publish_energy_change(State* state) {
    auto& st = *state;
    if (!isfinite(st.energy))
        atomicCAS(&st.error, 0, -3);
    // No energy difference exists until the second SCC iteration.
    st.metrics.energy_change =
        st.iterations
            ? fabs(st.energy - st.previous_energy) * units::kHartreeInEv
            : std::numeric_limits<double>::infinity();
    st.previous_energy = st.energy;
}

__global__ void finish_iteration(State* state, int budget, bool required,
                                 cudaGraphConditionalHandle again) {
    auto& st = *state;
    ++st.iterations;
    if (!isfinite(st.entropy))
        atomicCAS(&st.error, 0, -3);
    st.more = internal::SccResidual::finish(st.vote, required, st.iterations,
                                            budget, st.error);
    cudaGraphSetConditional(again, st.more);
}
__global__ void prepare_mix(State* state, int depth) {
    auto& st = *state;
    if (!st.more)
        return;
    const int row = (st.iterations - 1) % depth;
    for (int j = 0; j < depth; ++j)
        st.gram[j][row] = st.gram[row][j];
    if (st.count == depth)
        st.first = (st.first + 1) % depth;
    else
        ++st.count;
    while (st.count > 1 && !coefficients(st, depth)) {
        --st.count;
        st.first = (st.first + 1) % depth;
    }
    if (st.count == 1)
        st.coef[0] = 1;
    // The next row is overwritten only after the current solve has used it.
    for (double& dot : st.gram[st.iterations % depth])
        dot = 0;
    st.metrics.residual = st.trace = 0;
}
__global__ void mix(System s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, m = s.shells;
    const auto& st = *s.state;
    if (i >= m || !st.more)
        return;
    double q = 0;
    for (int j = 0; j < st.count; ++j)
        q += st.coef[j] * s.history[((st.first + j) % s.depth) * m + i];
    s.q[i] = q;
}
__global__ void site_symmetries(System s) {
    const int i = blockIdx.x;
    using Bounds = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Bounds::TempStorage tmp;
    __shared__ cpu::semiempirical::internal::Gfn1Symmetry symmetry;
    for (int k = 0; k < 3; ++k) {
        double lo = HUGE_VAL, hi = -HUGE_VAL;
        for (int j = threadIdx.x; j < s.atoms; j += blockDim.x) {
            lo = fmin(lo, s.xyz[j].x[k]);
            hi = fmax(hi, s.xyz[j].x[k]);
        }
        lo = Bounds(tmp).Reduce(lo, ::cuda::minimum<>{});
        __syncthreads();
        hi = Bounds(tmp).Reduce(hi, ::cuda::maximum<>{});
        if (!threadIdx.x)
            symmetry.center[k] = 0.5 * (lo + hi);
        __syncthreads();
    }
    unsigned row = 0;
    for (int j = threadIdx.x; j < s.atoms; j += blockDim.x)
        if (s.z[i] == s.z[j])
            row |= symmetry.matches(s.xyz[i].x, s.xyz[j].x);
    using Masks = cub::BlockReduce<unsigned, kDefaultBlock>;
    __shared__ Masks::TempStorage masks;
    row =
        Masks(masks).Reduce(row, [](unsigned a, unsigned b) { return a | b; });
    if (!threadIdx.x) {
        if (!i)
            s.state->symmetry = symmetry;
        atomicOr(&s.state->rejected, ~row);
    }
}
__global__ void validate(System s, bool forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n)
        return;
    if (!isfinite(s.occ[i]) || !isfinite(s.state->energy + s.state->nuclear)
        || (i < s.atoms
            && (!isfinite(s.charges[i])
                || (forces
                    && (!isfinite(s.grad[i].x[0]) || !isfinite(s.grad[i].x[1])
                        || !isfinite(s.grad[i].x[2]))))))
        atomicCAS(&s.state->error, 0, -3);
}
__global__ void publish(System s, Frame f, bool forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The workspace resets on every launch. The parent fault survives
    // later evaluations and prevents integration and host publication.
    if (s.state->error) {
        if (!i) {
            atomicCAS(&f.force_fault->scc_status, 0, s.state->error);
            raise_force_fault(f.force_fault, ForceFault::kScc, -1);
        }
        return;
    }
    if (i >= s.atoms)
        return;
    if (!i)
        f.scalars->energy +=
            (s.state->energy + s.state->nuclear) * units::kHartreeInEv;
    if (s.g.ipea.count)
        f.atoms.charge[i] = s.charges[i];
    if (forces) {
        constexpr double scale = -units::kHartreePerBohrInEvPerAngstrom;
        s.state->symmetry.project(~s.state->rejected, s.xyz[i].x, s.grad[i].x);
        add_force_owned(f.atoms.fx, i, scale * s.grad[i].x[0], f.force_fault);
        add_force_owned(f.atoms.fy, i, scale * s.grad[i].x[1], f.force_fault);
        add_force_owned(f.atoms.fz, i, scale * s.grad[i].x[2], f.force_fault);
    }
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("SCC: cuBLAS failure "
                                 + std::to_string(status));
}
class SccStage final : public cuda::Component {
    const char* name_;
    std::function<void()> submit_;

  public:
    SccStage(const char* name, std::function<void()> submit)
        : name_(name), submit_(std::move(submit)) {}
    std::string name() const override { return name_; }
    void launch(const LaunchContext&) override { submit_(); }
};

// Capture one traversal of the borrowed SCC plan. The stream replays only
// complete iterations, and never queues another one after a terminal vote.
class SccDriver final : public cuda::Driver<ATV::scc::Phase> {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaGraphConditionalHandle again{};
    int budget = 0;
    void validate_components() const override {
        if (criteria_.size() != 1 || !has_convergence_criterion())
            throw std::logic_error("SCC requires one residual criterion");
    }

  public:
    ~SccDriver() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
    }
    void check(State* state, cudaStream_t stream) {
        auto* criterion = criteria_.front();
        criterion->device_policy()(&state->metrics, 0, nullptr, &state->vote,
                                   stream);
        finish_iteration<<<1, 1, 0, stream>>>(
            state, budget, criterion->contributes_to_convergence(), again);
    }
    void capture(const BuildContext& ctx, int max_scc) {
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        budget = max_scc;
        build_borrowed_(ctx.runtime, ctx.frame);
        try {
            // WHILE dispatches exactly one more step per positive device verdict.
            ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));

            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                &again, graph, 1, cudaGraphCondAssignDefault));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            params.conditional.handle = again;
            cudaGraphNode_t node;
            ATV_CUDA_CHECK(
                cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params));
            auto body = params.conditional.phGraph_out[0];
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                stream, body, nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal));
            cudaGraph_t result{};
            try {
                step_borrowed_(ctx.runtime, ctx.frame, 0);
                ATV_CUDA_CHECK(cudaGetLastError());
            } catch (...) {
                cudaStreamEndCapture(stream, &result);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &result));
            ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        } catch (...) {
            destroy_borrowed_(ctx.runtime, ctx.frame);
            throw;
        }
    }
    void solve(cudaStream_t stream) {
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    void release(const DestroyContext& ctx) {
        destroy_borrowed_(ctx.runtime, ctx.frame);
    }
};

} // namespace

struct internal::Gfn1Workspace {
    System s{};
    unit_boundary::ElectronicFrame native;
    std::vector<void*> allocations;
    linalg::EigenSolver eigen;
    std::optional<internal::Gfn1Filling> filling;
    std::optional<internal::Gfn1Scc> scc;
    cublasHandle_t blas{};
    SccDriver loop;
    int* info;
    double *u, *x, *h, *tmp, *p, *w, *c, *orth, *scratch;
    ~Gfn1Workspace() {
        if (blas)
            cublasDestroy(blas);
        for (auto ptr : allocations)
            cudaFree(ptr);
    }
    template <class T>
    T* allocate(size_t n, const T* initial = nullptr) {
        T* ptr = nullptr;
        ATV_CUDA_CHECK(device_malloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
        if (initial)
            ATV_CUDA_CHECK(cudaMemcpy(ptr, initial, n * sizeof(T),
                                      cudaMemcpyHostToDevice));
        return ptr;
    }
    void product(const double* a, const double* b, double* result,
                 cublasOperation_t left = CUBLAS_OP_N,
                 cublasOperation_t right = CUBLAS_OP_N, double alpha = 1,
                 double beta = 0) {
        const int n = s.n;
        check(cublasDgemm(blas, left, right, n, n, n, &alpha, a, n, b, n, &beta,
                          result, n));
    }
    template <class Method>
    void prepare(const BuildContext& ctx, const Method& method) {
        constexpr bool ipea = std::is_same_v<Method, IPEA>;
        const std::string label = ipea ? "IPEA" : "GFN1";
        using Basis = cpu::semiempirical::internal::IpeaBasis;
        double kelvin = 0;
        if constexpr (!ipea)
            kelvin = method.electronic_temperature;
        if (ipea && !ctx.frame.atoms.charge)
            throw std::invalid_argument("IPEA requires Frame charges");
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        const int a = s.atoms = ctx.frame.n_atoms();
        if (a <= 0 || !ctx.frame.atoms.atomic_number)
            throw std::invalid_argument(
                label
                + " needs a nonempty Frame with atomic_number for H/C/N/O");
        if (method.multiplicity != 1 || method.max_scc <= 0
            || !(method.scc_tol > 0) || !std::isfinite(method.scc_tol)
            || !(method.mix_beta > 0 && method.mix_beta <= 1))
            throw std::invalid_argument(
                label
                + " needs multiplicity 1, positive SCC budget and tolerance, "
                  "and mix_beta in (0,1]");
        std::vector<int> z(a);
        ATV_CUDA_CHECK(cudaMemcpyAsync(z.data(), ctx.frame.atoms.atomic_number,
                                       a * sizeof(int), cudaMemcpyDeviceToHost,
                                       stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        long long electrons = -static_cast<long long>(method.charge);
        std::vector<int> offsets, centers;
        if constexpr (ipea)
            offsets.push_back(0);
        for (int number : z) {
            const auto& row = [](int z) -> const auto& {
                if constexpr (ipea)
                    return Basis::element_row(z);
                else
                    return basis::element_row(z);
            }(number);
            electrons += row.n_val;
            s.n += row.n_ao;
            if constexpr (ipea) {
                centers.insert(centers.end(), row.n_shell,
                               int(offsets.size() - 1));
                offsets.push_back(int(centers.size()));
            }
            if (s.n > std::numeric_limits<int>::max() / s.n)
                throw std::invalid_argument(
                    label + " orbital matrix exceeds the 32-bit index range");
        }
        const int n = s.n, m = s.shells = ipea ? int(centers.size()) : 2 * a;
        if (electrons < 0 || electrons > 2 * n || electrons % 2)
            throw std::invalid_argument(
                label
                + " needs an even electron count within orbital capacity");
        native.configure(ctx.runtime, ctx.frame, true);
        allocations.reserve(48);
        s.state = allocate<State>(1);
        s.z = allocate(a, z.data());
        Element table[9]{};
        std::vector<G::Primitive> primitives;
        const auto& ref = cpu::gpw::d3_molecular_reference();
        auto initialize = [&](const auto& row,
                              const auto& elements) -> Element& {
            int number = row.z;
            auto& e = table[number];
            e.atom = {row.rad * units::kAngstromInBohr,
                      basis::d3_rcov_bohr(number), row.alpha, row.zeff};
            e.cubic = -row.gam3;
            e.references = ref.reference_count[number];
            e.radius = ref.rcov[number];
            e.r2r4 = ref.r2r4[number];
            std::copy_n(ref.reference_cn[number].data(), 7, e.cn);
            for (const auto& other : elements)
                std::copy_n(ref.c6[number][other.z].data(), 49, e.c6[other.z]);
            return e;
        };
        if constexpr (ipea) {
            static const Basis basis_data;
            for (const auto& row : kIpeaElements) {
                auto& e = initialize(row, kIpeaElements);
                for (int j = 0; j < row.n_shell; ++j) {
                    int slot = (&row - kIpeaElements) * Basis::stride + j;
                    const auto& contracted = basis_data.primitives[slot];
                    e.shell[j] = {0,
                                  2 * row.ang[j] + 1,
                                  int(primitives.size()),
                                  int(contracted.size()),
                                  row.level[j],
                                  row.kcn[j],
                                  row.shpoly[j],
                                  row.gam * row.lgam[j]};
                    for (auto prim : contracted)
                        primitives.push_back({prim.a, prim.c});
                    e.neutral[j] = row.refocc[j];
                    for (const auto& other : kIpeaElements)
                        for (int k = 0; k < other.n_shell; ++k)
                            e.scale[j][other.z][k] =
                                basis_data.scale[slot][(&other - kIpeaElements)
                                                           * Basis::stride
                                                       + k];
                }
            }
        } else
            for (const auto& row : kGfn1Elements) {
                auto& e = initialize(row, kGfn1Elements);
                basis::Shell shell[2];
                for (int j = 0; j < 2; ++j) {
                    shell[j].l = row.ang[j];
                    basis::fill_shell_prims(
                        shell[j], row, j, row.valence[j] ? nullptr : &shell[0]);
                    e.shell[j] = {0,
                                  2 * row.ang[j] + 1,
                                  int(primitives.size()),
                                  int(shell[j].prim.size()),
                                  row.level[j],
                                  row.kcn[j],
                                  row.shpoly[j],
                                  row.gam * row.lgam[j]};
                    for (auto prim : shell[j].prim)
                        primitives.push_back({prim.a, prim.c});
                    e.neutral[j] = row.refocc[j];
                    for (const auto& other : kGfn1Elements)
                        for (int k = 0; k < 2; ++k)
                            e.scale[j][other.z][k] =
                                basis::hscale_pair(row, j, other, k);
                }
            }
        s.table = allocate(9, table);
        s.atom = allocate<G::Atom>(a);
        s.shell = allocate<G::Shell>(m);
        s.xyz = allocate<Vec>(a);
        s.grad = allocate<Vec>(a);
        s.weights = allocate<Weights>(a);
        s.scale = allocate<double>(m * m);
        s.g = {s.atom,
               s.shell,
               allocate(primitives.size(), primitives.data()),
               s.scale,
               s.xyz,
               allocate<double>(m),
               allocate<double>(m * m),
               allocate<double>(m * m),
               allocate<double>(n * n),
               allocate<double>(n * n),
               allocate<Vec>(n * n),
               allocate<double>(a)};
        if constexpr (ipea)
            s.g.ipea = {m, allocate(a + 1, offsets.data()),
                        allocate(m, centers.data())};
        s.offset = allocate<int>(m + 1);
        s.ao_shell = allocate<int>(n);
        s.size = allocate<int>(a);
        auto* start = allocate<int>(a);
        s.cubic = allocate<double>(a);
        s.charges = allocate<double>(a);
        for (auto ptr : {&s.neutral, &s.q, &s.out, &s.v})
            *ptr = allocate<double>(m);
        s.depth =
            ipea ? 6 : cpu::semiempirical::internal::gfn1_history_depth(m);
        s.diff = allocate<double>(m * s.depth);
        s.history = allocate<double>(m * s.depth);
        s.occ = allocate<double>(n);
        s.eps = allocate<double>(n);
        scratch = allocate<double>(a);
        for (auto ptr : {&u, &x, &h, &tmp, &p, &w, &c, &orth})
            *ptr = allocate<double>(n * n);
        info = allocate<int>(2);
        size_t bytes = 0;
        ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, s.size,
                                                     start, a, stream));
        auto* scan = allocate<char>(bytes);
        sizes<<<grid_size(a), kDefaultBlock, 0, stream>>>(s);
        ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scan, bytes, s.size, start,
                                                     a, stream));
        metadata<<<grid_size(m), kDefaultBlock, 0, stream>>>(s, start);
        scales<<<grid_size(m * m), kDefaultBlock, 0, stream>>>(s);
        ATV_CUDA_CHECK(cudaGetLastError());
        filling.emplace(n, electrons / 2, kelvin);
        scc.emplace(a, n, s.g.ipea);
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, stream));
        // Conditional graph bodies cannot contain allocation nodes. Give
        // GEMM its scratch before capture, including for split-K reductions.
        constexpr size_t blas_bytes = 4 << 20;
        check(cublasSetWorkspace(blas, allocate<char>(blas_bytes), blas_bytes));
        eigen.build(n, u, s.eps, stream);
        using Phase = ATV::scc::Phase;
        loop.on(Phase::shift).add(SccStage{"scc_shift", [this, stream] {
                                               scc->hamiltonian(
                                                   s.q, s.g.gamma, s.cubic,
                                                   s.ao_shell, s.g.overlap,
                                                   s.g.h0, s.v, h, stream);
                                           }});
        loop.on(Phase::diagonalize)
            .add(SccStage{
                "scc_diagonalize", [this, stream] {
                    product(h, x, tmp);
                    product(x, tmp, orth, CUBLAS_OP_T);
                    eigen.launch(s.n, orth, u, s.eps, stream, info,
                                 &s.state->error);
                    product(x, u, c);
                    // The next Hamiltonian is nearly diagonal in this orbital
                    // basis. One Newton step on C^T S C keeps the accumulated
                    // basis S-orthonormal to roundoff across Jacobi solves.
                    product(s.g.overlap, c, tmp);
                    product(c, tmp, orth, CUBLAS_OP_T);
                    ATV_CUDA_CHECK(
                        cudaMemcpyAsync(x, c, sizeof(double) * s.n * s.n,
                                        cudaMemcpyDeviceToDevice, stream));
                    product(c, orth, x, CUBLAS_OP_N, CUBLAS_OP_N, -0.5, 1.5);
                    filling->fill(s.eps, s.occ, &s.state->entropy, stream);
                    filling->density(blas, c, s.occ, nullptr, tmp, p, stream);
                }});
        loop.on(Phase::charges)
            .add(
                SccStage{"scc_charges", [this, stream, beta = method.mix_beta] {
                             filling->excess(s.shells, s.offset, s.neutral, p,
                                             s.g.overlap, s.out, stream);
                             residual<<<grid_size(s.shells, shell_threads),
                                        shell_threads, 0, stream>>>(s, beta);
                         }});
        loop.on(Phase::mix)
            .add(SccStage{
                "scc_mix", [this, stream] {
                    if (s.g.ipea.count) {
                        scc->electronic_energy(s.out, s.g.gamma, s.cubic, p,
                                               s.g.h0, 0., &s.state->entropy,
                                               s.charges, &s.state->internal,
                                               &s.state->energy, stream);
                        publish_energy_change<<<1, 1, 0, stream>>>(s.state);
                    }
                    loop.check(s.state, stream);
                    prepare_mix<<<1, 1, 0, stream>>>(s.state, s.depth);
                    mix<<<grid_size(s.shells), kDefaultBlock, 0, stream>>>(s);
                }});
        loop.add_criterion(internal::SccResidual{
            method.scc_tol, ipea ? 1e-8 * units::kHartreeInEv : 0.});
        loop.capture(ctx, method.max_scc);
    }
    void evaluate(Frame frame, cudaStream_t stream, bool forces,
                  double kelvin) {
        ATV_CUDA_CHECK(cudaMemsetAsync(s.state, 0, sizeof(State), stream));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(s.q, 0, s.shells * sizeof(double), stream));
        coordinates<<<grid_size(s.atoms), kDefaultBlock, 0, stream>>>(s, frame);
        s.g.update(s.atoms, s.n, stream);
        reference_weights<<<s.atoms, kDefaultBlock, 0, stream>>>(s);
        dispersion<false><<<s.atoms, kDefaultBlock, 0, stream>>>(s);
        eigen.launch(s.n, s.g.overlap, u, s.eps, stream, info, &s.state->error);
        inverse_root<<<grid_size(s.n * s.n), kDefaultBlock, 0, stream>>>(s, u,
                                                                         tmp);
        product(tmp, u, x, CUBLAS_OP_N, CUBLAS_OP_T);
        loop.solve(stream);
        if (!s.g.ipea.count)
            scc->electronic_energy(
                s.out, s.g.gamma, s.cubic, p, s.g.h0,
                kelvin * units::kB_ev_per_k * units::kEvInHartree,
                &s.state->entropy, s.charges, &s.state->internal,
                &s.state->energy, stream);
        if (forces) {
            site_symmetries<<<s.atoms, kDefaultBlock, 0, stream>>>(s);
            if (s.g.ipea.count) {
                // Refine the final occupied subspace once. Small Pulay
                // components are sensitive to residual virtual admixtures.
                product(h, x, tmp);
                product(s.g.overlap, x, u);
                orbital_residual<<<grid_size(s.n * s.n), kDefaultBlock, 0,
                                   stream>>>(s, tmp, u);
                product(x, tmp, orth, CUBLAS_OP_T);
                projector_rotation<<<grid_size(s.n * s.n), kDefaultBlock, 0,
                                     stream>>>(s, orth);
                ATV_CUDA_CHECK(cudaGetLastError());
                product(x, orth, c);
                // Use the orthonormalized orbitals plus the correction.
                const double one = 1;
                check(cublasDaxpy(blas, s.n * s.n, &one, x, 1, c, 1));
                filling->density(blas, c, s.occ, nullptr, tmp, p, stream);
                // W = P H P / 2 for an integer closed shell.
                product(h, p, tmp);
                product(p, tmp, w, CUBLAS_OP_N, CUBLAS_OP_N, .5);
                // W uses the Hamiltonian that produced P. The explicit
                // overlap derivative uses the accepted output populations.
                scc->hamiltonian(s.out, s.g.gamma, s.cubic, s.ao_shell,
                                 s.g.overlap, s.g.h0, s.v, h, stream);
            } else
                filling->density(blas, c, s.occ, s.eps, tmp, w, stream);
            s.g.gradient(s.atoms, s.n, p, w, s.v, s.out, scratch, s.grad,
                         stream);
            dispersion<true><<<s.atoms, kDefaultBlock, 0, stream>>>(s);
        }
        validate<<<grid_size(s.n), kDefaultBlock, 0, stream>>>(s, forces);
        publish<<<grid_size(s.atoms), kDefaultBlock, 0, stream>>>(s, frame,
                                                                  forces);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

GFN1::GFN1(int charge, int multiplicity, double kelvin)
    : charge(charge), multiplicity(multiplicity),
      electronic_temperature(kelvin) {
    electronic::internal::Gfn1Fermi::width(kelvin);
}
GFN1::GFN1(GFN1&&) noexcept = default;
GFN1::~GFN1() = default;
void GFN1::run(cpu::Frame& frame) {
    cpu::semiempirical::internal::gfn1_single_point(frame, *this, false);
}

void GFN1::forces(cpu::Frame& frame) {
    cpu::semiempirical::internal::gfn1_single_point(frame, *this, true);
}

void GFN1::build(const BuildContext& ctx) {
    auto workspace = std::make_unique<internal::Gfn1Workspace>();
    workspace->prepare(ctx, *this);
    work_ = std::move(workspace);
}
void GFN1::upload_geometry(std::span<const Position> positions,
                           double angstrom_per_unit) {
    auto& s = work_->s;
    s.input = work_->allocate(positions.size(), positions.data());
    s.input_to_bohr = angstrom_per_unit * units::kAngstromInBohr;
}

void GFN1::launch(const LaunchContext& ctx) {
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime,
                                                ctx.frame);
    work_->evaluate(
        scope.frame(), static_cast<cudaStream_t>(ctx.runtime.stream),
        with_forces && ctx.forces_requested, electronic_temperature);
    scope.publish();
}
void GFN1::on_retrieve(const BuildContext&) {
    State st;
    const auto& s = work_->s;
    ATV_CUDA_CHECK(
        cudaMemcpy(&st, s.state, sizeof(st), cudaMemcpyDeviceToHost));
    std::vector<double> occupations(s.n), charges(s.atoms);
    ATV_CUDA_CHECK(cudaMemcpy(occupations.data(), s.occ, s.n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(charges.data(), s.charges,
                              s.atoms * sizeof(double),
                              cudaMemcpyDeviceToHost));
    occupations_ = std::move(occupations);
    charges_ = std::move(charges);
    energy_ = (st.energy + st.nuclear) * units::kHartreeInEv;
    internal_energy_ = (st.internal + st.nuclear) * units::kHartreeInEv;
    entropy_ = st.entropy;
    electron_count_ = st.trace;
    scc_iterations_ = st.iterations;
    scc_residual_ = st.metrics.residual;
}
void GFN1::destroy(const DestroyContext& ctx) {
    if (work_)
        work_->loop.release(ctx);
    work_.reset();
}
IPEA::IPEA(int charge, int multiplicity)
    : charge(charge), multiplicity(multiplicity) {}
IPEA::IPEA(IPEA&&) noexcept = default;
IPEA::~IPEA() = default;
void IPEA::build(const BuildContext& ctx) {
    auto workspace = std::make_unique<internal::Gfn1Workspace>();
    workspace->prepare(ctx, *this);
    work_ = std::move(workspace);
}
void IPEA::upload_geometry(std::span<const Position> positions,
                           double angstrom_per_unit) {
    auto& s = work_->s;
    s.input = work_->allocate(positions.size(), positions.data());
    s.input_to_bohr = angstrom_per_unit * units::kAngstromInBohr;
}

void IPEA::launch(const LaunchContext& ctx) {
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime,
                                                ctx.frame);
    work_->evaluate(scope.frame(),
                    static_cast<cudaStream_t>(ctx.runtime.stream),
                    with_forces && ctx.forces_requested, 0);
    scope.publish();
}
void IPEA::on_retrieve(const BuildContext&) {
    State st;
    const auto& s = work_->s;
    ATV_CUDA_CHECK(
        cudaMemcpy(&st, s.state, sizeof(st), cudaMemcpyDeviceToHost));
    energy_ = (st.energy + st.nuclear) * units::kHartreeInEv;
    scc_iterations_ = st.iterations;
    scc_residual_ = st.metrics.residual;
}
void IPEA::destroy(const DestroyContext& ctx) {
    if (work_)
        work_->loop.release(ctx);
    work_.reset();
}
} // namespace ATV::cuda::semiempirical
