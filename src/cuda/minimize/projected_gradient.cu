#include "atomiverse/cpu/minimize/internal/distance_components.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/projected_gradient.cuh"
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <limits>
#include <numeric>
#include <set>

namespace ATV::cuda::minimizer {
namespace {
using ATV::minimizer::Phase;
using cpu::minimizer::internal::dense_limit;
using Vector = ::cuda::std::array<double, 3>;
constexpr int block = 128;
using Reduce = cub::BlockReduce<double, block>;

struct Edge {
    int i, j;
    double target;
    Vector r;
    double diag, lambda, residual, direction, product;
};
struct ComponentRange {
    int start, count, first, atoms;
    bool hubs;
};
struct Row {
    Vector origin, trial, force, step, reaction, work;
    ImageInt image[3];
    fixed_t physical[3];
};
struct Search {
    SystemScalars saved;
    double reduction;
    double slope, maximum, residual, alpha;
    int invalid;
    bool accepted, done, failed, error;
};
struct Workspace {
    Row* rows;
    Edge* edges;
    ComponentRange* groups;
    int *vertices, *offsets, *incidence;
    const int* fixed;
    Search* search;
    int n, m;
    double tolerance, fixed_residual;
    int projections;
    __device__ int mobile(int i) const { return !fixed || !fixed[i]; }
    __device__ bool hub(int i) const {
        return offsets[i + 1] - offsets[i] > dense_limit;
    }
    // Signed, one-based CSR entries apply J^T without atomics.
    __device__ Vector gather(int i, bool direction) const {
        Vector sum{};
        for (int k = offsets[i]; k < offsets[i + 1]; ++k) {
            const int id = incidence[k];
            const auto& e = edges[abs(id) - 1];
            double v = (id > 0 ? 1 : -1) * (direction ? e.direction : e.lambda);
            for (int a = 0; a < 3; ++a)
                sum[a] = fma(v, e.r[a], sum[a]);
        }
        return sum;
    }
};

__device__ double dot(Vector a, Vector b) {
    return fma(a[2], b[2], fma(a[1], b[1], a[0] * b[0]));
}
__device__ bool linearize(Workspace w, Edge& e, Box box, bool tangent) {
    auto& i = w.rows[e.i];
    auto& j = w.rows[e.j];
    Vector f{};
    for (int a = 0; a < 3; ++a) {
        e.r[a] = i.trial[a] - j.trial[a];
        if (tangent)
            f[a] = i.force[a] * w.mobile(e.i) - j.force[a] * w.mobile(e.j);
    }
    box.min_image(e.r[0], e.r[1], e.r[2]);
    const double q = dot(e.r, e.r), d2 = e.target * e.target;
    e.diag = q * (w.mobile(e.i) + w.mobile(e.j));
    e.residual = tangent ? dot(e.r, f) : 0.5 * (q - d2);
    const double lo = 1 - w.tolerance, hi = 1 + w.tolerance;
    return q >= d2 * lo * lo && q <= d2 * hi * hi;
}
__device__ void correct(Workspace w, int i, Vector delta) {
    if (w.mobile(i))
        for (int a = 0; a < 3; ++a) {
            auto& x = w.rows[i].trial[a];
            x = mixed_t(x - delta[a]);
        }
}
__global__ void dimers(Workspace w, int count, Box box, bool tangent) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count || w.search->done || (!tangent && w.search->accepted))
        return;
    Edge& e = w.edges[w.groups[k].start];
    for (int it = 0;; ++it) {
        bool feasible = linearize(w, e, box, tangent);
        if (!(e.diag > 0) || !isfinite(e.diag))
            break;
        if (feasible) {
            if (tangent)
                e.lambda = e.residual / e.diag;
            return;
        }
        if (tangent || it == w.projections)
            break;
        double factor = (1 - e.target / sqrt(dot(e.r, e.r)))
                        / (w.mobile(e.i) + w.mobile(e.j));
        Vector v{};
        for (int a = 0; a < 3; ++a)
            v[a] = fma(factor, e.r[a], 0.0);
        correct(w, e.i, v);
        for (int a = 0; a < 3; ++a)
            v[a] = -v[a];
        correct(w, e.j, v);
    }
    atomicExch(&w.search->invalid, 1);
}

// One block owns a component throughout Newton. Each lane factors one
// row, then updates its right hand side as each pivot becomes available.
__device__ bool factor(Workspace w, Edge* edges, int n) {
    __shared__ double L[dense_limit][dense_limit];
    int i = threadIdx.x;
    if (i < n)
        edges[i].lambda = edges[i].residual;
    for (int j = 0; j < n; ++j) {
        double v = 0;
        if (i >= j && i < n) {
            auto& a = edges[i];
            auto& b = edges[j];
            int sign = w.mobile(a.i) * ((a.i == b.i) - (a.i == b.j))
                       + w.mobile(a.j) * ((a.j == b.j) - (a.j == b.i));
            v = sign * dot(a.r, b.r);
            for (int k = 0; k < j; ++k)
                v = fma(-L[i][k], L[j][k], v);
            if (i == j) {
                L[j][j] = v > 1e-14 * a.diag ? sqrt(v) : 0;
                if (L[j][j] > 0)
                    a.lambda /= L[j][j];
            }
        }
        __syncthreads();
        if (!(L[j][j] > 0))
            return false;
        if (i > j && i < n) {
            L[i][j] = v / L[j][j];
            edges[i].lambda = fma(-L[i][j], edges[j].lambda, edges[i].lambda);
        }
        __syncthreads();
    }
    for (int j = n - 1; j >= 0; --j) {
        if (i == j)
            edges[j].lambda /= L[j][j];
        __syncthreads();
        if (i < j)
            edges[i].lambda = fma(-L[j][i], edges[j].lambda, edges[i].lambda);
        __syncthreads();
    }
    return true;
}
// The same sparse solver runs on a block for short independent trees and
// a resident cooperative grid when the rows span multiple blocks.
template <class Group>
__device__ double total(Group team, Search* search, double local) {
    __shared__ Reduce::TempStorage temp;
    __shared__ double result;
    double sum = Reduce(temp).Sum(local);
    if constexpr (std::is_same_v<Group, cooperative_groups::grid_group>) {
        if (!team.thread_rank())
            search->reduction = 0;
        team.sync();
        if (!threadIdx.x)
            atomicAdd(&search->reduction, sum);
        team.sync();
        double value = search->reduction;
        team.sync();
        return value;
    }
    if (!threadIdx.x)
        result = sum;
    __syncthreads();
    double value = result;
    __syncthreads();
    return value;
}
// A hub can have as many incident edges as the entire tree. Split its
// transpose product across the edge pass. Short rows retain the CSR gather.
template <class Group>
__device__ void transpose_product(Group team, Workspace w, ComponentRange g,
                                  bool direction) {
    for (int k = team.thread_rank(); k < g.atoms; k += team.size()) {
        int i = w.vertices[g.first + k];
        w.rows[i].work = (!direction || w.mobile(i)) && !w.hub(i)
                             ? w.gather(i, direction)
                             : Vector{};
    }
    team.sync();
    if (!g.hubs)
        return;
    for (int k = team.thread_rank(); k < g.count; k += team.size()) {
        const auto& e = w.edges[g.start + k];
        double v = direction ? e.direction : e.lambda;
        for (int side = 0; side < 2; ++side) {
            int i = side ? e.j : e.i;
            if (w.hub(i) && (!direction || w.mobile(i)))
                for (int a = 0; a < 3; ++a)
                    atomicAdd(&w.rows[i].work[a], (side ? -v : v) * e.r[a]);
        }
    }
    team.sync();
}
template <class Group>
__device__ bool conjugate_gradient(Group team, Workspace w, ComponentRange g) {
    auto* edges = w.edges + g.start;
    double sum = 0;
    for (int k = team.thread_rank(); k < g.count; k += team.size()) {
        auto& e = edges[k];
        e.lambda = 0;
        e.direction = e.residual / e.diag;
        sum += e.residual * e.direction;
    }
    double rr = total(team, w.search, sum), threshold = rr * 1e-28;
    for (BigInt iter = 0; iter < 4LL * g.count && rr > threshold; ++iter) {
        transpose_product(team, w, g, true);
        sum = 0;
        for (int k = team.thread_rank(); k < g.count; k += team.size()) {
            auto& e = edges[k];
            Vector delta{};
            for (int a = 0; a < 3; ++a)
                delta[a] = w.rows[e.i].work[a] - w.rows[e.j].work[a];
            e.product = dot(e.r, delta);
            sum += e.direction * e.product;
        }
        double curvature = total(team, w.search, sum);
        if (!(curvature > 0) || !isfinite(curvature))
            return false;
        sum = 0;
        for (int k = team.thread_rank(); k < g.count; k += team.size()) {
            auto& e = edges[k];
            e.lambda += rr / curvature * e.direction;
            e.residual -= rr / curvature * e.product;
            sum += e.residual * e.residual / e.diag;
        }
        double next = total(team, w.search, sum);
        for (int k = team.thread_rank(); k < g.count; k += team.size()) {
            auto& e = edges[k];
            e.direction = e.residual / e.diag + next / rr * e.direction;
        }
        team.sync();
        rr = next;
    }
    return isfinite(rr) && rr <= threshold;
}
template <class Group>
__device__ void solve_component(Group team, Workspace w, ComponentRange g,
                                Box box, bool tangent) {
    if (w.search->done || (!tangent && w.search->accepted))
        return;
    auto* edges = w.edges + g.start;
    for (int it = 0;; ++it) {
        bool ok = true, valid = true;
        for (int k = team.thread_rank(); k < g.count; k += team.size()) {
            auto& e = edges[k];
            ok &= linearize(w, e, box, tangent);
            valid &= e.diag > 0 && isfinite(e.diag);
        }
        bool feasible;
        if constexpr (std::is_same_v<Group, cooperative_groups::grid_group>) {
            if (total(team, w.search, !valid) > 0)
                break;
            feasible = total(team, w.search, !ok) == 0;
        } else {
            if (!__syncthreads_and(valid))
                break;
            feasible = __syncthreads_and(ok);
        }
        if (tangent && !feasible)
            break;
        if (g.count <= dense_limit ? !factor(w, edges, g.count)
                                   : !conjugate_gradient(team, w, g))
            break;
        if (g.hubs && (tangent || !feasible))
            transpose_product(team, w, g, false);
        if (tangent || feasible)
            return;
        if (it == w.projections)
            break;
        for (int k = team.thread_rank(); k < g.atoms; k += team.size()) {
            int i = w.vertices[g.first + k];
            correct(w, i, g.hubs ? w.rows[i].work : w.gather(i, false));
        }
        team.sync();
    }
    if (!team.thread_rank())
        atomicExch(&w.search->invalid, 1);
}

__global__ void coupled(Workspace w, int first, Box box, bool tangent) {
    solve_component(cooperative_groups::this_thread_block(), w,
                    w.groups[first + blockIdx.x], box, tangent);
}
__global__ void large_trees(Workspace w, int first, int end, Box box,
                            bool tangent) {
    auto grid = cooperative_groups::this_grid();
    for (int i = first; i < end; ++i) {
        solve_component(grid, w, w.groups[i], box, tangent);
        grid.sync();
    }
}

__global__ void load_rows(Workspace w, Frame::Atoms a, ForceFault* fault,
                          BigInt step, bool initial) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!forces_consumable(fault, a.tag, step) || i >= w.n || w.search->done)
        return;
    auto& r = w.rows[i];
    r.origin = r.trial =
        Vector{load_position(a.x, a.x_corr, i), load_position(a.y, a.y_corr, i),
               load_position(a.z, a.z_corr, i)};
    for (int d = 0; d < 3; ++d)
        r.image[d] = a.image[3 * i + d];
    if (initial)
        return;
    r.physical[0] = a.fx[i];
    r.physical[1] = a.fy[i];
    r.physical[2] = a.fz[i];
    // Correct division rounding before subtracting nearly equal reactions.
    // The two-word codec retains the low ticks lost by rounding the sum.
    auto force = []<class Word>(Word word) {
        double value = decode_force<double, true>(word);
        if constexpr (std::is_same_v<Word, ForceWords>) {
            const double residual =
                fma(-value, kForceFixedScale, double(word.coarse))
                + double(word.residual) / kResidualScale;
            value += residual / kForceFixedScale;
        }
        return value;
    };
    for (int d = 0; d < 3; ++d)
        r.force[d] = force(r.physical[d]);
}

__global__ void propose(Workspace w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto& s = *w.search;
    if (i >= w.n || s.done || s.accepted)
        return;
    auto& r = w.rows[i];
    for (int d = 0; d < 3; ++d)
        r.trial[d] = mixed_t(fma(s.alpha, r.step[d], r.origin[d]));
}
__global__ void place(Workspace w, Frame::Atoms a, bool rollback) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto& s = *w.search;
    if (i >= w.n || s.done || s.accepted)
        return;
    auto& r = w.rows[i];
    auto x = rollback || s.invalid ? r.origin : r.trial;
    for (int d = 0; d < 3; ++d)
        a.image[3 * i + d] = r.image[d];
    store_position(a.x, a.x_corr, i, x[0]);
    store_position(a.y, a.y_corr, i, x[1]);
    store_position(a.z, a.z_corr, i, x[2]);
}
constexpr double noise = 32 * std::numeric_limits<force_t>::epsilon();
__global__ void judge(Workspace w, SystemScalars* scalars, ForceFault* fault,
                      bool last) {
    auto& s = *w.search;
    if (s.done || s.accepted)
        return;
    double base = s.saved.energy;
    s.accepted = !s.invalid && !state_frozen(fault) && isfinite(scalars->energy)
                 && scalars->energy
                        <= base + noise * fabs(base) - 1e-4 * s.alpha * s.slope;
    s.alpha *= 0.5;
    s.invalid = 0;
    if (!s.accepted && last)
        s.failed = true;
}
__global__ void begin_measure(Workspace w, SystemScalars* scalars,
                              ForceFault* fault) {
    auto& s = *w.search;
    if (s.done)
        return;
    if (s.failed || state_frozen(fault)) {
        s.done = true;
        return;
    }
    s.slope = s.maximum = 0;
    s.residual = w.fixed_residual;
    s.invalid = 0;
    s.accepted = false;
    if (!isfinite(scalars->energy))
        s.error = s.done = true;
}
__global__ void measure(Workspace w, SystemScalars* scalars) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    auto& s = *w.search;
    if (s.done) {
        if (k == 0)
            *scalars = s.saved;
        return;
    }
    using Terms = ::cuda::std::array<double, 7>;
    using Sum = cub::BlockReduce<Terms, block>;
    __shared__ typename Sum::TempStorage storage;
    __shared__ Reduce::TempStorage temp;
    Terms t{};
    double maximum = 0, residual = 0;
    if (k < w.n) {
        auto& r = w.rows[k];
        auto force = w.hub(k) ? r.work : w.gather(k, false);
        for (int d = 0; d < 3; ++d) {
            r.reaction[d] = -force[d];
            r.step[d] = w.mobile(k) * (r.force[d] - force[d]);
        }
        t[6] = dot(r.step, r.step);
        maximum = sqrt(t[6]);
    }
    if (k < w.m) {
        auto& e = w.edges[k];
        auto r = e.r;
        double v = -e.lambda;
        t[0] = v * r[0] * r[0];
        t[1] = v * r[1] * r[1];
        t[2] = v * r[2] * r[2];
        t[3] = v * r[0] * r[1];
        t[4] = v * r[0] * r[2];
        t[5] = v * r[1] * r[2];
        residual = fabs(sqrt(dot(r, r)) / e.target - 1);
    }
    auto sum = Sum(storage).Reduce(t, SumComponents<double, 7>{});
    double peak = Reduce(temp).Reduce(maximum, ::cuda::maximum<>{});
    __syncthreads();
    double error = Reduce(temp).Reduce(residual, ::cuda::maximum<>{});
    if (!threadIdx.x) {
        for (int d = 0; d < 6; ++d)
            atomicAdd(scalars->stress + d, sum[d]);
        atomicAdd(&s.slope, sum[6]);
        atomic_max_nonneg(&s.maximum, peak);
        atomic_max_nonneg(&s.residual, error);
    }
}
__global__ void restore_terminal(Workspace w, Frame::Atoms a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n || !w.search->done)
        return;
    auto& r = w.rows[i];
    a.fx[i] = r.physical[0];
    a.fy[i] = r.physical[1];
    a.fz[i] = r.physical[2];
}
__global__ void commit_measure(Workspace w, SystemScalars* scalars,
                               double scale, double cap) {
    auto& s = *w.search;
    if (s.done)
        return;
    if (s.invalid || !isfinite(s.slope)) {
        s.done = s.error = true;
        return;
    }
    s.saved = *scalars;
    s.alpha = s.maximum > 0 ? fmin(scale, cap / s.maximum) : 0;
    s.accepted = s.maximum == 0;
}
} // namespace

struct ProjectedGradient::State {
    Workspace w{};
    int singles = 0, groups = 0, trees = 0, resident_blocks = 0;
    ~State() {
        cudaFree(w.rows);
        cudaFree(w.edges);
        cudaFree(w.groups);
        cudaFree(w.vertices);
        cudaFree(w.offsets);
        cudaFree(w.incidence);
        cudaFree(w.search);
    }
    void project(Box box, bool tangent, cudaStream_t stream) {
        if (singles)
            dimers<<<grid_size(singles, block), block, 0, stream>>>(
                w, singles, box, tangent);
        if (trees > singles)
            coupled<<<trees - singles, block, 0, stream>>>(w, singles, box,
                                                           tangent);
        if (resident_blocks) {
            void* args[]{&w, &trees, &groups, &box, &tangent};
#ifdef ATV_GPU_HIP
            ATV_CUDA_CHECK(hipLaunchCooperativeKernel(
                reinterpret_cast<const void*>(large_trees), resident_blocks,
                block, args, 0, stream));
#else
            ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(large_trees), resident_blocks,
                block, args, 0, stream));
#endif
        }
    }
};

DistanceConverged::DistanceConverged(double force, double tolerance)
    : force_(force), tol_(tolerance) {
    using cpu::minimizer::internal::positive;
    if (!positive(force) || !positive(tolerance) || tolerance >= 1)
        throw std::invalid_argument(
            "Use positive force and fractional distance thresholds");
}
Verdict DistanceConverged::verdict(const LoopState& s) {
    return s.metrics.max_force <= force_ && s.metrics.residual <= tol_
               ? Verdict::Converged
               : Verdict::Continue;
}
__global__ void distance_verdict(const ConvergenceMetrics* metrics,
                                 double force, double tolerance,
                                 const int* enabled, Verdict* vote) {
    if (*enabled)
        *vote = metrics->max_force <= force && metrics->residual <= tolerance
                    ? Verdict::Converged
                    : Verdict::Continue;
}

Criterion::DevicePolicy DistanceConverged::device_policy() const {
    return [force = force_, tolerance = tol_](const ConvergenceMetrics* metrics,
                                              BigInt, const int* enabled,
                                              Verdict* vote, void* stream) {
        distance_verdict<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
            metrics, force, tolerance, enabled, vote);
    };
}

ProjectedGradient::ProjectedGradient(std::map<int, double> targets,
                                     double scale, double max_step,
                                     double tolerance, int projections,
                                     int trials)
    : targets_(std::move(targets)), scale_(scale), cap_(max_step),
      tol_(tolerance), projections_(projections), trials_(trials) {
    cpu::minimizer::internal::validate_distance_parameters(
        targets_, scale, max_step, tolerance, projections, trials);
}
ProjectedGradient::~ProjectedGradient() = default;
ProjectedGradient::ProjectedGradient(ProjectedGradient&&) noexcept = default;
std::vector<DefaultBinding> ProjectedGradient::default_bindings() const {
    return {make_binding(Phase::line_search, 0),
            make_binding(Phase::convergence_check, 0)};
}

void ProjectedGradient::prepare(cpu::Frame& host, const BuildContext& ctx) {
    state_ = std::make_unique<State>();
    auto& state = *state_;
    auto& w = state.w;
    w.n = host.nlocal();
    w.fixed = ctx.runtime.opt.fixed;
    w.tolerance = tol_;
    w.projections = projections_;
    std::vector<int> mobile, ends;
    std::vector<Vec3> coords;
    std::vector<Edge> edges;
    cpu::minimizer::internal::distance_components(
        host, targets_, tol_, mobile, coords, edges, ends, w.fixed_residual);
    w.m = edges.size();
    // Single-device NeighborList sorts its own index array, leaving Frame rows stable.
    std::vector<int> vertices, offsets(w.n + 1), incidence(2 * edges.size());
    std::vector<ComponentRange> groups;
    int start = 0;
    for (int end : ends) {
        std::set<int> atoms;
        for (int k = start; k < end; ++k) {
            auto& e = edges[k];
            ++offsets[e.i + 1];
            ++offsets[e.j + 1];
            if (end - start > 1) {
                atoms.insert(e.i);
                atoms.insert(e.j);
            }
        }
        groups.push_back(
            {start, end - start, int(vertices.size()), int(atoms.size()),
             std::any_of(atoms.begin(), atoms.end(),
                         [&](int i) { return offsets[i + 1] > dense_limit; })});
        vertices.insert(vertices.end(), atoms.begin(), atoms.end());
        start = end;
    }
    state.groups = groups.size();
    state.singles = std::partition(groups.begin(), groups.end(),
                                   [](auto g) { return g.count == 1; })
                    - groups.begin();
    auto first_tree =
        std::partition(groups.begin() + state.singles, groups.end(),
                       [](auto g) { return g.count <= block; });
    state.trees = first_tree - groups.begin();
    if (first_tree != groups.end()) {
        int device, sms, active;
        ATV_CUDA_CHECK(cudaGetDevice(&device));
        ATV_CUDA_CHECK(cudaDeviceGetAttribute(
            &sms, cudaDevAttrMultiProcessorCount, device));
        ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active, large_trees, block, 0));
        int largest = 0;
        for (auto it = first_tree; it != groups.end(); ++it)
            largest = std::max(largest, it->atoms);
        state.resident_blocks =
            std::min(active * sms, int(grid_size(largest, block)));
        if (!state.resident_blocks)
            throw std::runtime_error(
                "No resident blocks for distance projection");
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    for (int k = 0; k < w.m; ++k) {
        incidence[cursor[edges[k].i]++] = k + 1;
        incidence[cursor[edges[k].j]++] = -k - 1;
    }
    auto upload = []<class T>(T*& dst, const std::vector<T>& src) {
        if (src.empty())
            return;
        auto bytes = src.size() * sizeof(T);
        ATV_CUDA_CHECK(device_malloc(&dst, bytes));
        ATV_CUDA_CHECK(
            cudaMemcpy(dst, src.data(), bytes, cudaMemcpyHostToDevice));
    };
    upload(w.edges, edges);
    upload(w.groups, groups);
    upload(w.vertices, vertices);
    upload(w.offsets, offsets);
    upload(w.incidence, incidence);
    ATV_CUDA_CHECK(device_malloc(&w.rows, w.n * sizeof(Row)));
    ATV_CUDA_CHECK(device_malloc(&w.search, sizeof(Search)));
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(w.search, 0, sizeof(Search), stream));
    int grid = grid_size(w.n, block);
    load_rows<<<grid, block, 0, stream>>>(w, ctx.frame.atoms,
                                          ctx.frame.force_fault, 0, true);
    state.project(ctx.runtime.host_box, false, stream);
    // Reject an infeasible input before the very first evaluator call.
    int invalid;
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    ATV_CUDA_CHECK(cudaMemcpy(&invalid, &w.search->invalid, sizeof(int),
                              cudaMemcpyDeviceToHost));
    if (invalid)
        throw std::runtime_error(
            "Initial distance projection failed or Jacobian is singular");
    place<<<grid, block, 0, stream>>>(w, ctx.frame.atoms, false);
}

// Trial force kernels share the driver predicate. Restore it before
// the committed force pass, without reviving a terminal outer iteration.
__global__ void gate_distance(Search* search, internal::State* batch,
                              bool committed) {
    if (batch->decision.result() != Verdict::Continue) {
        search->done = true;
        return;
    }
    batch->enabled = committed || !(search->accepted || search->done);
}

__global__ void publish_distance(const Search* s, internal::State* batch,
                                 int mobile) {
    if (!batch->enabled)
        return;
    batch->distance_failed = s->error || s->failed;
    batch->metrics.energy = s->saved.energy;
    batch->metrics.max_force = s->maximum;
    batch->metrics.rms_force = sqrt(s->slope / mobile);
    batch->metrics.residual = s->residual;
}

void ProjectedGradient::launch(const LaunchContext& ctx) {
    if (ctx.trial_evaluation)
        return;
    auto& state = *state_;
    auto w = state.w;
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    int grid = grid_size(w.n, block);
    if (ctx.at(Phase::line_search)) {
        struct Restore {
            bool& trial;
            ~Restore() { trial = false; }
        } restore{ctx.runtime.exec.trial_evaluation};
        restore.trial = true;
        for (int k = 0; k < trials_; ++k) {
            gate_distance<<<1, 1, 0, stream>>>(
                w.search, ctx.runtime.opt.batch->device, false);
            propose<<<grid, block, 0, stream>>>(w);
            state.project(ctx.runtime.host_box, false, stream);
            place<<<grid, block, 0, stream>>>(w, f.atoms, false);
            ctx.runtime.opt.reeval_forces();
            judge<<<1, 1, 0, stream>>>(w, f.scalars, f.force_fault,
                                       k + 1 == trials_);
        }
        gate_distance<<<1, 1, 0, stream>>>(w.search,
                                           ctx.runtime.opt.batch->device, true);
        place<<<grid, block, 0, stream>>>(w, f.atoms, true);
        return;
    }
    setup_output(ctx);
    publish_distance<<<1, 1, 0, stream>>>(w.search,
                                          ctx.runtime.opt.batch->device,
                                          std::max(1, ctx.runtime.opt.mobile));
}

void ProjectedGradient::setup_output(const LaunchContext& ctx) {
    auto& state = *state_;
    auto w = state.w;
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    int grid = grid_size(w.n, block);
    begin_measure<<<1, 1, 0, stream>>>(w, f.scalars, f.force_fault);
    load_rows<<<grid, block, 0, stream>>>(w, f.atoms, f.force_fault, ctx.step,
                                          false);
    state.project(ctx.runtime.host_box, true, stream);
    measure<<<grid_size(std::max(w.n, w.m), block), block, 0, stream>>>(
        w, f.scalars);
    restore_terminal<<<grid, block, 0, stream>>>(w, f.atoms);
    commit_measure<<<1, 1, 0, stream>>>(w, f.scalars, scale_, cap_);
}
void ProjectedGradient::finish(cpu::Frame& host, const BuildContext& ctx) {
    auto w = state_->w;
    Search s;
    ATV_CUDA_CHECK(
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.runtime.stream)));
    ATV_CUDA_CHECK(cudaMemcpy(&s, w.search, sizeof(s), cudaMemcpyDeviceToHost));
    if (s.error)
        throw std::runtime_error("Distance tangent projection failed or "
                                 "nonfinite physical evaluation");
    auto& metrics = *ctx.runtime.loop.metrics;
    metrics.energy = s.saved.energy;
    metrics.max_force = s.maximum;
    metrics.rms_force =
        std::sqrt(s.slope / std::max(1, ctx.runtime.opt.mobile));
    metrics.residual = s.residual;
    if (s.failed) {
        ctx.runtime.loop.status->stop_requested = true;
        ctx.runtime.loop.status->reason = "distance_search";
    }
    cpu::minimizer::internal::declare_distance_outputs(host);
    auto reaction = host.span(ATV::minimizer::kDistanceReaction);
    auto gradient = host.span(ATV::minimizer::kProjectedGradient);
    std::vector<Row> rows(w.n);
    ATV_CUDA_CHECK(cudaMemcpy(rows.data(), w.rows, w.n * sizeof(Row),
                              cudaMemcpyDeviceToHost));
    for (int i = 0; i < w.n; ++i)
        for (int d = 0; d < 3; ++d) {
            reaction(i, d) = rows[i].reaction[d];
            gradient(i, d) = -rows[i].step[d];
        }
}
void ProjectedGradient::destroy(const DestroyContext&) { state_.reset(); }
} // namespace ATV::cuda::minimizer
