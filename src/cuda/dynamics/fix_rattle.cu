/// @file src/cuda/dynamics/fix_rattle.cu
/// @brief SHAKE/RATTLE clusters on the GPU — the table, clustering and
///        coupled projections of `src/cpu/dynamics/fix_rattle.cpp`.

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/internal/rattle_sweep.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/dynamics/distance_constraints.cuh"

#include "atomiverse/cuda/device/compat/cooperative_groups.h"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md
{

namespace
{
struct Direction
{
    mixed_t x, y, z;
    __device__ mixed_t dot(Direction b) const { return x * b.x + y * b.y + z * b.z; }

    // The initial sweep projects on the reference direction. Later sweeps
    // correct the squared length for the rotation of the bond.
    __device__ mixed_t position_error(Direction r, mixed_t d2, int sweep, mixed_t& residual) const
    {
        const mixed_t len2 = r.dot(r);
        residual = fabs(len2 - d2) / d2;
        const mixed_t p2 = 2 * d2 - len2;
        return sweep < 0 ? dot(r) - sqrt(d2) : sqrt(d2) - (p2 > 0 ? sqrt(p2) : static_cast<mixed_t>(0));
    }

    __device__ mixed_t velocity_error(Direction dv, mixed_t length, mixed_t d2, mixed_t& residual) const
    {
        const mixed_t error = dot(dv);
        residual = fabs(error) * length / d2;
        return error;
    }
};
enum class Projection
{
    Position,
    Velocity,
    Reaction
};
// A segment belongs to one component, sparse row or endpoint.
struct Segment
{
    int owner, begin, end;
};
constexpr int molecular_limit = 32;
struct Colors
{
    int *start = nullptr, *rows = nullptr, *changed = nullptr;
    int count = 0, size = 0, blocks = 0;
};
struct Lincs
{
    int *row = nullptr, *neighbor = nullptr;
    mixed_t *factor = nullptr, *coef = nullptr, *s = nullptr;
    Direction* direction = nullptr;
    mixed_t *rhs = nullptr, *tmp = nullptr, *solution = nullptr;
    std::size_t edges = 0;
    int blocks = 0, count = 0;
    int *cluster = nullptr, *active = nullptr, *atoms = nullptr, *start = nullptr, *entries = nullptr;
    Segment *components = nullptr, *wide_atoms = nullptr;
    int *wide_rows = nullptr, *edge_row = nullptr;
    int ncomponents = 0, nwide_atoms = 0, nwide_rows = 0;
    mixed_t* residual = nullptr;
    Direction* impulse = nullptr;
    __device__ void power(int k, const mixed_t* current, mixed_t* next) const
    {
        mixed_t sum = 0;
        for (int e = row[k]; e < row[k + 1]; ++e)
            sum += coef[e] * current[neighbor[e]];
        next[k] = sum;
        solution[k] += sum;
    }
};
} // namespace

struct DistanceConstraints::State
{
    std::vector<bool> endpoints;
    Lincs lincs;
    Colors colors;
    cudaStream_t side = nullptr;
    void project(const LaunchContext& /*ctx*/, Projection /*stage*/, int /*order*/, int /*limit*/, mixed_t /*tol*/,
                 double /*scale*/) const;
    int n_constraints = 0;
    int n_clusters = 0;
    int n_atoms = 0;
    int* offset = nullptr;  ///< CSR over constraints, n_clusters + 1.
    int2* pair = nullptr;   ///< (i, j) rows per constraint.
    mixed_t* d2 = nullptr;  ///< Target squared distance [Å²].
    mixed_t* imi = nullptr; ///< 1/m_i.
    mixed_t* imj = nullptr; ///< 1/m_j.
    mixed_t* lambda = nullptr;
    mixed_t* acceleration = nullptr;
    mixed_t* ref = nullptr; ///< 3 per constraint: reference r_i − r_j [Å].
};

namespace
{

struct Positions
{
    pos_t *x, *y, *z, *xc, *yc, *zc;
};

__global__ void rattle_snapshot(Positions p, const int2* __restrict__ pair, mixed_t* __restrict__ ref, mixed_t* lambda,
                                int n, cuda::Box box, const ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n || state_frozen(fault))
        return;
    box = box.current();
    lambda[k] = 0;
    const int2 ij = pair[k];
    mixed_t sx = load_position(p.x, p.xc, ij.x) - load_position(p.x, p.xc, ij.y);
    mixed_t sy = load_position(p.y, p.yc, ij.x) - load_position(p.y, p.yc, ij.y);
    mixed_t sz = load_position(p.z, p.zc, ij.x) - load_position(p.z, p.zc, ij.y);
    box.min_image(sx, sy, sz);
    ref[3 * k + 0] = sx;
    ref[3 * k + 1] = sy;
    ref[3 * k + 2] = sz;
}

__device__ __forceinline__ void add_position(pos_t* primary, pos_t* correction, int i, mixed_t delta)
{
    store_position(primary, correction, i, load_position(primary, correction, i) + delta);
}

__device__ Direction bond_vector(Positions p, int2 ij, const cuda::Box& box)
{
    const auto [i, j] = ij;
    Direction r{load_position(p.x, p.xc, i) - load_position(p.x, p.xc, j),
                load_position(p.y, p.yc, i) - load_position(p.y, p.yc, j),
                load_position(p.z, p.zc, i) - load_position(p.z, p.zc, j)};
    box.min_image(r.x, r.y, r.z);
    return r;
}
// A cooperative grid owns the table when any component exceeds a warp.
// A sweep has one writer per constraint, then one per constrained atom.
// The final flag slot is the grid-wide OR of the component flags.

struct GridProjection
{
    Positions p{};
    mixed_t *vx = nullptr, *vy = nullptr, *vz = nullptr;
    const int2* pair = nullptr;
    const mixed_t *d2 = nullptr, *imi = nullptr, *imj = nullptr, *ref = nullptr;
    mixed_t *lambda = nullptr, *acc = nullptr;
    const fixed_t *fx = nullptr, *fy = nullptr, *fz = nullptr;
    Lincs l;
    int n = 0, clusters = 0, order = 0, limit = 0;
    mixed_t tol = 0;
    double scale = 0;
    cuda::Box box;
    ForceFault* fault = nullptr;
    Projection stage{};
    __device__ Direction contribution(int i, int k) const
    {
        mixed_t weight = l.s[k] * l.solution[k] * (pair[k].x == i ? -imi[k] : imj[k]);
        auto b = l.direction[k];
        return {weight * b.x, weight * b.y, weight * b.z};
    }
};

#ifndef ATV_GPU_HIP
using LoopHandle = cudaGraphConditionalHandle;
#else
using LoopHandle = int;
#endif

// During MD capture the enclosing WHILE node schedules each correction.
// Eager stages (including initial reactions) iterate in the resident grid.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the barriers of the grid order all of its stages.
__global__ void project_grid(GridProjection g, LoopHandle handle, bool captured, bool first)
{
    auto grid = cooperative_groups::this_grid();
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const auto& l = g.l;
    const bool position = g.stage == Projection::Position;
    const bool reaction = g.stage == Projection::Reaction;
    if (state_frozen(g.fault))
        return;
    grid.sync();
    g.box = g.box.current();
    int sweep = first ? (position ? -1 : 0) : l.active[g.clusters + 1];
    if (first)
    {
        for (int k = lane; k < g.n; k += stride)
        {
            Direction r = g.stage == Projection::Velocity ? bond_vector(g.p, g.pair[k], g.box)
                                                          : Direction{g.ref[3 * k], g.ref[3 * k + 1], g.ref[3 * k + 2]};
            mixed_t len = sqrt(r.dot(r));
            if (!(len > 0) || !isfinite(len))
                raise_force_fault(g.fault, ForceFault::kConstraint, g.pair[k].x);
            l.direction[k] = {r.x / len, r.y / len, r.z / len};
            if (!position && !reaction)
                g.lambda[k] = len;
        }
        if (reaction)
        {
            for (int a = lane; a < l.count; a += stride)
            {
                int i = l.atoms[a];
                int k = l.entries[l.start[a]];
                mixed_t im = g.pair[k].x == i ? g.imi[k] : g.imj[k];
                g.acc[3 * i] = decode_force<mixed_t>(g.fx[i]) * im;
                g.acc[3 * i + 1] = decode_force<mixed_t>(g.fy[i]) * im;
                g.acc[3 * i + 2] = decode_force<mixed_t>(g.fz[i]) * im;
            }
        }
        grid.sync();
        for (int e = lane; e < l.edges; e += stride)
            l.coef[e] = l.factor[e] * l.direction[l.edge_row[e]].dot(l.direction[l.neighbor[e]]);
    }
    using Reduce = cub::BlockReduce<mixed_t, kDefaultBlock>;
    __shared__ Reduce::TempStorage scratch;
    for (;; ++sweep)
    {
        for (int c = lane; c <= g.clusters; c += stride)
            l.active[c] = 0;
        grid.sync();
        for (int k = lane; k < g.n; k += stride)
        {
            auto ij = g.pair[k];
            int i = ij.x;
            int j = ij.y;
            Direction b = l.direction[k];
            mixed_t error = 0;
            mixed_t residual = 0;
            if (position)
            {
                error = b.position_error(bond_vector(g.p, ij, g.box), g.d2[k], sweep, residual);
            }
            else
            {
                Direction dv{g.vx[i] - g.vx[j], g.vy[i] - g.vy[j], g.vz[i] - g.vz[j]};
                if (reaction)
                {
                    // r·(a_i-a_j) + |v_i-v_j|² / ftm2v = 0.
                    Direction r{g.ref[3 * k], g.ref[3 * k + 1], g.ref[3 * k + 2]};
                    Direction da{g.acc[3 * i] - g.acc[3 * j], g.acc[3 * i + 1] - g.acc[3 * j + 1],
                                 g.acc[3 * i + 2] - g.acc[3 * j + 2]};
                    double target = dv.dot(dv) / g.scale;
                    double eq = r.dot(da) + target;
                    residual = fabs(eq) / fmax(1., fabs(target));
                    error = eq / sqrt(r.dot(r));
                }
                else
                {
                    error = b.velocity_error(dv, g.lambda[k], g.d2[k], residual);
                }
            }
            if (!isfinite(residual) || (residual > g.tol && sweep >= g.limit))
                raise_force_fault(g.fault, ForceFault::kConstraint, i);
            l.residual[k] = residual;
            l.solution[k] = l.rhs[k] = l.s[k] * error;
        }
        grid.sync();
        // max(tile maxima) > tol iff any tile exceeds tol.
        for (int t = blockIdx.x; t < l.ncomponents; t += gridDim.x)
        {
            auto seg = l.components[t];
            int k = seg.begin + threadIdx.x;
            mixed_t worst =
                Reduce(scratch).Reduce(k < seg.end ? l.residual[k] : static_cast<mixed_t>(0), ::cuda::maximum<>{});
            if (!threadIdx.x && (sweep < 0 || worst > g.tol))
            {
                atomicExch(l.active + seg.owner, 1);
                atomicExch(l.active + g.clusters, 1);
            }
            __syncthreads();
        }
        grid.sync();
        if (state_frozen(g.fault) || !l.active[g.clusters])
        {
#ifndef ATV_GPU_HIP
            if (captured && !lane)
                cudaGraphSetConditional(handle, 0);
#endif
            break;
        }
        auto* current = l.rhs;
        auto* next = l.tmp;
        for (int term = 0; term < g.order; ++term)
        {
            for (int k = lane; k < g.n; k += stride)
            {
                if (!l.active[l.cluster[k]])
                    continue;
                if (l.row[k + 1] - l.row[k] <= 32)
                    l.power(k, current, next);
            }
            for (int w = blockIdx.x; w < l.nwide_rows; w += gridDim.x)
            {
                int k = l.wide_rows[w];
                if (!l.active[l.cluster[k]])
                    continue;
                mixed_t part = 0;
                for (int e = l.row[k] + threadIdx.x; e < l.row[k + 1]; e += blockDim.x)
                    part += l.coef[e] * current[l.neighbor[e]];
                mixed_t sum = Reduce(scratch).Sum(part);
                if (!threadIdx.x)
                {
                    next[k] = sum;
                    l.solution[k] += sum;
                }
                __syncthreads();
            }
            grid.sync();
            auto* old = current;
            current = next;
            next = old;
        }
        if (position || reaction)
        {
            for (int k = lane; k < g.n; k += stride)
            {
                if (l.active[l.cluster[k]])
                    g.lambda[k] += l.s[k] * l.solution[k];
            }
        }
        if (l.nwide_atoms)
        {
            using Vec = ::cuda::std::array<mixed_t, 3>;
            using Gather = cub::BlockReduce<Vec, kDefaultBlock>;
            __shared__ Gather::TempStorage temp;
            for (int w = lane; w < l.nwide_atoms; w += stride)
            {
                auto seg = l.wide_atoms[w];
                if (seg.begin == l.start[seg.owner])
                    l.impulse[seg.owner] = {};
            }
            grid.sync();
            for (int w = blockIdx.x; w < l.nwide_atoms; w += gridDim.x)
            {
                auto seg = l.wide_atoms[w];
                int e = seg.begin + threadIdx.x;
                Direction d{};
                if (e < seg.end)
                    d = g.contribution(l.atoms[seg.owner], l.entries[e]);
                Vec sum = Gather(temp).Reduce(Vec{d.x, d.y, d.z}, SumComponents<mixed_t, 3>{});
                if (!threadIdx.x)
                {
                    auto& out = l.impulse[seg.owner];
                    atomicAdd(&out.x, sum[0]);
                    atomicAdd(&out.y, sum[1]);
                    atomicAdd(&out.z, sum[2]);
                }
                __syncthreads();
            }
            grid.sync();
        }
        for (int a = lane; a < l.count; a += stride)
        {
            int i = l.atoms[a];
            if (!l.active[l.cluster[l.entries[l.start[a]]]])
                continue;
            Direction delta{};
            if (l.start[a + 1] - l.start[a] > 32)
            {
                delta = l.impulse[a];
            }
            else
            {
                for (int e = l.start[a]; e < l.start[a + 1]; ++e)
                {
                    auto d = g.contribution(i, l.entries[e]);
                    delta.x += d.x;
                    delta.y += d.y;
                    delta.z += d.z;
                }
            }
            if (reaction)
            {
                g.acc[3 * i] += delta.x;
                g.acc[3 * i + 1] += delta.y;
                g.acc[3 * i + 2] += delta.z;
            }
            else
            {
                if (position)
                {
                    add_position(g.p.x, g.p.xc, i, delta.x);
                    add_position(g.p.y, g.p.yc, i, delta.y);
                    add_position(g.p.z, g.p.zc, i, delta.z);
                }
                g.vx[i] += delta.x * g.scale;
                g.vy[i] += delta.y * g.scale;
                g.vz[i] += delta.z * g.scale;
            }
        }
        grid.sync();
#ifndef ATV_GPU_HIP
        if (captured)
        {
            if (!lane)
            {
                l.active[g.clusters + 1] = sweep + 1;
                cudaGraphSetConditional(handle, 1);
            }
            return;
        }
#endif
    }
    if (position || reaction)
    {
        for (int k = lane; k < g.n; k += stride)
        {
            Direction r{g.ref[3 * k], g.ref[3 * k + 1], g.ref[3 * k + 2]};
            g.lambda[k] = -g.lambda[k] / sqrt(r.dot(r));
        }
    }
}

// One thread owns a disjoint CSR slice and its endpoints. Fuse projection,
// sparse series and refinement so each cluster can stop independently.
template <bool Position>
__global__ void lincs_project(Positions p, mixed_t* vx, mixed_t* vy, mixed_t* vz, const int* offset, const int2* pair,
                              const mixed_t* d2_table, const mixed_t* imi, const mixed_t* imj, const mixed_t* ref,
                              mixed_t* lambda, int n_clusters, Lincs l, int order, mixed_t inv_dt, mixed_t tol,
                              int max_iter, cuda::Box box, ForceFault* fault)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_clusters || state_frozen(fault))
        return;
    box = box.current();
    const int first = offset[c];
    const int end = offset[c + 1];
    for (int k = first; k < end; ++k)
    {
        Direction r{};
        if constexpr (Position)
        {
            r = {ref[3 * k], ref[3 * k + 1], ref[3 * k + 2]};
        }
        else
        {
            r = bond_vector(p, pair[k], box);
        }
        const mixed_t len = sqrt(r.dot(r));
        if (!(len > 0) || !isfinite(len))
        {
            raise_force_fault(fault, ForceFault::kConstraint, pair[k].x);
            return;
        }
        l.direction[k] = {r.x / len, r.y / len, r.z / len};
        // The snapshot zeroed lambda for accumulated position impulses.
        // After post_force the velocity solve can reuse it for lengths.
        if constexpr (!Position)
            lambda[k] = len;
    }
    for (int k = first; k < end; ++k)
    {
        for (int e = l.row[k]; e < l.row[k + 1]; ++e)
            l.coef[e] = l.factor[e] * l.direction[k].dot(l.direction[l.neighbor[e]]);
    }

    // Sweep -1 projects along the reference directions before refinement.
    for (int sweep = Position ? -1 : 0;; ++sweep)
    {
        mixed_t worst = 0;
        for (int k = first; k < end; ++k)
        {
            const auto b = l.direction[k];
            const mixed_t d2 = d2_table[k];
            mixed_t error = 0;
            mixed_t residual = 0;
            if constexpr (Position)
            {
                error = b.position_error(bond_vector(p, pair[k], box), d2, sweep, residual);
            }
            else
            {
                const auto [i, j] = pair[k];
                error = b.velocity_error({vx[i] - vx[j], vy[i] - vy[j], vz[i] - vz[j]}, lambda[k], d2, residual);
            }
            if (!isfinite(residual))
            {
                raise_force_fault(fault, ForceFault::kConstraint, pair[k].x);
                return;
            }
            worst = fmax(worst, residual);
            l.solution[k] = l.rhs[k] = l.s[k] * error;
        }
        if (sweep >= 0 && worst <= tol)
            break;
        if (sweep >= max_iter)
        {
            raise_force_fault(fault, ForceFault::kConstraint, pair[first].x);
            return;
        }

        // sum A^n rhs, with no products needed for an isolated constraint.
        mixed_t* current = l.rhs;
        mixed_t* next = l.tmp;
        for (int term = 0; term < order && end - first > 1; ++term)
        {
            for (int k = first; k < end; ++k)
            {
                l.power(k, current, next);
            }
            auto* previous = current;
            current = next;
            next = previous;
        }
        for (int k = first; k < end; ++k)
        {
            const auto b = l.direction[k];
            const mixed_t mu = l.s[k] * l.solution[k];
            if constexpr (Position)
                lambda[k] += mu;
            auto apply = [&](int i, mixed_t g) {
                const mixed_t dx = g * b.x;
                const mixed_t dy = g * b.y;
                const mixed_t dz = g * b.z;
                if constexpr (Position)
                {
                    add_position(p.x, p.xc, i, dx);
                    add_position(p.y, p.yc, i, dy);
                    add_position(p.z, p.zc, i, dz);
                }
                vx[i] += dx * inv_dt;
                vy[i] += dy * inv_dt;
                vz[i] += dz * inv_dt;
            };
            apply(pair[k].x, -mu * imi[k]);
            apply(pair[k].y, mu * imj[k]);
        }
    }
    if constexpr (Position)
    {
        for (int k = first; k < end; ++k)
        {
            const Direction r{ref[3 * k], ref[3 * k + 1], ref[3 * k + 2]};
            lambda[k] = -lambda[k] / sqrt(r.dot(r));
        }
    }
}

struct ProjectionRow
{
    Direction r, direction;
    double rhs, error, min_diagonal;
    __device__ double coefficient(const ProjectionRow& other) const { return r.dot(other.direction); }
};

template <bool Position>
__device__ double project_rows(Positions p, mixed_t* vx, mixed_t* vy, mixed_t* vz, const int2* pair, const mixed_t* d2,
                               const mixed_t* imi, const mixed_t* imj, const mixed_t* ref, mixed_t inv_dt, mixed_t tol,
                               const cuda::Box& box, mixed_t* lambda, int k0, int k1)
{
    const auto bond = [&](int k) { return ATV::md::internal::RattleBond{pair[k].x, pair[k].y}; };
    const bool star = Position && k1 - k0 == 3 && bond(k0).forms_star(bond(k0 + 1), bond(k0 + 2));
    const auto shared_mass = [&](int a, int b) { return bond(a).shared_mass(bond(b), imi[a], imj[a]); };
    const auto equation = [&](int k) {
        const auto r = bond_vector(p, pair[k], box);
        if constexpr (Position)
        {
            const mixed_t sigma = r.dot(r) - d2[k];
            return ProjectionRow{
                r, {ref[3 * k], ref[3 * k + 1], ref[3 * k + 2]}, -0.5 * sigma, fabs(sigma) / d2[k], 5e-13};
        }
        else
        {
            const int i = pair[k].x;
            const int j = pair[k].y;
            const mixed_t rv = r.dot({vx[i] - vx[j], vy[i] - vy[j], vz[i] - vz[j]});
            return ProjectionRow{r, r, -rv, fabs(rv) / d2[k], 0.};
        }
    };
    const auto apply = [&](int k, Direction s, mixed_t g) {
        const int i = pair[k].x;
        const int j = pair[k].y;
        const mixed_t gi = g * imi[k];
        const mixed_t gj = g * imj[k];
        if constexpr (Position)
        {
            lambda[k] += g;
            add_position(p.x, p.xc, i, gi * s.x);
            add_position(p.y, p.yc, i, gi * s.y);
            add_position(p.z, p.zc, i, gi * s.z);
            add_position(p.x, p.xc, j, -gj * s.x);
            add_position(p.y, p.yc, j, -gj * s.y);
            add_position(p.z, p.zc, j, -gj * s.z);
        }
        const mixed_t scale = Position ? inv_dt : static_cast<mixed_t>(1);
        vx[i] += gi * s.x * scale;
        vy[i] += gi * s.y * scale;
        vz[i] += gi * s.z * scale;
        vx[j] -= gj * s.x * scale;
        vy[j] -= gj * s.y * scale;
        vz[j] -= gj * s.z * scale;
    };
    return ATV::md::internal::rattle_sweep(k0, k1, !star, tol, equation, apply, shared_mass);
}

template <bool Position>
__global__ void rattle_project(Positions p, mixed_t* __restrict__ vx, mixed_t* __restrict__ vy,
                               mixed_t* __restrict__ vz, const int* __restrict__ offset, const int2* __restrict__ pair,
                               const mixed_t* __restrict__ d2, const mixed_t* __restrict__ imi,
                               const mixed_t* __restrict__ imj, const mixed_t* __restrict__ ref, int n_clusters,
                               mixed_t inv_dt, mixed_t tol, int max_iter, cuda::Box box, ForceFault* fault,
                               mixed_t* lambda)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_clusters || state_frozen(fault))
        return;
    box = box.current();
    const int k0 = offset[c];
    const int k1 = offset[c + 1];

    if (k1 - k0 > molecular_limit)
        return;
    for (int iter = 0; iter < max_iter; ++iter)
    {
        if (project_rows<Position>(p, vx, vy, vz, pair, d2, imi, imj, ref, inv_dt, tol, box, lambda, k0, k1) <= tol)
            return;
    }
    raise_force_fault(fault, ForceFault::kConstraint, pair[k0].x);
}

__global__ void constraint_virial(const mixed_t* lambda, const mixed_t* ref, int n, double scale, acc_t* stress,
                                  const ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n || state_frozen(fault))
        return;
    const double l = static_cast<double>(lambda[k]) * scale;
    const double x = ref[3 * k];
    const double y = ref[3 * k + 1];
    const double z = ref[3 * k + 2];
    const double w[6] = {x * x, y * y, z * z, x * y, x * z, y * z};
    for (int d = 0; d < 6; ++d)
        atomicAdd(stress + d, l * w[d]);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one thread solves one cluster from start to end.
__global__ void shake_predict_forces(Positions p, const int* offset, const int2* pair, const mixed_t* d2,
                                     const mixed_t* imi, const mixed_t* imj, const mixed_t* ref, mixed_t* lambda,
                                     mixed_t* predicted, const fixed_t* fx, const fixed_t* fy, const fixed_t* fz,
                                     mixed_t* vx, mixed_t* vy, mixed_t* vz, bool drift, int clusters, double dt,
                                     double dtfsq, mixed_t tolerance, int max_iter, cuda::Box box, ForceFault* fault,
                                     const internal::NhDrift* nh)
{
    const int cluster = blockIdx.x * blockDim.x + threadIdx.x;
    if (cluster >= clusters || state_frozen(fault))
        return;
    box = nh ? nh->next_box : box.current();
    const int begin = offset[cluster];
    const int end = offset[cluster + 1];
    mixed_t increment[3]{};
    for (int k = begin; k < end; ++k)
    {
        const int atoms[2] = {pair[k].x, pair[k].y};
        const mixed_t im[2] = {imi[k], imj[k]};
        for (int a = 0; a < 2; ++a)
        {
            const int i = atoms[a];
            if (nh)
            {
                // Only iterative corrections, the drift is relative below.
                predicted[3 * i] = predicted[3 * i + 1] = predicted[3 * i + 2] = 0;
                continue;
            }
            const mixed_t x[] = {load_position(p.x, p.xc, i), load_position(p.y, p.yc, i), load_position(p.z, p.zc, i)};
            const mixed_t v[] = {vx[i], vy[i], vz[i]};
            const mixed_t f[] = {decode_force<mixed_t>(fx[i]), decode_force<mixed_t>(fy[i]),
                                 decode_force<mixed_t>(fz[i])};
            for (int d = 0; d < 3; ++d)
            {
                const mixed_t u = ATV::md::internal::shake_predict(
                    static_cast<mixed_t>(0), v[d], f[d], static_cast<mixed_t>(dt), static_cast<mixed_t>(dtfsq) * im[a]);
                predicted[3 * i + d] = x[d] + u;
                if (end == begin + 1)
                    increment[d] += a == 0 ? u : -u;
            }
        }
    }
    int iteration = 0;
    for (; iteration < max_iter; ++iteration)
    {
        mixed_t worst = 0;
        for (int k = begin; k < end; ++k)
        {
            const int i = pair[k].x;
            const int j = pair[k].y;
            mixed_t* xi = predicted + 3 * i;
            mixed_t* xj = predicted + 3 * j;
            mixed_t r[3] = {xi[0] - xj[0], xi[1] - xj[1], xi[2] - xj[2]};
            if (nh)
            {
                const mixed_t dv[] = {vx[i] - vx[j], vy[i] - vy[j], vz[i] - vz[j]};
                for (int d = 0; d < 3; ++d)
                {
                    r[d] += ATV::md::internal::nh_drift(ref[3 * k + d], dv[d], static_cast<mixed_t>(nh->strain[d]),
                                                        static_cast<mixed_t>(nh->step[d]), &increment[d]);
                }
            }
            box.min_image(r[0], r[1], r[2]);
            const mixed_t error =
                ATV::md::internal::shake_update(xi, xj, r, ref + 3 * k, d2[k], imi[k], imj[k], tolerance,
                                                end == begin + 1, lambda[k], iteration == 0 ? increment : nullptr,
                                                static_cast<mixed_t>(box.length(0) + box.length(1) + box.length(2)));
            worst = fmax(worst, error);
        }
        if (worst <= tolerance)
            break;
    }
    if (iteration == max_iter)
    {
        raise_force_fault(fault, ForceFault::kConstraint, pair[begin].x);
        return;
    }
    if (!drift || iteration == 0)
        return;

    // The converged positions are dead. Reuse their slots for the net
    // velocity change so small impulses sum before rounding against v.
    // Each thread owns all endpoints of its cluster.
    mixed_t* delta = predicted;
    for (int k = begin; k < end; ++k)
    {
        for (int d = 0; d < 3; ++d)
            delta[3 * pair[k].x + d] = delta[3 * pair[k].y + d] = 0;
    }
    for (int k = begin; k < end; ++k)
    {
        for (int d = 0; d < 3; ++d)
        {
            const mixed_t impulse = lambda[k] * ref[3 * k + d] / static_cast<mixed_t>(nh ? nh->step[d] : dt);
            delta[3 * pair[k].x + d] += impulse * imi[k];
            delta[3 * pair[k].y + d] -= impulse * imj[k];
        }
    }
    for (int k = begin; k < end; ++k)
    {
        const int atoms[2] = {pair[k].x, pair[k].y};
        for (int i : atoms)
        {
            mixed_t* dv = delta + 3 * i;
            if (dv[0] == 0 && dv[1] == 0 && dv[2] == 0)
                continue;
            vx[i] += dv[0];
            vy[i] += dv[1];
            vz[i] += dv[2];
            // A shared endpoint may recur later in the same cluster.
            dv[0] = dv[1] = dv[2] = 0;
        }
    }
}

__global__ void add_shake_forces(const int2* pair, const mixed_t* ref, const mixed_t* lambda, int n, double dtfsq,
                                 fixed_t* fx, fixed_t* fy, fixed_t* fz, ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n || state_frozen(fault))
        return;
    const int i = pair[k].x;
    const int j = pair[k].y;
    const double l = static_cast<double>(lambda[k]) / dtfsq;
    fixed_t* f[3] = {fx, fy, fz};
    for (int d = 0; d < 3; ++d)
    {
        const double force = l * static_cast<double>(ref[3 * k + d]);
        add_force(f[d], i, force, fault);
        add_force(f[d], j, -force, fault);
    }
}

__device__ void initialize_row(int k, const int2* pair, const mixed_t* imi, const mixed_t* imj, mixed_t* acceleration,
                               const fixed_t* fx, const fixed_t* fy, const fixed_t* fz)
{
    const int i = pair[k].x;
    const int j = pair[k].y;
    acceleration[3 * i] = decode_force<mixed_t>(fx[i]) * imi[k];
    acceleration[3 * i + 1] = decode_force<mixed_t>(fy[i]) * imi[k];
    acceleration[3 * i + 2] = decode_force<mixed_t>(fz[i]) * imi[k];
    acceleration[3 * j] = decode_force<mixed_t>(fx[j]) * imj[k];
    acceleration[3 * j + 1] = decode_force<mixed_t>(fy[j]) * imj[k];
    acceleration[3 * j + 2] = decode_force<mixed_t>(fz[j]) * imj[k];
}

__device__ double reaction_row(int k, const int2* pair, const mixed_t* imi, const mixed_t* imj, const mixed_t* ref,
                               mixed_t* lambda, mixed_t* acceleration, const mixed_t* vx, const mixed_t* vy,
                               const mixed_t* vz, double ftm2v, ForceFault* fault)
{
    const int i = pair[k].x;
    const int j = pair[k].y;
    const double dv[3] = {static_cast<double>(vx[i] - vx[j]), static_cast<double>(vy[i] - vy[j]),
                          static_cast<double>(vz[i] - vz[j])};
    double rv2 = 0;
    double ra = 0;
    double r2 = 0;
    for (int d = 0; d < 3; ++d)
    {
        const double r = ref[3 * k + d];
        rv2 += dv[d] * dv[d];
        r2 += r * r;
        ra += r * static_cast<double>(acceleration[3 * i + d] - acceleration[3 * j + d]);
    }
    if (!(r2 > 0))
    {
        raise_force_fault(fault, ForceFault::kConstraint, i);
        return INFINITY;
    }
    const double target = rv2 / ftm2v;
    const double residual = ra + target;

    const double dl = -residual / (static_cast<double>(imi[k] + imj[k]) * r2);
    lambda[k] += static_cast<mixed_t>(dl);
    for (int d = 0; d < 3; ++d)
    {
        acceleration[3 * i + d] +=
            static_cast<mixed_t>(dl * static_cast<double>(imi[k]) * static_cast<double>(ref[3 * k + d]));
        acceleration[3 * j + d] -=
            static_cast<mixed_t>(dl * static_cast<double>(imj[k]) * static_cast<double>(ref[3 * k + d]));
    }

    return fabs(residual) / fmax(1.0, fabs(target));
}

// Each color is a matching. The grid barrier makes every endpoint update
// visible before the next matching reads it, including across blocks.
__global__ void colored_project(GridProjection g, Colors colors)
{
    auto grid = cooperative_groups::this_grid();
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    if (state_frozen(g.fault))
        return;
    grid.sync();
    g.box = g.box.current();
    // Reaction initialization writes both endpoints, so color it too.
    for (int sweep = g.stage == Projection::Reaction ? -1 : 0; sweep < g.limit; ++sweep)
    {
        if (lane == 0)
            *colors.changed = 0;
        grid.sync();
        bool changed = false;
        for (int c = 0; c < colors.count; ++c)
        {
            for (int q = colors.start[c] + lane; q < colors.start[c + 1]; q += stride)
            {
                const int k = colors.rows[q];
                if (sweep < 0)
                {
                    initialize_row(k, g.pair, g.imi, g.imj, g.acc, g.fx, g.fy, g.fz);
                    continue;
                }
                double error = 0.0;
                if (g.stage == Projection::Reaction)
                {
                    error = reaction_row(k, g.pair, g.imi, g.imj, g.ref, g.lambda, g.acc, g.vx, g.vy, g.vz, g.scale,
                                         g.fault);
                }
                else if (g.stage == Projection::Position)
                {
                    error = project_rows<true>(g.p, g.vx, g.vy, g.vz, g.pair, g.d2, g.imi, g.imj, g.ref, g.scale, g.tol,
                                               g.box, g.lambda, k, k + 1);
                }
                else
                {
                    error = project_rows<false>(g.p, g.vx, g.vy, g.vz, g.pair, g.d2, g.imi, g.imj, g.ref, 1, g.tol,
                                                g.box, g.lambda, k, k + 1);
                }
                changed |= error > g.tol;
            }
            grid.sync();
        }
        if (changed)
            atomicExch(colors.changed, 1);
        grid.sync();
        const bool done = (*colors.changed) == 0;
        grid.sync();
        if (sweep >= 0 && done)
            return;
    }
    if (lane == 0)
        raise_force_fault(g.fault, ForceFault::kConstraint, g.pair[colors.rows[0]].x);
}

__global__ void initial_reactions(const int* offset, const int2* pair, const mixed_t* imi, const mixed_t* imj,
                                  const mixed_t* ref, mixed_t* lambda, mixed_t* acceleration, const fixed_t* fx,
                                  const fixed_t* fy, const fixed_t* fz, const mixed_t* vx, const mixed_t* vy,
                                  const mixed_t* vz, int clusters, double ftm2v, double tolerance, int max_iter,
                                  ForceFault* fault)
{
    const int cluster = blockIdx.x * blockDim.x + threadIdx.x;
    if (cluster >= clusters || state_frozen(fault))
        return;
    const int begin = offset[cluster];
    const int end = offset[cluster + 1];
    if (end - begin > molecular_limit)
        return;
    for (int k = begin; k < end; ++k)
        initialize_row(k, pair, imi, imj, acceleration, fx, fy, fz);
    int iteration = 0;
    for (; iteration < max_iter; ++iteration)
    {
        double worst = 0;
        for (int k = begin; k < end; ++k)
        {
            worst = fmax(worst, reaction_row(k, pair, imi, imj, ref, lambda, acceleration, vx, vy, vz, ftm2v, fault));
        }
        if (worst <= tolerance)
            break;
    }
    if (iteration == max_iter)
        raise_force_fault(fault, ForceFault::kConstraint, pair[begin].x);
}

template <typename T>
std::vector<T> download(const T* device, int n)
{
    std::vector<T> host(static_cast<std::size_t>(std::max(n, 0)));
    if (n > 0)
        ATV_CUDA_CHECK(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

template <typename T>
T* upload(const std::vector<T>& host)
{
    T* device = nullptr;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, std::max<std::size_t>(1, host.size()) * sizeof(T)));
    if (!host.empty())
        ATV_CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

/// One constrained pair of rows and its distance [Å].
struct Row
{
    int i, j;
    double distance;
};

/// The rows that the rules select from the topology of `f`.
std::vector<Row> constraint_rows(const cuda::Frame& f, const auto& bond_rules, const auto& angle_rules)
{
    const auto bi = download(f.bonds.atomi, f.n_bonds());
    const auto bj = download(f.bonds.atomj, f.n_bonds());
    const auto bt = download(f.bonds.type, f.n_bonds());
    const auto ai = download(f.angles.atomi, f.n_angles());
    const auto aj = download(f.angles.atomj, f.n_angles());
    const auto ak = download(f.angles.atomk, f.n_angles());
    const auto at = download(f.angles.type, f.n_angles());

    // The CPU table order: per owner atom (bond atom i, angle centre j) its
    // bonds, then its angles, each against every rule in registration order.
    struct Entry
    {
        int owner, kind, index;
    };
    std::vector<Entry> entries;
    entries.reserve(bi.size() + ai.size());
    for (int k = 0; k < f.n_bonds(); ++k)
        entries.push_back({bi[static_cast<std::size_t>(k)], 0, k});
    for (int k = 0; k < f.n_angles(); ++k)
        entries.push_back({aj[static_cast<std::size_t>(k)], 1, k});
    std::ranges::stable_sort(entries, [](const Entry& a, const Entry& b) {
        return a.owner != b.owner ? a.owner < b.owner : a.kind < b.kind;
    });
    std::vector<Row> table;
    for (const Entry& e : entries)
    {
        const auto q = static_cast<std::size_t>(e.index);
        if (e.kind == 0)
        {
            for (const auto& r : bond_rules)
            {
                if (bt[q] == r.type)
                    table.push_back({bi[q], bj[q], r.distance});
            }
        }
        else
        {
            for (const auto& r : angle_rules)
            {
                if (at[q] == r.type)
                    table.push_back({ai[q], ak[q], r.distance});
            }
        }
    }
    if (table.empty())
    {
        throw std::runtime_error("cuda::md::DistanceConstraints: no constraints matched the "
                                 "topology. Did "
                                 "you call constrain_bond()/constrain_angle() with the right type "
                                 "indices?");
    }
    const int n_atoms = f.n_atoms();
    for (const Row& r : table)
    {
        if (r.i < 0 || r.i >= n_atoms || r.j < 0 || r.j >= n_atoms || r.i == r.j)
        {
            throw std::runtime_error("cuda::md::DistanceConstraints: a "
                                     "constrained pair names a row outside "
                                     "the frame");
        }
    }
    return table;
}

/// Clusters: connected components over shared atoms, ids by first
/// appearance in table order, constraints in table order within each.
/// @param offset Receives the CSR offsets of the clusters.
/// @return Cluster of each row.
std::vector<int> cluster_rows(const std::vector<Row>& table, int n_atoms, std::vector<int>& offset)
{
    std::vector<int> parent(static_cast<std::size_t>(n_atoms));
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int v) {
        while (parent[static_cast<std::size_t>(v)] != v)
        {
            auto& p = parent[static_cast<std::size_t>(v)];
            p = parent[static_cast<std::size_t>(p)];
            v = p;
        }
        return v;
    };
    for (const Row& r : table)
    {
        const int a = find(r.i);
        const int b = find(r.j);
        if (a != b)
            parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
    }
    std::unordered_map<int, int> cluster_id;
    std::vector<int> cluster_of(table.size());
    for (std::size_t k = 0; k < table.size(); ++k)
        cluster_of[k] = cluster_id.emplace(find(table[k].i), static_cast<int>(cluster_id.size())).first->second;
    offset.assign(cluster_id.size() + 1, 0);
    for (int c : cluster_of)
        ++offset[static_cast<std::size_t>(c) + 1];
    std::partial_sum(offset.begin(), offset.end(), offset.begin());
    return cluster_of;
}

/// Greedy colours of the clusters that exceed a warp: no two constraints of a
/// batch share an atom.
std::vector<std::vector<int>> color_rows(const std::vector<int2>& pair, const std::vector<int>& offset, int n_atoms)
{
    std::vector<std::vector<bool>> used;
    std::vector<std::vector<int>> batches;
    for (int c = 0; c + 1 < static_cast<int>(offset.size()); ++c)
    {
        if (offset[c + 1] - offset[c] <= molecular_limit)
            continue;
        if (used.empty())
            used.resize(n_atoms);
        for (int k = offset[c]; k < offset[c + 1]; ++k)
        {
            auto& a = used[pair[k].x];
            auto& b = used[pair[k].y];
            std::size_t color = 0;
            while ((color < a.size() && a[color]) || (color < b.size() && b[color]))
                ++color;
            if (color == batches.size())
                batches.emplace_back();
            batches[color].push_back(k);
            for (auto* mask : {&a, &b})
            {
                if (mask->size() <= color)
                    mask->resize(color + 1);
                (*mask)[color] = true;
            }
        }
    }
    return batches;
}

/// The LINCS coupling matrix over the constraints as CSR rows.
struct Coupling
{
    std::vector<std::vector<int>> incidence; ///< Constraints of each atom.
    std::vector<mixed_t> scale;              ///< 1/sqrt(1/m_i + 1/m_j).
    std::vector<int> row{0};
    std::vector<int> neighbor;
    std::vector<mixed_t> factor;
};

Coupling couple_rows(const std::vector<int2>& pair, const std::vector<mixed_t>& imi, const std::vector<mixed_t>& imj,
                     int n_atoms)
{
    Coupling out;
    auto& [incidence, scale, row, neighbor, factor] = out;
    incidence.resize(n_atoms);
    // Construct each CSR row directly from its two sorted incidence lists.
    // The map combines both contributions when two rules share both atoms.
    const int n = static_cast<int>(pair.size());
    scale.resize(n);
    for (int k = 0; k < n; ++k)
    {
        incidence[pair[k].x].push_back(k);
        incidence[pair[k].y].push_back(k);
        scale[k] = 1 / std::sqrt(imi[k] + imj[k]);
    }
    for (int k = 0; k < n; ++k)
    {
        std::map<int, mixed_t> coupling;
        for (int atom : {pair[k].x, pair[k].y})
        {
            const bool left = pair[k].x == atom;
            const mixed_t inv_mass = left ? imi[k] : imj[k];
            for (int m : incidence[atom])
            {
                if (k == m)
                    continue;
                const mixed_t sign = left == (pair[m].x == atom) ? -1 : 1;
                coupling[m] += sign * scale[k] * scale[m] * inv_mass;
            }
        }
        for (auto [m, value] : coupling)
        {
            neighbor.push_back(m);
            factor.push_back(value);
        }
        if (neighbor.size() > std::numeric_limits<int>::max())
            throw std::overflow_error("LINCS coupling exceeds CSR index range");
        row.push_back(static_cast<int>(neighbor.size()));
    }
    return out;
}

/// Blocks of a cooperative launch that fit on the device together, at most `requested`.
int resident_blocks(auto kernel, int requested)
{
    int device = 0;
    int sms = 0;
    int resident = 0;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, cuda::kDefaultBlock, 0));
    const int blocks = std::min(sms * resident, requested);
    if (!blocks)
        throw std::runtime_error("Constraint cooperative grid cannot reside on this device");
    return blocks;
}

/// Plan of the cooperative grid that projects components wider than a warp.
void plan_grid(Lincs& l, const Coupling& coupling, const std::vector<int>& offset)
{
    const auto& [incidence, scale, row, neighbor, factor] = coupling;
    const int n = static_cast<int>(scale.size());
    const int n_atoms = static_cast<int>(incidence.size());
    const int n_clusters = static_cast<int>(offset.size()) - 1;
    if (n > std::numeric_limits<int>::max() / 2)
        throw std::overflow_error("LINCS incidence exceeds CSR index range");
    std::vector<int> atoms;
    std::vector<int> start{0};
    std::vector<int> entries;
    std::vector<int> cluster(n);
    for (int i = 0; i < n_atoms; ++i)
    {
        if (incidence[i].empty())
            continue;
        atoms.push_back(i);
        entries.insert(entries.end(), incidence[i].begin(), incidence[i].end());
        start.push_back(static_cast<int>(entries.size()));
    }
    for (int id = 0; id < n_clusters; ++id)
        std::fill(cluster.begin() + offset[id], cluster.begin() + offset[id + 1], id);
    l.count = static_cast<int>(atoms.size());
    l.atoms = upload(atoms);
    l.start = upload(start);
    l.entries = upload(entries);
    l.cluster = upload(cluster);
    l.active = upload(std::vector<int>(n_clusters + 2));
    std::vector<Segment> components;
    std::vector<Segment> wide_atoms;
    auto split = [](std::vector<Segment>& segments, int owner, int begin, int end) {
        while (begin < end)
        {
            int stop = begin + std::min(end - begin, kDefaultBlock);
            segments.push_back({owner, begin, stop});
            begin = stop;
        }
    };
    for (int id = 0; id < n_clusters; ++id)
        split(components, id, offset[id], offset[id + 1]);
    for (int a = 0; a < l.count; ++a)
    {
        if (start[a + 1] - start[a] > 32)
            split(wide_atoms, a, start[a], start[a + 1]);
    }
    std::vector<int> wide_rows;
    std::vector<int> edge_row(neighbor.size());
    for (int k = 0; k < n; ++k)
    {
        if (row[k + 1] - row[k] > 32)
            wide_rows.push_back(k);
        std::fill(edge_row.begin() + row[k], edge_row.begin() + row[k + 1], k);
    }
    l.ncomponents = static_cast<int>(components.size());
    l.nwide_atoms = static_cast<int>(wide_atoms.size());
    l.nwide_rows = static_cast<int>(wide_rows.size());
    l.components = upload(components);
    l.edge_row = upload(edge_row);
    if (l.nwide_rows)
        l.wide_rows = upload(wide_rows);
    if (l.nwide_atoms)
    {
        l.wide_atoms = upload(wide_atoms);
        ATV_CUDA_CHECK(device_malloc(&l.impulse, l.count * sizeof(Direction)));
    }
    ATV_CUDA_CHECK(device_malloc(&l.residual, n * sizeof(mixed_t)));
    l.blocks = resident_blocks(
        project_grid, std::max({cuda::grid_size(n, cuda::kDefaultBlock), l.ncomponents, l.nwide_rows, l.nwide_atoms}));
}

} // namespace

DistanceConstraints::DistanceConstraints(double dt, double tolerance, int max_iter, bool velocity_projection)
    : velocity_projection_(velocity_projection), dt_(dt), tol_(tolerance), max_iter_(max_iter),
      state_(std::make_unique<State>())
{
    if (!std::isfinite(dt) || !(dt > 0.0))
        throw std::invalid_argument("cuda::md::DistanceConstraints: dt must be positive");
    if (!std::isfinite(tolerance) || !(tolerance > 0.0))
        throw std::invalid_argument("cuda::md::DistanceConstraints: tolerance must be positive");
    if (tolerance < precision_tolerance_floor())
    {
        throw std::invalid_argument("cuda::md::DistanceConstraints: tolerance is below the integration "
                                    "precision floor");
    }
    if (max_iter < 1)
        throw std::invalid_argument("cuda::md::DistanceConstraints: max_iter must be >= 1");
}

DistanceConstraints::~DistanceConstraints() = default;
DistanceConstraints::DistanceConstraints(DistanceConstraints&&) noexcept = default;
DistanceConstraints& DistanceConstraints::operator=(DistanceConstraints&&) noexcept = default;

void DistanceConstraints::set_timestep(double dt)
{
    if (!std::isfinite(dt) || dt <= 0.0)
    {
        throw std::invalid_argument("cuda::md::DistanceConstraints: timestep "
                                    "must be finite and positive");
    }
    dt_ = dt;
}

void DistanceConstraints::constrain_bond(int bond_type, double length)
{
    if (bond_type < 0 || !std::isfinite(length) || !(length > 0.0))
    {
        throw std::invalid_argument("cuda::md::DistanceConstraints: "
                                    "constrained length must be positive");
    }
    for (const auto& rule : bond_rules_)
    {
        if (rule.type == bond_type)
            throw std::invalid_argument("distance constraints: duplicate bond type rule");
    }
    bond_rules_.push_back({bond_type, length});
}

void DistanceConstraints::constrain_angle(int angle_type, double distance_13)
{
    if (angle_type < 0 || !std::isfinite(distance_13) || !(distance_13 > 0.0))
    {
        throw std::invalid_argument("cuda::md::DistanceConstraints: constrained 1-3 distance must be "
                                    "positive");
    }
    for (const auto& rule : angle_rules_)
    {
        if (rule.type == angle_type)
            throw std::invalid_argument("distance constraints: duplicate angle type rule");
    }
    angle_rules_.push_back({angle_type, distance_13});
}

BigInt DistanceConstraints::n_constraints(const cpu::Frame& frame) const
{
    if (!frame.has_bonded())
        return 0;
    const auto num_bond = frame.span(kAtom_num_bond);
    const auto bond_type = frame.span(kAtom_bond_type);
    const auto num_angle = frame.span(kAtom_num_angle);
    const auto angle_type = frame.span(kAtom_angle_type);
    BigInt n = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        for (int m = 0; m < num_bond[i]; ++m)
        {
            for (const Rule& r : bond_rules_)
                n += static_cast<BigInt>(bond_type(i, m) == r.type);
        }
        for (int m = 0; m < num_angle[i]; ++m)
        {
            for (const Rule& r : angle_rules_)
                n += static_cast<BigInt>(angle_type(i, m) == r.type);
        }
    }
    return n;
}

void DistanceConstraints::count_constraints_by_type(const cpu::Frame& frame, std::vector<BigInt>& by_type) const
{
    if (!frame.has_bonded())
        return;
    const auto num_bond = frame.span(kAtom_num_bond);
    const auto bond_type = frame.span(kAtom_bond_type);
    const auto num_angle = frame.span(kAtom_num_angle);
    const auto angle_type = frame.span(kAtom_angle_type);
    const auto type = frame.span(kAtom_type);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        BigInt n = 0;
        for (int m = 0; m < num_bond[i]; ++m)
        {
            for (const Rule& r : bond_rules_)
                n += static_cast<BigInt>(bond_type(i, m) == r.type);
        }
        for (int m = 0; m < num_angle[i]; ++m)
        {
            for (const Rule& r : angle_rules_)
                n += static_cast<BigInt>(angle_type(i, m) == r.type);
        }
        if (n > 0)
            cpu::tally_constraints(by_type, static_cast<int>(type[i]), n);
    }
}

void DistanceConstraints::build(const BuildContext& ctx)
{
    const cuda::Frame& f = ctx.frame;
    if (f.n_ghost() != 0 || f.n_local() != f.n_atoms())
    {
        throw std::runtime_error("cuda::md::DistanceConstraints: single-GPU "
                                 "frames only (no halo rows)");
    }
    const auto mass = download(f.atoms.mass, f.n_atoms());
    const auto table = constraint_rows(f, bond_rules_, angle_rules_);
    const int n_atoms = f.n_atoms();
    std::vector<int> offset;
    const auto cluster_of = cluster_rows(table, n_atoms, offset);
    const int n_clusters = static_cast<int>(offset.size()) - 1;
    std::vector<int> fill(offset.begin(), offset.end() - 1);
    std::vector<int2> pair(table.size());
    std::vector<mixed_t> d2(table.size());
    std::vector<mixed_t> imi(table.size());
    std::vector<mixed_t> imj(table.size());
    for (std::size_t k = 0; k < table.size(); ++k)
    {
        const auto q = static_cast<std::size_t>(fill[static_cast<std::size_t>(cluster_of[k])]++);
        const Row& r = table[k];
        const double mi = mass[static_cast<std::size_t>(r.i)];
        const double mj = mass[static_cast<std::size_t>(r.j)];
        if (!(mi > 0.0) || !(mj > 0.0))
        {
            throw std::runtime_error("cuda::md::DistanceConstraints: a "
                                     "constrained atom has no positive mass");
        }
        pair[q] = {r.i, r.j};
        d2[q] = static_cast<mixed_t>(r.distance * r.distance);
        imi[q] = static_cast<mixed_t>(1.0 / mi);
        imj[q] = static_cast<mixed_t>(1.0 / mj);
    }

    auto& md = ctx.runtime.md;
    std::vector<bool> endpoints;
    if (velocity_projection_ && !expansion_order_)
    {
        endpoints.resize(n_atoms);
        for (const auto& r : table)
            endpoints[r.i] = endpoints[r.j] = true;
        for (auto* other = md.rattle; other; other = other->next_shake_)
        {
            if (other == this)
                continue;
            for (const auto& r : table)
            {
                for (int i : {r.i, r.j})
                {
                    if (other->state_->endpoints[i])
                    {
                        throw std::invalid_argument("FixRattle observers share atom tag " +
                                                    std::to_string(download(f.atoms.tag + i, 1)[0]) +
                                                    ". Register all connected rules on one "
                                                    "FixRattle.");
                    }
                }
            }
        }
    }
    destroy({ctx.runtime, ctx.frame});
    state_->endpoints = std::move(endpoints);
    state_->n_atoms = f.n_atoms();
    state_->n_constraints = static_cast<int>(table.size());
    state_->n_clusters = n_clusters;
    state_->offset = upload(offset);
    state_->pair = upload(pair);
    state_->d2 = upload(d2);
    state_->imi = upload(imi);
    state_->imj = upload(imj);
    state_->ref = upload(std::vector<mixed_t>(3 * table.size(), static_cast<mixed_t>(0)));
    state_->lambda = upload(std::vector<mixed_t>(table.size(), static_cast<mixed_t>(0)));
    state_->acceleration = upload(std::vector<mixed_t>(3 * f.n_atoms(), static_cast<mixed_t>(0)));
    if (!expansion_order_)
    {
        if (velocity_projection_)
        {
            const auto batches = color_rows(pair, offset, n_atoms);
            if (!batches.empty())
            {
                std::vector<int> start{0};
                std::vector<int> rows;
                int width = 0;
                for (const auto& batch : batches)
                {
                    rows.insert(rows.end(), batch.begin(), batch.end());
                    start.push_back(static_cast<int>(rows.size()));
                    width = std::max(width, static_cast<int>(batch.size()));
                }
                auto& colors = state_->colors;
                colors.blocks = resident_blocks(colored_project, cuda::grid_size(width, cuda::kDefaultBlock));
                colors.count = static_cast<int>(batches.size());
                colors.size = static_cast<int>(rows.size());
                colors.rows = upload(rows);
                colors.start = upload(start);
                colors.changed = upload(std::vector<int>(1));
            }
        }
        if (velocity_projection_ && md.setup_only)
        {
            // Snapshot the input geometry. Repair it before neighbor construction
            // without turning the initial displacement into a drift impulse.
            for (auto phase :
                 {ATV::md::Phase::initial_integrate, ATV::md::Phase::post_integrate, ATV::md::Phase::final_integrate})
                project_({ctx.runtime, ctx.frame, slot_of(phase), 0}, 0.);
        }
        auto& head = velocity_projection_ ? md.rattle : md.shake;
        *ShakeChain::find(head, this) = this;
        return;
    }

    const Coupling coupling = couple_rows(pair, imi, imj, n_atoms);
    const int n = state_->n_constraints;
    auto& l = state_->lincs;
    // Keep only bounded molecular groups on the fused thread path.
    if (std::ranges::adjacent_find(offset, [](int a, int b) { return b - a > molecular_limit; }) != offset.end())
    {
        plan_grid(l, coupling, offset);
#ifndef ATV_GPU_HIP
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&state_->side, cudaStreamNonBlocking));
#endif
    }
    l.row = upload(coupling.row);
    l.s = upload(coupling.scale);
    l.edges = coupling.neighbor.size();
    if (l.edges)
    {
        l.neighbor = upload(coupling.neighbor);
        l.factor = upload(coupling.factor);
        ATV_CUDA_CHECK(device_malloc(&l.coef, l.edges * sizeof(mixed_t)));
    }
    ATV_CUDA_CHECK(device_malloc(&l.direction, n * sizeof(Direction)));
    ATV_CUDA_CHECK(device_malloc(&l.rhs, 3 * table.size() * sizeof(mixed_t)));
    l.tmp = l.rhs + n;
    l.solution = l.tmp + n;
}

void DistanceConstraints::State::project(const LaunchContext& ctx, Projection stage, int order, int limit, mixed_t tol,
                                         double scale) const
{
    auto& f = ctx.frame;
    const auto& a = f.atoms;
    GridProjection args{{a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr},
                        a.vx,
                        a.vy,
                        a.vz,
                        pair,
                        d2,
                        imi,
                        imj,
                        ref,
                        lambda,
                        acceleration,
                        a.fx,
                        a.fy,
                        a.fz,
                        lincs,
                        n_constraints,
                        n_clusters,
                        order,
                        limit,
                        tol,
                        scale,
                        ctx.runtime.host_box,
                        f.force_fault,
                        stage};
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    if (colors.blocks)
    {
        auto plan = colors;
        void* params[] = {&args, &plan};
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(colored_project), colors.blocks,
                                                  kDefaultBlock, params, 0, stream));
#else
        ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(colored_project, colors.blocks, kDefaultBlock, params, 0, stream));
#endif
        return;
    }
    auto enqueue = [&](cudaStream_t target, LoopHandle handle, bool captured, bool first) {
        void* params[] = {&args, &handle, &captured, &first};
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(project_grid), lincs.blocks, kDefaultBlock,
                                                  params, 0, target));
#else
        ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(project_grid, lincs.blocks, kDefaultBlock, params, 0, target));
#endif
    };
#ifndef ATV_GPU_HIP
    if (graph_capture::active(stream))
    {
        graph_capture::splice_conditional(
            stream, side, cudaGraphCondTypeWhile, [&](LoopHandle handle) { enqueue(stream, handle, true, true); },
            [&](cudaStream_t body, LoopHandle handle) { enqueue(body, handle, true, false); });
        return;
    }
#endif
    enqueue(stream, {}, false, true);
}

void DistanceConstraints::launch(const LaunchContext& ctx)
{
    if (!velocity_projection_)
    {
        if (ctx.at(ATV::md::Phase::initial_integrate))
        {
            solve_shake_(ctx, Velocity::Full);
        }
        else if (ctx.at(ATV::md::Phase::post_force))
        {
            solve_shake_(ctx, Velocity::Half);
        }
        return;
    }
    project_(ctx, 1. / dt_);
}

void DistanceConstraints::project_(const LaunchContext& ctx, double inv_dt)
{
    const State& s = *state_;
    if (s.n_clusters == 0)
        return;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    const auto& a = f.atoms;
    const Positions pos{a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr};
    const int block = cuda::kDefaultBlock;
    if (s.colors.blocks)
    {
        if (ctx.at(ATV::md::Phase::post_integrate))
        {
            s.project(ctx, Projection::Position, 0, max_iter_, tol_, inv_dt);
        }
        else if (ctx.at(ATV::md::Phase::final_integrate))
        {
            s.project(ctx, Projection::Velocity, 0, max_iter_, tol_, 1.);
        }
    }
    if (ctx.at(ATV::md::Phase::initial_integrate))
    {
        rattle_snapshot<<<cuda::grid_size(s.n_constraints, block), block, 0, stream>>>(
            pos, s.pair, s.ref, s.lambda, s.n_constraints, ctx.runtime.host_box, f.force_fault);
    }
    else if (s.lincs.blocks && ctx.at(ATV::md::Phase::post_integrate))
    {
        s.project(ctx, Projection::Position, expansion_order_, max_iter_, tol_, 1. / dt_);
    }
    else if (s.lincs.blocks && ctx.at(ATV::md::Phase::final_integrate))
    {
        s.project(ctx, Projection::Velocity, expansion_order_, max_iter_, tol_, 1.);
    }
    else if (expansion_order_ && ctx.at(ATV::md::Phase::post_integrate))
    {
        lincs_project<true><<<cuda::grid_size(s.n_clusters, block), block, 0, stream>>>(
            pos, a.vx, a.vy, a.vz, s.offset, s.pair, s.d2, s.imi, s.imj, s.ref, s.lambda, s.n_clusters, s.lincs,
            expansion_order_, static_cast<mixed_t>(1.0 / dt_), static_cast<mixed_t>(tol_), max_iter_,
            ctx.runtime.host_box, f.force_fault);
    }
    else if (expansion_order_ && ctx.at(ATV::md::Phase::final_integrate))
    {
        lincs_project<false><<<cuda::grid_size(s.n_clusters, block), block, 0, stream>>>(
            pos, a.vx, a.vy, a.vz, s.offset, s.pair, s.d2, s.imi, s.imj, s.ref, s.lambda, s.n_clusters, s.lincs,
            expansion_order_, static_cast<mixed_t>(1), static_cast<mixed_t>(tol_), max_iter_, ctx.runtime.host_box,
            f.force_fault);
    }
    else if (ctx.at(ATV::md::Phase::post_integrate))
    {
        rattle_project<true><<<cuda::grid_size(s.n_clusters, block), block, 0, stream>>>(
            pos, a.vx, a.vy, a.vz, s.offset, s.pair, s.d2, s.imi, s.imj, s.ref, s.n_clusters,
            static_cast<mixed_t>(inv_dt), static_cast<mixed_t>(tol_), max_iter_, ctx.runtime.host_box, f.force_fault,
            s.lambda);
    }
    else if (ctx.at(ATV::md::Phase::post_force) && ctx.stress_requested)
    {
        constraint_virial<<<cuda::grid_size(s.n_constraints, block), block, 0, stream>>>(
            s.lambda, s.ref, s.n_constraints, 2.0 / (dt_ * dt_ * ctx.runtime.units.velocity_impulse.scale()),
            f.scalars->stress, f.force_fault);
    }
    else if (ctx.at(ATV::md::Phase::final_integrate))
    {
        rattle_project<false><<<cuda::grid_size(s.n_clusters, block), block, 0, stream>>>(
            pos, a.vx, a.vy, a.vz, s.offset, s.pair, s.d2, s.imi, s.imj, nullptr, s.n_clusters, static_cast<mixed_t>(1),
            static_cast<mixed_t>(tol_), max_iter_, ctx.runtime.host_box, f.force_fault, nullptr);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DistanceConstraints::solve_shake_(const LaunchContext& ctx, const Prediction& prediction)
{
    const auto* velocity = std::get_if<Velocity>(&prediction);
    const auto& s = *state_;
    if (!s.n_constraints)
        return;
    auto& f = ctx.frame;
    const auto& a = f.atoms;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int block = cuda::kDefaultBlock;
    const Positions pos{a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr};
    const double dtfsq =
        (velocity && *velocity == Velocity::Half ? 1.0 : 0.5) * dt_ * dt_ * ctx.runtime.units.velocity_impulse.scale();
    rattle_snapshot<<<cuda::grid_size(s.n_constraints, block), block, 0, stream>>>(
        pos, s.pair, s.ref, s.lambda, s.n_constraints, ctx.runtime.host_box, f.force_fault);
    const bool drift = ctx.at(ATV::md::Phase::initial_integrate);
    shake_predict_forces<<<cuda::grid_size(s.n_clusters, block), block, 0, stream>>>(
        pos, s.offset, s.pair, s.d2, s.imi, s.imj, s.ref, s.lambda, s.acceleration, a.fx, a.fy, a.fz, a.vx, a.vy, a.vz,
        drift, s.n_clusters, dt_, dtfsq, tol_, max_iter_, ctx.runtime.host_box, f.force_fault,
        velocity ? nullptr : std::get<const internal::NhDrift*>(prediction));
    if (drift)
    {
        ATV_CUDA_CHECK(cudaGetLastError());
        return;
    }
    add_shake_forces<<<cuda::grid_size(s.n_constraints, block), block, 0, stream>>>(
        s.pair, s.ref, s.lambda, s.n_constraints, dtfsq, a.fx, a.fy, a.fz, f.force_fault);
    if (ctx.stress_requested)
    {
        constraint_virial<<<cuda::grid_size(s.n_constraints, block), block, 0, stream>>>(
            s.lambda, s.ref, s.n_constraints, 1.0 / dtfsq, f.scalars->stress, f.force_fault);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DistanceConstraints::initialize_forces(const LaunchContext& ctx)
{
    if (!ctx.at(ATV::md::Phase::post_force))
        return;
    if (!velocity_projection_)
    {
        solve_shake_(ctx, Velocity::Full);
        return;
    }
    if (!ctx.stress_requested)
        return;
    const auto& s = *state_;
    if (!s.n_constraints)
        return;
    auto& f = ctx.frame;
    const auto& a = f.atoms;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int block = cuda::kDefaultBlock;
    const Positions pos{a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr};
    rattle_snapshot<<<cuda::grid_size(s.n_constraints, block), block, 0, stream>>>(
        pos, s.pair, s.ref, s.lambda, s.n_constraints, ctx.runtime.host_box, f.force_fault);
    if (s.lincs.blocks || s.colors.blocks)
    {
        s.project(ctx, Projection::Reaction, expansion_order_, max_iter_, tol_,
                  ctx.runtime.units.velocity_impulse.scale());
    }
    if (!s.lincs.blocks)
    {
        initial_reactions<<<cuda::grid_size(s.n_clusters, block), block, 0, stream>>>(
            s.offset, s.pair, s.imi, s.imj, s.ref, s.lambda, s.acceleration, a.fx, a.fy, a.fz, a.vx, a.vy, a.vz,
            s.n_clusters, ctx.runtime.units.velocity_impulse.scale(), tol_, max_iter_, f.force_fault);
    }
    constraint_virial<<<cuda::grid_size(s.n_constraints, block), block, 0, stream>>>(
        s.lambda, s.ref, s.n_constraints, 1.0, f.scalars->stress, f.force_fault);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DistanceConstraints::destroy(const DestroyContext& ctx)
{
    auto& md = ctx.runtime.md;
    ShakeChain::unlink(velocity_projection_ ? md.rattle : md.shake, this);
    cudaFree(state_->colors.start);
    cudaFree(state_->colors.rows);
    cudaFree(state_->colors.changed);
    cudaFree(state_->offset);
    cudaFree(state_->pair);
    cudaFree(state_->d2);
    cudaFree(state_->imi);
    cudaFree(state_->imj);
    cudaFree(state_->ref);
    cudaFree(state_->lambda);
    cudaFree(state_->acceleration);
    const auto& l = state_->lincs;
    cudaFree(l.atoms);
    cudaFree(l.start);
    cudaFree(l.entries);
    cudaFree(l.cluster);
    cudaFree(l.active);
    cudaFree(l.components);
    cudaFree(l.wide_atoms);
    cudaFree(l.wide_rows);
    cudaFree(l.edge_row);
    cudaFree(l.residual);
    cudaFree(l.impulse);
    if (state_->side)
        cudaStreamDestroy(state_->side);
    cudaFree(l.row);
    cudaFree(l.neighbor);
    cudaFree(l.factor);
    cudaFree(l.coef);
    cudaFree(l.s);
    cudaFree(l.direction);
    cudaFree(l.rhs);
    *state_ = {};
}

std::size_t DistanceConstraints::memory_bytes() const
{
    const auto& l = state_->lincs;
    const std::size_t n = state_->n_constraints;
    const std::size_t extra = l.row ? (n + 1) * sizeof(int) + l.edges * (sizeof(int) + 2 * sizeof(mixed_t)) +
                                          n * (sizeof(Direction) + 4 * sizeof(mixed_t))
                                    : 0;
    const auto& colors = state_->colors;
    return extra + (colors.blocks ? (static_cast<std::size_t>(colors.size) + colors.count + 2) * sizeof(int) : 0) +
           (l.blocks ? (3 * n + 2 * l.count + state_->n_clusters + 3 + l.edges + l.nwide_rows) * sizeof(int) +
                           (l.ncomponents + l.nwide_atoms) * sizeof(Segment) + n * sizeof(mixed_t) +
                           (l.impulse ? l.count * sizeof(Direction) : 0)
                     : 0) +
           static_cast<std::size_t>(state_->n_clusters + 1) * sizeof(int) +
           static_cast<std::size_t>(state_->n_constraints) * (sizeof(int2) + 7 * sizeof(mixed_t)) +
           static_cast<std::size_t>(3 * state_->n_atoms) * sizeof(mixed_t);
}

int DistanceConstraints::n_clusters() const { return state_->n_clusters; }

} // namespace ATV::cuda::md
