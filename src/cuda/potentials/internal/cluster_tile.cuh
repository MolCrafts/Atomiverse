/// @file cuda/potentials/internal/cluster_tile.cuh
/// @brief The CUDA cluster-tile pair engine: one templated packed-J tile
///        kernel over a `cuda::tile` term (`cuda/potentials/pair_kernel.cuh`),
///        shared by every short-range pair style.
///
/// J atoms are packed, a warp exchanges its data by rotation, and a cluster
/// whose extent allows it uses a single periodic copy.
///
/// Per neighbor rebuild (a hook inside the list's rebuild body): a search of
/// the sorted clusters (`search_tiles`) writes tiles of one 32-atom I cluster
/// and 32 sorted J slots, and the term's static per-atom parameters are
/// gathered into slot order. A J atom with few partners in the I cluster can
/// leave the tiles: its pairs go to a list, which a second kernel evaluates.
/// A measurement at the start of an MD run decides how few pays
/// (`choose_sparse_limit_`). Per step the tile kernel reads
/// the list's live slot positions and cluster images (published by its skin
/// gate), so a style does no per-step gather of its own. A warp owns one
/// tile; each pair is evaluated once and its force goes to both atoms
/// (Newton's third law through warp shuffles and deferred fixed-point
/// atomics). Energy and virial go to per-chunk partials that a separate
/// reduction folds into the frame, after any sparse correction pass the
/// style writes into the extra partial slots.
///
/// nvcc only; include from the style's translation unit.
#pragma once

#include "../../neighbor/rebuild_gate.cuh"
#include "atomiverse/cuda/device/allocation.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/std/array.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "../../neighbor/cluster_bounds.cuh"
#include "../../neighbor/nlist_data.cuh"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/curvature_protocol.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "packed_tiles.cuh"

namespace ATV::cuda::internal
{
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): every file that includes it compiles its own kernels.
namespace
{

// 128 threads x 4 resident blocks: 256/2, 128/3 and 128/6 measured no
// better on GH200 (256/2 is 7% slower in double at 49,680 atoms).
using md::nlist::kClusterSize;
using md::nlist::load_site;

constexpr int kTileBlock = 128;
constexpr int kTileMinBlocks = 4;
using ForceBox = BoxGeometry<force_t>;

__device__ __forceinline__ void wrap_to(force_t& x, force_t& y, force_t& z, const ClusterImage& image,
                                        const ForceBox& box)
{
    x -= box.cell[0] * nearbyint((x - image.center[0]) * box.inv_l[0]);
    y -= box.cell[4] * nearbyint((y - image.center[1]) * box.inv_l[1]);
    z -= box.cell[8] * nearbyint((z - image.center[2]) * box.inv_l[2]);
}

template <class Term>
__global__ void gather_tile_params(Term term, const int* __restrict__ index, int slots,
                                   typename Term::Param* __restrict__ out ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= slots)
        return;
    const int i = index[s];
    out[s] = i >= 0 ? term.param(i) : typename Term::Param{};
}

template <class Term>
inline constexpr bool soft_term = requires(Term term) { term.law.lambda; };

// Each producer writes a disjoint partial; a separate reduction avoids
// serializing every force block on one system energy/stress address. The caller
// supplies its block size to CUB.
template <bool Virial, int BlockSize, bool Derivative = false>
__device__ void tally(acc_t e, const acc_t* v, acc_t* partial, int partial_stride, int slot, acc_t derivative = 0)
{
    constexpr int base = Virial ? 7 : 1;
    constexpr int components = base + static_cast<int>(Derivative);
    using Values = ::cuda::std::array<acc_t, components>;
    using Reduce = cub::BlockReduce<Values, BlockSize>;
    __shared__ typename Reduce::TempStorage reduction;
    Values values{};
    values[0] = e;
    if constexpr (Derivative)
        values[base] = derivative;
    if constexpr (Virial)
    {
        for (int d = 0; d < 6; ++d)
            values[d + 1] = v[d];
    }
    const auto out = Reduce(reduction).Reduce(values, SumComponents<acc_t, components>{});
    if (threadIdx.x == 0)
    {
        partial[slot] = out[0];
        if constexpr (Derivative)
            partial[static_cast<std::size_t>(7) * partial_stride + slot] = out[base];
        if constexpr (Virial)
        {
            for (int d = 0; d < 6; ++d)
                partial[static_cast<std::size_t>(d + 1) * partial_stride + slot] = out[d + 1];
        }
    }
}

// Tile partials occupy [0, live chunks) of a reserve of `tile_slots`; the
// style's extra partials follow the reserve. Logical index i enumerates the
// live tile chunks, then the extras, so each block sums the same partials in
// the same order as a contiguous layout would.
template <bool Energy, bool Virial, bool Derivative>
__global__ void reduce_partials(const acc_t* partial, const int* tile_count, int tile_slots, int extra_slots,
                                int stride, EnergyTerm energy, acc_t* stress, acc_t* derivative,
                                const int* enabled = nullptr)
{
    if (enabled && !*enabled)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int chunks =
        (*tile_count + warp::subgroups_per_block(kTileBlock) - 1) / warp::subgroups_per_block(kTileBlock);
    constexpr int base = Virial ? 7 : 1;
    constexpr int components = base + static_cast<int>(Derivative);
    using Values = ::cuda::std::array<acc_t, components>;
    using Reduce = cub::BlockReduce<Values, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage reduction;
    Values values{};
    if (i < chunks + extra_slots)
    {
        const int slot = i < chunks ? i : tile_slots + (i - chunks);
        for (int d = 0; d < base; ++d)
            values[d] = partial[static_cast<std::size_t>(d) * stride + slot];
        if constexpr (Derivative)
            values[base] = partial[static_cast<std::size_t>(7) * stride + slot];
    }
    const auto reduced = Reduce(reduction).Reduce(values, SumComponents<acc_t, components>{});
    if (threadIdx.x == 0)
    {
        if constexpr (Energy)
            energy.add(reduced[0]);
        if constexpr (Derivative)
            atomicAdd(derivative, reduced[base]);
        if constexpr (Virial)
        {
            for (int d = 0; d < 6; ++d)
                atomicAdd(stress + d, reduced[d + 1]);
        }
    }
}

// Whether the term can hand an atom pair at r = 0 to its own check.
template <class Term>
inline constexpr bool checks_overlap = requires(Term t, typename Term::Param p) { t.singular_at_zero(p, p); };

// Energy, soft derivative and virial of the pairs one thread evaluated.
struct PairTally
{
    acc_t e = 0;
    acc_t derivative = 0;
    acc_t v[6] = {};
};

// The force on j from one pair inside the cutoff, and its energy and virial.
template <class Term, bool Energy, bool Virial, class Site>
__device__ __forceinline__ void evaluate_pair(const Term& term, const Site& a, const Site& b, int ai, int aj,
                                              force_t dx, force_t dy, force_t dz, force_t r2, int n_owned,
                                              ForceFault* fault, force_t (&force)[3], PairTally& out)
{
    // Virtual sites keep the physical neighbor guard but
    // use their own separation for both force and virial.
    if constexpr (requires { term.displace(a, b, dx, dy, dz); })
    {
        term.displace(a, b, dx, dy, dz);
        r2 = dx * dx + dy * dy + dz * dz;
    }
    const auto c = [&] {
        if constexpr (checks_overlap<Term>)
        {
            if (r2 == 0 && term.singular_at_zero(a, b))
            {
                raise_force_fault(fault, ForceFault::kSoftOverlap, ai);
                return decltype(term.pair(r2, a, b)){};
            }
        }
        if constexpr (requires { term.pair(r2, a, b, dx, dy, dz); })
        {
            return term.pair(r2, a, b, dx, dy, dz);
        }
        else
        {
            return term.pair(r2, a, b);
        }
    }();
    const force_t fr = c.fpair;
    force[0] = fr * dx;
    force[1] = fr * dy;
    force[2] = fr * dz;
    if constexpr (Energy || Virial || soft_term<Term>)
    {
        const acc_t w = static_cast<acc_t>(0.5) *
                        static_cast<acc_t>(static_cast<int>(ai < n_owned) + static_cast<int>(aj < n_owned));
        if constexpr (Energy)
            out.e += w * acc_t(c.energy);
        if constexpr (soft_term<Term>)
            out.derivative += w * acc_t(c.derivative);
        if constexpr (Virial)
        {
            force_t fv = fr;
            if constexpr (requires { c.fvirial; })
                fv = c.fvirial;
            out.v[0] += w * static_cast<acc_t>(fv * dx * dx);
            out.v[1] += w * static_cast<acc_t>(fv * dy * dy);
            out.v[2] += w * static_cast<acc_t>(fv * dz * dz);
            out.v[3] += w * static_cast<acc_t>(fv * dx * dy);
            out.v[4] += w * static_cast<acc_t>(fv * dx * dz);
            out.v[5] += w * static_cast<acc_t>(fv * dy * dz);
        }
    }
}

// Whether the term has the force-only form for a loop over all lanes: what
// it needs of the I atom is prepared once, and an inactive lane gets zero.
template <class Term>
inline constexpr bool rotates =
    requires(Term t, typename Term::Param p) { t.masked_force(force_t{}, t.home(p), p, true); };

template <class Param>
__device__ __forceinline__ Param load_param(const Param* at)
{
    if constexpr (sizeof(Param) == sizeof(int2))
    {
        // One load instead of one for each member.
        const int2 word = __ldg(reinterpret_cast<const int2*>(at));
        Param out;
        memcpy(&out, &word, sizeof(out));
        return out;
    }
    else
    {
        return *at;
    }
}

// The per-step state of an atom, for terms whose parameters follow it.
template <class Term, class Param>
__device__ __forceinline__ auto live_site(const Term& term, Param id, int row)
{
    if constexpr (requires { term.live(id, row); })
    {
        return term.live(id, row);
    }
    else
    {
        return id;
    }
}

// A warp owns one I cluster and 32 packed J atoms; the packed masks hold
// each pair of atoms once. Pair math runs in force_t, energy and
// virial accumulate in acc_t per interaction, and each lane adds its I and J
// forces to the fixed-point columns once per tile. Rows at or past
// the owned count (multi-GPU halo ghosts; `Frame::row_counts` when the
// driver decides it on the device) take no force and half the energy and
// virial of a pair with an owned partner: the ghost's owner counts the other
// half. Each call owns fresh accumulators and checks all its atomics.
template <class Term, bool Ortho, bool Energy, bool Virial, bool OpenZ, bool Stride>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the hot loop shares its registers over all stages.
__device__ __forceinline__ void tile_chunk(Term term, const ClusterSite* __restrict__ sites, const pos_t* open_z,
                                           const typename Term::Param* __restrict__ params,
                                           const int* __restrict__ packed_ci, const int* __restrict__ packed_j,
                                           const std::uint32_t* __restrict__ masks, int chunk, int num_pairs,
                                           const ForceBox& box, const ClusterImage* __restrict__ images, force_t cut2,
                                           int n_owned, fixed_t* fx, fixed_t* fy, fixed_t* fz, ForceFault* fault,
                                           acc_t* partial, int partial_stride)
{
    using Param = Term::Param;
    constexpr int warps = warp::subgroups_per_block(kTileBlock);
    const int lane = threadIdx.x % kClusterSize;
    const int p = chunk * warps + threadIdx.x / kClusterSize;
    PairTally sum;
    DeferredForceAdds<6> adds;
    if (p < num_pairs)
    {
        const int ci = packed_ci[p];
        const int si = ci * kClusterSize + lane;
        const std::size_t slot = static_cast<std::size_t>(p) * kClusterSize + lane;
        const int sj = packed_j[slot];
        const ClusterSite home = load_site(sites + si);
        const ClusterSite away = sj >= 0 ? load_site(sites + sj) : ClusterSite{0, 0, 0, -1};
        const int ai = home.row;
        const int bj = away.row;
        force_t ax = home.x;
        force_t ay = home.y;
        force_t az = home.z;
        force_t bx = away.x;
        force_t by = away.y;
        force_t bz = away.z;
        const Param pa = load_param(params + si);
        const Param pb = sj >= 0 ? load_param(params + sj) : Param{};
        const auto a = live_site(term, pa, ai);
        const auto b = live_site(term, pb, bj);
        if constexpr (OpenZ)
        {
            // Open coordinates follow Frame rows, not sorted cluster slots.
            if (ai >= 0)
                az = open_z[ai];
            if (bj >= 0)
                bz = open_z[bj];
        }
        const unsigned mask = masks[slot];
        force_t fi[3] = {};
        force_t fj[3] = {};
        if (warp::any(mask != 0))
        {
            bool single_copy = false;
            if constexpr (Ortho)
            {
                const ClusterImage image = images[ci];
                // The slab needs the original z even in a compact cluster.
                single_copy = !OpenZ && image.single;
                if (single_copy)
                {
                    wrap_to(ax, ay, az, image, box);
                    if (bj >= 0)
                        wrap_to(bx, by, bz, image, box);
                }
            }
            // Only the alternate force schedule can opt in. The image
            // predicate is warp-uniform and refreshed on every step.
            constexpr bool rotate = Stride && Ortho && !OpenZ && rotates<Term>;
            if constexpr (rotate)
            {
                if (single_copy)
                {
                    const unsigned live = warp::ballot(bj >= 0);
                    const unsigned bits = ai >= 0 ? mask & live : 0;
                    // The J atoms and the forces on them move on by one lane
                    // in each step, so the atom of lane (lane + s) arrives in
                    // step s and is back home after the last. Bit s of the
                    // rotated mask selects it. Mask both shift counts,
                    // including lane zero.
                    unsigned order = (bits >> lane) | (bits << ((-lane) & (kClusterSize - 1)));
                    const int next = (lane + 1) & (kClusterSize - 1);
                    const auto i_side = term.home(a);
                    auto pj = b;
                    // The packed masks hold no padding and no atom with
                    // itself. Padding slots hold a finite coordinate:
                    // the zero force of an inactive lane stays zero.
                    for (int step = 0; step < kClusterSize; ++step)
                    {
                        const force_t dx = bx - ax;
                        const force_t dy = by - ay;
                        const force_t dz = bz - az;
                        const force_t r2 = dx * dx + dy * dy + dz * dz;
                        const bool active = (order & 1U) && r2 > 0 && r2 < cut2;
                        order >>= 1;
                        const force_t fr = term.masked_force(r2, i_side, pj, active);
                        const force_t contribution[3] = {fr * dx, fr * dy, fr * dz};
                        for (int d = 0; d < 3; ++d)
                        {
                            fi[d] -= contribution[d];
                            fj[d] = warp::shuffle_converged(fj[d] + contribution[d], next);
                        }
                        bx = warp::shuffle_converged(bx, next);
                        by = warp::shuffle_converged(by, next);
                        bz = warp::shuffle_converged(bz, next);
                        pj = Term::shfl(pj, next);
                    }
                }
            }
            if (!rotate || !single_copy)
            {
                for (int step = 0; step < kClusterSize; ++step)
                {
                    const int jlane = (lane + step) & (kClusterSize - 1);
                    const int aj = warp::shuffle_converged(bj, jlane);
                    force_t dx = warp::shuffle_converged(bx, jlane) - ax;
                    force_t dy = warp::shuffle_converged(by, jlane) - ay;
                    force_t dz = warp::shuffle_converged(bz, jlane) - az;
                    const auto pj = Term::shfl(b, jlane);
                    if constexpr (Ortho)
                    {
                        if (!single_copy)
                        {
                            dx -= box.cell[0] * nearbyint(dx * box.inv_l[0]);
                            dy -= box.cell[4] * nearbyint(dy * box.inv_l[1]);
                            if constexpr (!OpenZ)
                                dz -= box.cell[8] * nearbyint(dz * box.inv_l[2]);
                        }
                    }
                    else
                    {
                        box.min_image(dx, dy, dz);
                    }
                    const force_t r2 = dx * dx + dy * dy + dz * dz;
                    force_t contribution[3] = {};
                    if (ai >= 0 && aj >= 0 && ai != aj && (mask & warp::lane_bit(jlane)) &&
                        (r2 > 0 || checks_overlap<Term>) && r2 < cut2)
                    {
                        evaluate_pair<Term, Energy, Virial>(term, a, pj, ai, aj, dx, dy, dz, r2, n_owned, fault,
                                                            contribution, sum);
                        for (int d = 0; d < 3; ++d)
                            fi[d] -= contribution[d];
                    }
                    // Send each contribution back to its original j lane. Tail
                    // lanes and excluded pairs still reach every shuffle.
                    const int source = (lane - step) & (kClusterSize - 1);
                    for (int d = 0; d < 3; ++d)
                        fj[d] += warp::shuffle_converged(contribution[d], source);
                }
            }
        }
        // Issue the six atomics now; their wraparound check runs after the
        // energy/virial reduction below.
        fixed_t* const columns[3] = {fx, fy, fz};
        const int row_i = ai < n_owned ? ai : -1;
        const int row_j = bj < n_owned ? bj : -1;
#pragma unroll
        for (int d = 0; d < 3; ++d)
        {
            adds.add(d, columns[d], row_i, fi[d], fault);
            adds.add(3 + d, columns[d], row_j, fj[d], fault);
        }
    }
    if constexpr (Energy || Virial || soft_term<Term>)
        tally<Virial, kTileBlock, soft_term<Term>>(sum.e, sum.v, partial, partial_stride, chunk, sum.derivative);
    adds.check(fault);
}

// The reserve grid covers every possible chunk in one pass. A smaller
// grid strides to the live device count, including after a list rebuild.
template <class Term, bool Ortho, bool Energy, bool Virial, bool OpenZ, bool Stride>
__global__ __launch_bounds__(kTileBlock, kTileMinBlocks) void cluster_tile(
    Term term, const ClusterSite* __restrict__ sites, const pos_t* open_z,
    const typename Term::Param* __restrict__ params, const int* __restrict__ packed_ci,
    const int* __restrict__ packed_j, const std::uint32_t* __restrict__ masks, const int* __restrict__ tile_count,
    const ForceBox* __restrict__ cell, const ClusterImage* __restrict__ images, force_t cut2, int owned_rows,
    const int* __restrict__ row_counts, fixed_t* fx, fixed_t* fy, fixed_t* fz, ForceFault* fault, acc_t* partial,
    int partial_stride, const int* enabled)
{
    static_assert(!Stride || !(Energy || Virial || soft_term<Term>));
    if (enabled && !*enabled)
        return;
    constexpr int warps = warp::subgroups_per_block(kTileBlock);
    const int num_pairs = *tile_count;
    const int chunks = num_pairs / warps + (num_pairs % warps != 0);
    const ForceBox box = *cell;
    const int n_owned = row_counts != nullptr ? row_counts[0] : owned_rows;
    for (int chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x)
    {
        tile_chunk<Term, Ortho, Energy, Virial, OpenZ, Stride>(term, sites, open_z, params, packed_ci, packed_j, masks,
                                                               chunk, num_pairs, box, images, cut2, n_owned, fx, fy, fz,
                                                               fault, partial, partial_stride);
        if constexpr (!Stride)
            break;
    }
}

// The pairs of the J columns that left the tiles, one per lane. The grid is
// fixed and strides to the live device count. Few listed pairs lie inside
// the cutoff at any time, so most warps end at the distance test.
template <class Term, bool Ortho, bool Energy, bool Virial, bool OpenZ>
__global__ __launch_bounds__(kTileBlock) void listed_pair_forces(
    Term term, const ClusterSite* __restrict__ sites, const pos_t* open_z,
    const typename Term::Param* __restrict__ params, const int2* __restrict__ pairs, const int* __restrict__ pair_count,
    const ForceBox* __restrict__ cell, force_t cut2, int owned_rows, const int* __restrict__ row_counts, fixed_t* fx,
    fixed_t* fy, fixed_t* fz, ForceFault* fault, acc_t* partial, int partial_stride, int partial_offset,
    const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const ForceBox box = *cell;
    const int count = *pair_count;
    const int n_owned = row_counts != nullptr ? row_counts[0] : owned_rows;
    const int lane = threadIdx.x % kClusterSize;
    PairTally sum;
    for (long long k = static_cast<long long>(blockIdx.x) * kTileBlock + threadIdx.x; k - lane < count;
         k += static_cast<long long>(gridDim.x) * kTileBlock)
    {
        const int2 slot = k < count ? pairs[k] : int2{-1, -1};
        const bool listed = slot.x >= 0;
        force_t dx = 0;
        force_t dy = 0;
        force_t dz = 0;
        int ai = -1;
        int aj = -1;
        if (listed)
        {
            const ClusterSite home = load_site(sites + slot.x);
            const ClusterSite away = load_site(sites + slot.y);
            ai = home.row;
            aj = away.row;
            dx = away.x - home.x;
            dy = away.y - home.y;
            if constexpr (OpenZ)
            {
                // Open coordinates follow Frame rows and have one image.
                dz = open_z[aj] - open_z[ai];
                dx -= box.cell[0] * nearbyint(dx * box.inv_l[0]);
                dy -= box.cell[4] * nearbyint(dy * box.inv_l[1]);
            }
            else
            {
                dz = away.z - home.z;
                if constexpr (Ortho)
                {
                    dx -= box.cell[0] * nearbyint(dx * box.inv_l[0]);
                    dy -= box.cell[4] * nearbyint(dy * box.inv_l[1]);
                    dz -= box.cell[8] * nearbyint(dz * box.inv_l[2]);
                }
                else
                {
                    box.min_image(dx, dy, dz);
                }
            }
        }
        const force_t r2 = dx * dx + dy * dy + dz * dz;
        const bool active = listed && (r2 > 0 || checks_overlap<Term>) && r2 < cut2;
        if (!warp::any(active))
            continue;
        DeferredForceAdds<6> adds;
        if (active)
        {
            const auto pi = load_param(params + slot.x);
            const auto pj = load_param(params + slot.y);
            force_t force[3];
            if constexpr (!Energy && !Virial && !OpenZ && rotates<Term>)
            {
                const force_t fr = term.masked_force(r2, term.home(pi), pj, true);
                force[0] = fr * dx;
                force[1] = fr * dy;
                force[2] = fr * dz;
            }
            else
            {
                evaluate_pair<Term, Energy, Virial>(term, live_site(term, pi, ai), live_site(term, pj, aj), ai, aj, dx,
                                                    dy, dz, r2, n_owned, fault, force, sum);
            }
            fixed_t* const columns[3] = {fx, fy, fz};
            const int row_i = ai < n_owned ? ai : -1;
            const int row_j = aj < n_owned ? aj : -1;
#pragma unroll
            for (int d = 0; d < 3; ++d)
            {
                adds.add(d, columns[d], row_i, -force[d], fault);
                adds.add(3 + d, columns[d], row_j, force[d], fault);
            }
        }
        adds.check(fault);
    }
    if constexpr (Energy || Virial || soft_term<Term>)
    {
        tally<Virial, kTileBlock, soft_term<Term>>(sum.e, sum.v, partial, partial_stride, partial_offset + blockIdx.x,
                                                   sum.derivative);
    }
}

// A sphere of radius h holds one cluster at the mean density. Expanding
// it by the list radius estimates the number of J clusters it can reach.
// The host cell can be stale and density can vary. This is a launch hint
// only, never a bound on storage or on the number of tiles evaluated.
inline int estimated_tile_grid(const PairList& list, double volume, int reserve)
{
    const double clusters = list.num_clusters;
    if (!(volume > 0) || !std::isfinite(volume) || clusters <= 0)
        return reserve;
    const double h = std::cbrt(3 * volume / (4 * std::numbers::pi * clusters));
    const double reach = 1 + (list.cutoff + list.skin) / h;
    const double blocks = std::ceil(clusters * reach * reach * reach / warp::subgroups_per_block(kTileBlock));
    return blocks >= 1 && blocks < reserve ? static_cast<int>(blocks) : reserve;
}

// The curvature walk of the same packed tiles (configurational
// temperature, `cuda/component/curvature_protocol.cuh`): per pair, with
// e = (r_i − r_j)/r and u = u_i − u_j, h = (U′/r) u + (U″ − U′/r)(e·u) e is
// added to (Hu)_i and subtracted from (Hu)_j, ∇²U to both Laplacians and
// 2 (∇²U)′ e to the Laplacian gradient of i (minus that of j), as in
// `cpu/potentials/pair_curvature.h`. Pair math runs in force_t; each lane sums
// its I and J rows in FP64 and issues one atomic per row and field.
constexpr int kCurvatureFields = 7; // (Hu)xyz, ∇²U, (∇ Σ∇²U)xyz

// Contribution of one pair to row i; row j takes −h, +∇²U, −gradient.
// d = r_j − r_i, as the tile holds it.
template <class Term, class Param>
__device__ __forceinline__ void curvature_pair(const Term& term, const Param& a, const Param& b, force_t dx, force_t dy,
                                               force_t dz, force_t r2, const double (&du)[3],
                                               double (&c)[kCurvatureFields])
{
    const tile::RadialCurvature k = term.curvature(r2, a, b);
    const double inv_r = 1.0 / sqrt(static_cast<double>(r2));
    const double e[3] = {-static_cast<double>(dx) * inv_r, -static_cast<double>(dy) * inv_r,
                         -static_cast<double>(dz) * inv_r};
    const double eu = e[0] * du[0] + e[1] * du[1] + e[2] * du[2];
    const double radial = static_cast<double>(k.d1) * inv_r;
    const double along = (static_cast<double>(k.d2) - radial) * eu;
    for (int d = 0; d < 3; ++d)
    {
        c[d] = radial * du[d] + along * e[d];
        c[4 + d] = 2.0 * static_cast<double>(k.dlap) * e[d];
    }
    c[3] = static_cast<double>(k.lap);
}

template <class Term, bool Ortho>
__global__ __launch_bounds__(kTileBlock, kTileMinBlocks) void cluster_tile_curvature(
    Term term, const pos_t* __restrict__ cx, const pos_t* __restrict__ cy, const pos_t* __restrict__ cz,
    const typename Term::Param* __restrict__ params, const int* __restrict__ index, const int* __restrict__ packed_ci,
    const int* __restrict__ packed_j, const std::uint32_t* __restrict__ masks, const int* __restrict__ tile_count,
    Box box_arg, const ClusterImage* __restrict__ images, force_t cut2, CurvatureRows rows)
{
    using Param = Term::Param;
    constexpr int kFields = kCurvatureFields;
    const ForceBox box = box_arg.current().as<force_t>();
    const int num_pairs = *tile_count;
    const int warps = blockDim.x / kClusterSize;
    const int lane = threadIdx.x % kClusterSize;
    const int p = blockIdx.x * warps + threadIdx.x / kClusterSize;
    if (p >= num_pairs)
        return;
    const int ci = packed_ci[p];
    const int si = ci * kClusterSize + lane;
    const std::size_t slot = static_cast<std::size_t>(p) * kClusterSize + lane;
    const int sj = packed_j[slot];
    const int ai = index[si];
    const int bj = sj >= 0 ? index[sj] : -1;
    force_t ax = cx[si];
    force_t ay = cy[si];
    force_t az = cz[si];
    force_t bx = 0;
    force_t by = 0;
    force_t bz = 0;
    const Param pa = params[si];
    Param pb{};
    if (sj >= 0)
    {
        bx = cx[sj];
        by = cy[sj];
        bz = cz[sj];
        pb = params[sj];
    }
    const bool owned_i = ai >= 0 && ai < rows.n;
    const bool owned_j = bj >= 0 && bj < rows.n;
    const double ui[3] = {owned_i ? rows.ux[ai] : 0.0, owned_i ? rows.uy[ai] : 0.0, owned_i ? rows.uz[ai] : 0.0};
    const double ub[3] = {owned_j ? rows.ux[bj] : 0.0, owned_j ? rows.uy[bj] : 0.0, owned_j ? rows.uz[bj] : 0.0};
    const unsigned mask = masks[slot];
    if (!warp::any(mask != 0))
        return;
    bool single_copy = false;
    if constexpr (Ortho)
    {
        const ClusterImage image = images[ci];
        single_copy = image.single;
        if (single_copy)
        {
            wrap_to(ax, ay, az, image, box);
            if (bj >= 0)
                wrap_to(bx, by, bz, image, box);
        }
    }
    double acc_i[kFields] = {};
    double acc_j[kFields] = {};
    for (int step = 0; step < kClusterSize; ++step)
    {
        const int jlane = (lane + step) & (kClusterSize - 1);
        const int aj = warp::shuffle_converged(bj, jlane);
        force_t dx = warp::shuffle_converged(bx, jlane) - ax;
        force_t dy = warp::shuffle_converged(by, jlane) - ay;
        force_t dz = warp::shuffle_converged(bz, jlane) - az;
        const double du[3] = {ui[0] - warp::shuffle_converged(ub[0], jlane),
                              ui[1] - warp::shuffle_converged(ub[1], jlane),
                              ui[2] - warp::shuffle_converged(ub[2], jlane)};
        const Param pj = Term::shfl(pb, jlane);
        if constexpr (Ortho)
        {
            if (!single_copy)
            {
                dx -= box.cell[0] * nearbyint(dx * box.inv_l[0]);
                dy -= box.cell[4] * nearbyint(dy * box.inv_l[1]);
                dz -= box.cell[8] * nearbyint(dz * box.inv_l[2]);
            }
        }
        else
        {
            box.min_image(dx, dy, dz);
        }
        const force_t r2 = dx * dx + dy * dy + dz * dz;
        double c[kFields] = {};
        if (ai >= 0 && aj >= 0 && ai != aj && (mask & warp::lane_bit(jlane)) && r2 > 0 && r2 < cut2)
        {
            curvature_pair(term, pa, pj, dx, dy, dz, r2, du, c);
            for (int d = 0; d < kFields; ++d)
                acc_i[d] += c[d];
        }
        const int source = (lane - step) & (kClusterSize - 1);
        for (int d = 0; d < kFields; ++d)
        {
            const double back = warp::shuffle_converged(c[d], source);
            acc_j[d] += d == 3 ? back : -back;
        }
    }
    double* const columns[kFields] = {rows.hx, rows.hy, rows.hz, rows.lap, rows.gx, rows.gy, rows.gz};
#pragma unroll
    for (int d = 0; d < kFields; ++d)
    {
        if (owned_i)
            atomicAdd(columns[d] + ai, acc_i[d]);
        if (owned_j)
            atomicAdd(columns[d] + bj, acc_j[d]);
    }
}

// The curvature walk of the listed pairs.
template <class Term>
__global__ __launch_bounds__(kTileBlock) void listed_pair_curvature(
    Term term, const pos_t* __restrict__ cx, const pos_t* __restrict__ cy, const pos_t* __restrict__ cz,
    const typename Term::Param* __restrict__ params, const int* __restrict__ index, const int2* __restrict__ pairs,
    const int* __restrict__ pair_count, Box box_arg, force_t cut2, CurvatureRows rows)
{
    const ForceBox box = box_arg.current().as<force_t>();
    const int count = *pair_count;
    for (long long k = static_cast<long long>(blockIdx.x) * kTileBlock + threadIdx.x; k < count;
         k += static_cast<long long>(gridDim.x) * kTileBlock)
    {
        const int2 slot = pairs[k];
        if (slot.x < 0)
            continue;
        force_t dx = cx[slot.y] - cx[slot.x];
        force_t dy = cy[slot.y] - cy[slot.x];
        force_t dz = cz[slot.y] - cz[slot.x];
        box.min_image(dx, dy, dz);
        const force_t r2 = dx * dx + dy * dy + dz * dz;
        if (!(r2 > 0) || r2 >= cut2)
            continue;
        const int ai = index[slot.x];
        const int aj = index[slot.y];
        const bool owned_i = ai < rows.n;
        const bool owned_j = aj < rows.n;
        const double* const u[3] = {rows.ux, rows.uy, rows.uz};
        double du[3];
        for (int d = 0; d < 3; ++d)
            du[d] = (owned_i ? u[d][ai] : 0.0) - (owned_j ? u[d][aj] : 0.0);
        double c[kCurvatureFields];
        curvature_pair(term, params[slot.x], params[slot.y], dx, dy, dz, r2, du, c);
        double* const columns[kCurvatureFields] = {rows.hx, rows.hy, rows.hz, rows.lap, rows.gx, rows.gy, rows.gz};
#pragma unroll
        for (int d = 0; d < kCurvatureFields; ++d)
        {
            if (owned_i)
                atomicAdd(columns[d] + ai, c[d]);
            if (owned_j)
                atomicAdd(columns[d] + aj, d == 3 ? c[d] : -c[d]);
        }
    }
}

/// @brief Host side of the engine for one term: the packed tiles and listed
///        pairs, the slot-ordered parameters and the energy/virial partials
///        of one pair style, kept current by a hook in the neighbor rebuild.
template <class Term, bool OpenZ = false>
class ClusterTileEngine
{
  public:
    ClusterTileEngine() = default;
    ClusterTileEngine(const ClusterTileEngine&) = delete;
    ClusterTileEngine& operator=(const ClusterTileEngine&) = delete;
    ~ClusterTileEngine() { destroy(); }

    /// @brief Size everything for the frame capacity and the neighbor
    ///        list's reserve, and hook the search and the parameter gather
    ///        into every rebuild of that list. Re-callable.
    /// @param ctx Build context (the list must be built and published).
    /// @param term Term with its device parameter columns.
    /// @param extra_partials Partial slots reserved after the tiles for the
    ///        style's own correction pass.
    void build(const BuildContext& ctx, const Term& term, int extra_partials)
    {
        destroy();
        const PairList* list = ctx.runtime.md.pair_list;
        if (!list)
        {
            throw std::invalid_argument("cuda pair tile engine: build NeighborList before the pair "
                                        "style");
        }
        if (!list->hooks)
        {
            throw std::invalid_argument("cuda pair tile engine: the neighbor "
                                        "list publishes no rebuild hooks");
        }
        list_ = list;
        term_ = term;
        fault_ = ctx.frame.force_fault;
        slots_ = ((ctx.frame.capacity() + (kClusterSize - 1)) / kClusterSize) * kClusterSize;
        if (slots_)
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&params_, std::size_t(slots_) * sizeof(typename Term::Param)));
        // No tile before the first rebuild finds some.
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packed_.counts, sizeof(PackedCounts)));
        ATV_CUDA_CHECK(cudaMemset(packed_.counts, 0, sizeof(PackedCounts)));
        // A cluster packs at most 32 columns for each cluster pair it owns,
        // so there are never more tiles than cluster pairs in reach.
        packed_.capacity = list->cluster_pair_capacity;
        if (packed_.capacity)
        {
            const auto cap = static_cast<std::size_t>(packed_.capacity);
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packed_.ci, cap * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packed_.j, cap * kClusterSize * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packed_.masks, cap * kClusterSize * sizeof(std::uint32_t)));
        }
        tile_slots_ =
            static_cast<int>((static_cast<long long>(packed_.capacity) + warp::subgroups_per_block(kTileBlock) - 1) /
                             warp::subgroups_per_block(kTileBlock));
        tile_grid_ = std::max(1, tile_slots_);
        extra_ = extra_partials;
        if (ctx.runtime.md.md_cadence && packed_.capacity)
        {
            // Only an MD run lasts long enough to choose a limit. A quarter
            // of the columns of the reserve could each bring one pair; what
            // does not fit stays in the tiles.
            packed_.pair_capacity = static_cast<int>(std::min<long long>(
                static_cast<long long>(packed_.capacity) * (kClusterSize / 4), std::numeric_limits<int>::max()));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packed_.pairs, std::size_t(packed_.pair_capacity) * sizeof(int2)));
            // What the device holds at once, or fewer if the list is short.
            pair_grid_ = std::min(grid_size(packed_.pair_capacity, kTileBlock),
                                  resident_blocks(listed_pair_forces<Term, true, false, false, OpenZ>, kTileBlock));
        }
        partial_capacity_ = tile_slots_ + extra_ + pair_grid_;
        if (partial_capacity_ > 0 || soft_term<Term>)
        {
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &partial_,
                (std::size_t(partial_capacity_) * (soft_term<Term> ? 8 : 7) + int(soft_term<Term>)) * sizeof(acc_t)));
        }
        hooks_ = list->hooks;
        hooks_->add(
            this,
            [this](void* stream ATV_REBUILD_GATE_PARAM) {
                auto* const s = static_cast<cudaStream_t>(stream);
                auto out = packed_;
                out.step_time = list_->step_time;
                search_tiles(*list_->source, out, fault_, s ATV_REBUILD_GATE_ARG);
                gather(s ATV_REBUILD_GATE_ARG);
            },
            RebuildHooks::Reads::clusters);
    }

    /// @brief Re-gather the slot parameters (an input edit changed them).
    void gather(cudaStream_t stream ATV_REBUILD_GATE_DEFAULT) const
    {
        const int slots = list_ ? list_->num_clusters * kClusterSize : 0;
        if (slots <= 0 || !params_)
            return;
        gather_tile_params<Term><<<grid_size(slots), kDefaultBlock, 0, stream>>>(term_, list_->cl_orig_index, slots,
                                                                                 params_ ATV_REBUILD_GATE_ARG);
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    /// @brief Enqueue the tile force of the step.
    /// @param ctx Launch context (the list of build() is the published one).
    /// @param cut2 Outer squared cutoff of the term [Å²].
    /// @param open_z Frame-order unwrapped coordinates for OpenZ tiles.
    template <bool Energy, bool Virial, bool EstimateGrid = false>
    void tiles(const LaunchContext& ctx, force_t cut2, const Term* live = nullptr, const pos_t* open_z = nullptr)
    {
        const PairList* p = ctx.runtime.md.pair_list;
        if (p != list_ || p->hooks != hooks_)
        {
            throw std::runtime_error("cuda pair tile engine: neighbor list "
                                     "replaced after pair build");
        }
        if (p->num_clusters * kClusterSize > slots_)
            throw std::runtime_error("cuda pair tile engine: Frame grew after build");
        if (!tile_slots_ || p->num_clusters == 0)
            return;
        auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        // Rebuild hooks run before pre_force, even on a rebuild step.
        if (ctx.runtime.md.dynamic_charges)
            gather(stream);
        auto& f = ctx.frame;
        const int n_owned = f.n_local();
        const auto& term = live ? *live : term_;
        auto* fx = f.atoms.fx;
        auto* fy = f.atoms.fy;
        auto* fz = f.atoms.fz;
        if constexpr (requires { term.force_columns(fx, fy, fz); })
            term.force_columns(fx, fy, fz);
        const KernelArgs args{
            term,          ctx.runtime.host_box.ortho, cut2,  open_z, n_owned, f.row_counts, {fx, fy, fz},
            f.force_fault, ctx.runtime.opt.enabled,    stream};
        choose_sparse_limit_<EstimateGrid>(ctx, args);
        if (packed_.sparse_limit > 0)
        {
#ifndef ATV_GPU_HIP
            if (ctx.concurrent_force && graph_capture::active(stream))
            {
                graph_capture::Fork fork(stream);
                // All of its blocks fit on the device at once and take about
                // as long. Behind the many short tiles they would end last.
                graph_capture::prioritize(stream, ctx.precedence, [&] { launch_listed_<Energy, Virial>(args); });
                fork.join([&] { launch_step_tiles_<Energy, Virial, EstimateGrid>(ctx, args); });
                return;
            }
#endif
            launch_listed_<Energy, Virial>(args);
        }
        launch_step_tiles_<Energy, Virial, EstimateGrid>(ctx, args);
    }

    /// @brief Move the J columns with at most `limit` partners to the pair
    ///        list, from the clusters of the last rebuild on. Zero keeps
    ///        every pair in the tiles. For setup: it synchronizes nothing,
    ///        but captured graphs must be captured again.
    /// @throws std::logic_error for a positive limit when build() reserved no
    ///         pair list (outside an MD run).
    void list_columns(int limit, cudaStream_t stream)
    {
        if (limit > 0 && !packed_.pairs)
            throw std::logic_error("cuda pair tile engine: the pair list needs an MD run");
        packed_.sparse_limit = limit;
        search_tiles(*list_->source, packed_, fault_, stream);
        ++hooks_->version;
    }

    /// @brief Enqueue the curvature walk of the step's tiles (the pairs of
    ///        `tiles()`): the term's `curvature()` accumulated into `rows`.
    /// @param ctx Launch context (the list of build() is the published one).
    /// @param cut2 Outer squared cutoff of the term [Å²].
    /// @param rows Device accumulators and the field u (frame-row indexed).
    void curvature(const LaunchContext& ctx, force_t cut2, const CurvatureRows& rows) const
    {
        const PairList* p = ctx.runtime.md.pair_list;
        if (p != list_ || p->hooks != hooks_)
        {
            throw std::runtime_error("cuda pair tile engine: neighbor list "
                                     "replaced after pair build");
        }
        if (!tile_slots_ || p->num_clusters == 0)
            return;
        auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        auto run = [&](auto ortho) {
            constexpr bool O = decltype(ortho)::value;
            cluster_tile_curvature<Term, O><<<tile_grid_, kTileBlock, 0, stream>>>(
                term_, p->cl_x, p->cl_y, p->cl_z, params_, p->cl_orig_index, packed_.ci, packed_.j, packed_.masks,
                tile_count_(), ctx.runtime.host_box, p->cl_image, cut2, rows);
        };
        if (packed_.sparse_limit > 0)
        {
            listed_pair_curvature<Term><<<pair_grid_, kTileBlock, 0, stream>>>(
                term_, p->cl_x, p->cl_y, p->cl_z, params_, p->cl_orig_index, packed_.pairs, &packed_.counts->pairs,
                ctx.runtime.host_box, cut2, rows);
        }
        if (ctx.runtime.host_box.ortho)
        {
            run(std::true_type{});
        }
        else
        {
            run(std::false_type{});
        }
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    /// @brief Fold the tile partials and the extra slots into the frame.
    template <bool Energy, bool Virial>
    void reduce(const LaunchContext& ctx, EnergyTerm energy, acc_t* stress) const
    {
        acc_t* derivative = nullptr;
        if constexpr (soft_term<Term>)
        {
            // The final word after the eight planes belongs to this evaluator.
            // Clear it even when the new list has no live tiles.
            derivative = partial_ + static_cast<std::size_t>(8) * partial_capacity_;
            ATV_CUDA_CHECK(
                cudaMemsetAsync(derivative, 0, sizeof(acc_t), static_cast<cudaStream_t>(ctx.runtime.stream)));
        }
        if constexpr (Energy || Virial || soft_term<Term>)
        {
            if (!partial_capacity_ || !list_ || list_->num_clusters == 0)
                return;
            reduce_partials<Energy, Virial, soft_term<Term>>
                <<<grid_size(partial_capacity_), kDefaultBlock, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
                    partial_, tile_count_(), tile_slots_, extra_ + (packed_.sparse_limit > 0 ? pair_grid_ : 0),
                    partial_capacity_, energy, stress, derivative, ctx.runtime.opt.enabled);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }

    /// @brief Read the last soft derivative during end-of-run retrieval.
    [[nodiscard]] acc_t derivative() const
        requires soft_term<Term>
    {
        acc_t value = 0.0;
        ATV_CUDA_CHECK(
            cudaMemcpy(&value, partial_ + std::size_t(8) * partial_capacity_, sizeof(value), cudaMemcpyDeviceToHost));
        return value;
    }

    /// @brief Enqueue an uncorrected pair pass with the requested tallies.
    void compute(const LaunchContext& ctx, force_t cut2, const Term* live = nullptr)
    {
        auto run = [&]<bool E, bool V> {
            tiles<E, V>(ctx, cut2, live);
            auto* scalars = ctx.frame.scalars;
            reduce<E, V>(ctx, energy_term(scalars, EnergyKind::Pair, E), V ? &scalars->stress[0] : nullptr);
        };
        if (ctx.energy_requested)
        {
            if (ctx.stress_requested)
            {
                run.template operator()<true, true>();
            }
            else
            {
                run.template operator()<true, false>();
            }
        }
        else if (ctx.stress_requested)
        {
            run.template operator()<false, true>();
        }
        else
        {
            run.template operator()<false, false>();
        }
    }

    /// @brief Update the by-value kernel argument before launch or capture.
    void set_law(potentials::internal::BeutlerKernel law)
        requires soft_term<Term>
    {
        term_.law = law;
    }

    [[nodiscard]] acc_t* partial() const { return partial_; }
    [[nodiscard]] int partial_stride() const { return partial_capacity_; }
    /// First extra partial slot (after the tile reserve).
    [[nodiscard]] int extra_offset() const { return tile_slots_; }

    /// @brief Packed tiles of the latest rebuild (synchronizes).
    [[nodiscard]] int packed_tiles() const { return sizes_().tiles; }
    /// @brief Pairs of the latest rebuild outside the tiles (synchronizes).
    [[nodiscard]] int listed_pairs() const { return sizes_().pairs; }

    /// @brief Detach the hook and free everything.
    void destroy()
    {
        if (hooks_)
            hooks_->remove(this);
        hooks_ = nullptr;
        list_ = nullptr;
        cudaFree(params_);
        cudaFree(partial_);
        cudaFree(packed_.counts);
        cudaFree(packed_.ci);
        cudaFree(packed_.j);
        cudaFree(packed_.masks);
        cudaFree(packed_.pairs);
        params_ = nullptr;
        partial_ = nullptr;
        packed_ = {};
        slots_ = tile_slots_ = tile_grid_ = extra_ = pair_grid_ = partial_capacity_ = 0;
        chosen_ = false;
    }

  private:
    // One force pass of a step, whichever kernels evaluate it.
    struct KernelArgs
    {
        Term term;
        bool ortho;
        force_t cut2;
        const pos_t* open_z;
        int owned;
        const int* row_counts;
        fixed_t* force[3];
        ForceFault* fault;
        const int* enabled;
        cudaStream_t stream;
    };

    template <bool Energy, bool Virial, bool Stride>
    void launch_tiles_(const KernelArgs& a, int grid) const
    {
        auto launch = [&]<bool Ortho> {
            cluster_tile<Term, Ortho, Energy, Virial, OpenZ, Stride><<<grid, kTileBlock, 0, a.stream>>>(
                a.term, list_->cl_site, a.open_z, params_, packed_.ci, packed_.j, packed_.masks, tile_count_(),
                list_->box, list_->cl_image, a.cut2, a.owned, a.row_counts, a.force[0], a.force[1], a.force[2], a.fault,
                partial_, partial_capacity_, a.enabled);
        };
        if (a.ortho)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    template <bool Energy, bool Virial, bool EstimateGrid>
    void launch_step_tiles_(const LaunchContext& ctx, const KernelArgs& args) const
    {
        if constexpr (EstimateGrid && !Energy && !Virial)
        {
            if (ctx.pair_grid)
            {
                const int grid = estimated_tile_grid(*list_, ctx.runtime.host_box.volume(), tile_grid_);
                if (grid < tile_grid_)
                {
                    ctx.pair_grid->available = true;
                    if (ctx.pair_grid->use_estimate)
                    {
                        launch_tiles_<Energy, Virial, true>(args, grid);
                        return;
                    }
                }
            }
        }
        launch_tiles_<Energy, Virial, false>(args, tile_grid_);
    }

    template <bool Energy, bool Virial>
    void launch_listed_(const KernelArgs& a) const
    {
        auto launch = [&]<bool Ortho> {
            listed_pair_forces<Term, Ortho, Energy, Virial, OpenZ><<<pair_grid_, kTileBlock, 0, a.stream>>>(
                a.term, list_->cl_site, a.open_z, params_, packed_.pairs, &packed_.counts->pairs, list_->box, a.cut2,
                a.owned, a.row_counts, a.force[0], a.force[1], a.force[2], a.fault, partial_, partial_capacity_,
                tile_slots_ + extra_, a.enabled);
        };
        if (a.ortho)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    // A J column costs a tile 32 slots however few partners it has, a listed
    // pair costs more than one slot. Where the two break even depends on the
    // term, the device and the geometry, so time both kernels on the first
    // list of an MD run, once for each limit 0, 1, 2, 4, 8 and 16 and for the
    // values halfway to the neighbors of the best one. The list stays unused
    // unless it wins. Forces go to scratch columns.
    template <bool EstimateGrid>
    void choose_sparse_limit_(const LaunchContext& ctx, KernelArgs args)
    {
        if (chosen_ || !packed_.pairs || ctx.runtime.md.setup_only || !list_->source ||
            graph_capture::active(args.stream))
            return;
        chosen_ = true;
        const auto rows = static_cast<std::size_t>(ctx.frame.capacity());
        fixed_t* scratch = nullptr;
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&scratch, 3 * rows * sizeof(fixed_t)));
        const ATV::detail::ScopeExit release([&] { cudaFree(scratch); });
        ATV_CUDA_CHECK(cudaMemsetAsync(scratch, 0, 3 * rows * sizeof(fixed_t), args.stream));
        for (int d = 0; d < 3; ++d)
            args.force[d] = scratch + d * rows;
        args.fault = nullptr;
        args.enabled = nullptr;
        int grid = tile_grid_;
        if constexpr (EstimateGrid)
            grid = estimated_tile_grid(*list_, ctx.runtime.host_box.volume(), tile_grid_);
        const auto listed = [&] { launch_listed_<false, false>(args); };
        const auto tiles = [&] { launch_tiles_<false, false, EstimateGrid>(args, grid); };
        constexpr int kRepeats = 8;
        const auto cost = [&](int limit) {
            packed_.sparse_limit = limit;
            search_tiles(*list_->source, packed_, nullptr, args.stream);
            return measure_milliseconds(args.stream, kRepeats, [&] {
                if (limit > 0)
                    listed();
                tiles();
            });
        };
        int best = 0;
        float least = cost(0);
        const auto consider = [&](int limit) {
            const float elapsed = cost(limit);
            if (elapsed < least)
            {
                least = elapsed;
                best = limit;
            }
        };
        for (int limit = 1; limit <= kClusterSize / 2; limit *= 2)
            consider(limit);
        const int coarse = best;
        if (coarse >= 4)
            consider(coarse - coarse / 4);
        if (coarse >= 2)
            consider(coarse + coarse / 2);
        list_columns(best, args.stream);
        // What one tile and one listed pair cost tells the neighbor list
        // when its order of the atoms has become too expensive.
        const PackedCounts found = sizes_();
        if (found.tiles > 0)
            packed_.tile_time = measure_milliseconds(args.stream, kRepeats, tiles) / static_cast<float>(found.tiles);
        if (found.pairs > 0)
            packed_.pair_time = measure_milliseconds(args.stream, kRepeats, listed) / static_cast<float>(found.pairs);
    }

    [[nodiscard]] PackedCounts sizes_() const
    {
        PackedCounts sizes{};
        if (packed_.counts && list_)
            ATV_CUDA_CHECK(cudaMemcpy(&sizes, packed_.counts, sizeof(sizes), cudaMemcpyDeviceToHost));
        return sizes;
    }
    [[nodiscard]] const int* tile_count_() const { return &packed_.counts->tiles; }

    const PairList* list_ = nullptr;
    RebuildHooks* hooks_ = nullptr;
    Term term_{};
    ForceFault* fault_ = nullptr;
    Term::Param* params_ = nullptr;
    PackedTiles packed_{};
    acc_t* partial_ = nullptr; ///< Energy, six virials, optional derivative plane and total.
    int slots_ = 0;
    int tile_slots_ = 0;
    int tile_grid_ = 0;
    int extra_ = 0;
    int pair_grid_ = 0; ///< Blocks of the listed-pair kernel, each with one partial.
    int partial_capacity_ = 0;
    bool chosen_ = false; ///< The sparse limit was measured.
};

} // namespace
} // namespace ATV::cuda::internal
