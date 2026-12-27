/// @file cuda/potentials/internal/cluster_tile.cuh
/// @brief The CUDA cluster-tile pair engine: one templated packed-J tile
///        kernel over a `cuda::tile` term (`cuda/potentials/pair_kernel.cuh`),
///        shared by every short-range pair style.
///
/// Algorithm reference: OpenMM nonbonded.cu and findInteractingBlocks.cu,
/// commit 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e (packed J atoms, warp data
/// exchange, single periodic copy). The implementation is ATV-native, with
/// no copied OpenMM source.
///
/// Per neighbor rebuild (a hook inside the list's rebuild body): the baked
/// CSR masks are packed into upper-triangle tiles of one 32-atom I cluster
/// and 32 sorted J slots (`pack_tiles`), and the term's static per-atom
/// parameters are gathered into slot order. Per step the tile kernel reads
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
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/curvature_protocol.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "nlist_data.cuh"
#include "packed_tiles.cuh"

namespace ATV::cuda::internal {
namespace {

// 128 threads x 4 resident blocks: 256/2, 128/3 and 128/6 measured no
// better on GH200 (256/2 is 7% slower in double at 49,680 atoms).
using md::nlist::kClusterSize;

constexpr int kTileBlock = 128;
constexpr int kTileMinBlocks = 4;
using ForceBox = BoxGeometry<force_t>;

__device__ __forceinline__ void wrap_to(force_t& x, force_t& y, force_t& z,
                                        const ClusterImage& image,
                                        const ForceBox& box) {
    x -= box.cell[0] * nearbyint((x - image.center[0]) * box.inv_l[0]);
    y -= box.cell[4] * nearbyint((y - image.center[1]) * box.inv_l[1]);
    z -= box.cell[8] * nearbyint((z - image.center[2]) * box.inv_l[2]);
}

template <class Term>
__global__ void gather_tile_params(
    Term term, const int* __restrict__ index, int slots,
    typename Term::Param* __restrict__ out ATV_REBUILD_GATE_PARAM) {
    ATV_REBUILD_GATE_RETURN;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= slots)
        return;
    const int i = index[s];
    out[s] = i >= 0 ? term.param(i) : typename Term::Param{};
}

template <class Term>
inline constexpr bool soft_term = requires(Term term) { term.law.lambda; };

// Like OpenMM's nonbonded energy buffer, each producer writes a disjoint
// partial; a separate reduction avoids serializing every force block on one
// system energy/stress address. The caller supplies its block size to CUB.
template <bool Virial, int BlockSize, bool Derivative = false>
__device__ void tally(acc_t e, const acc_t* v, acc_t* partial,
                      int partial_stride, int slot, acc_t derivative = 0) {
    constexpr int base = Virial ? 7 : 1;
    constexpr int components = base + int(Derivative);
    using Values = ::cuda::std::array<acc_t, components>;
    using Reduce = cub::BlockReduce<Values, BlockSize>;
    __shared__ typename Reduce::TempStorage reduction;
    Values values{};
    values[0] = e;
    if constexpr (Derivative)
        values[base] = derivative;
    if constexpr (Virial)
        for (int d = 0; d < 6; ++d)
            values[d + 1] = v[d];
    const auto out =
        Reduce(reduction).Reduce(values, SumComponents<acc_t, components>{});
    if (threadIdx.x == 0) {
        partial[slot] = out[0];
        if constexpr (Derivative)
            partial[std::size_t(7) * partial_stride + slot] = out[base];
        if constexpr (Virial)
            for (int d = 0; d < 6; ++d)
                partial[static_cast<std::size_t>(d + 1) * partial_stride
                        + slot] = out[d + 1];
    }
}

// Tile partials occupy [0, live chunks) of a reserve of `tile_slots`; the
// style's extra partials follow the reserve. Logical index i enumerates the
// live tile chunks, then the extras, so each block sums the same partials in
// the same order as a contiguous layout would.
template <bool Energy, bool Virial, bool Derivative>
__global__ void
reduce_partials(const acc_t* partial, const int* tile_count, int tile_slots,
                int extra_slots, int stride, EnergyTerm energy, acc_t* stress,
                acc_t* derivative, const int* enabled = nullptr) {
    if (enabled && !*enabled)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int chunks = (*tile_count + warp::subgroups_per_block(kTileBlock) - 1)
                       / warp::subgroups_per_block(kTileBlock);
    constexpr int base = Virial ? 7 : 1;
    constexpr int components = base + int(Derivative);
    using Values = ::cuda::std::array<acc_t, components>;
    using Reduce = cub::BlockReduce<Values, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage reduction;
    Values values{};
    if (i < chunks + extra_slots) {
        const int slot = i < chunks ? i : tile_slots + (i - chunks);
        for (int d = 0; d < base; ++d)
            values[d] = partial[static_cast<std::size_t>(d) * stride + slot];
        if constexpr (Derivative)
            values[base] = partial[std::size_t(7) * stride + slot];
    }
    const auto reduced =
        Reduce(reduction).Reduce(values, SumComponents<acc_t, components>{});
    if (threadIdx.x == 0) {
        if constexpr (Energy)
            energy.add(reduced[0]);
        if constexpr (Derivative)
            atomicAdd(derivative, reduced[base]);
        if constexpr (Virial)
            for (int d = 0; d < 6; ++d)
                atomicAdd(stress + d, reduced[d + 1]);
    }
}

// A warp owns one I cluster and 32 packed J atoms; the packed masks hold
// only upper-triangle interactions. Pair math runs in force_t, energy and
// virial accumulate in acc_t per interaction, and each lane adds its I and J
// forces to the fixed-point columns once per tile. Rows at or past
// the owned count (multi-GPU halo ghosts; `Frame::row_counts` when the
// driver decides it on the device) take no force and half the energy and
// virial of a pair with an owned partner: the ghost's owner counts the other
// half. One block per reserved chunk of `warps` tiles; a block past the live
// (device) tile count exits before any barrier (a striding loop cost 17%).
template <class Term, bool Ortho, bool Energy, bool Virial, bool OpenZ>
__global__ __launch_bounds__(kTileBlock, kTileMinBlocks) void cluster_tile(
    Term term, const pos_t* __restrict__ cx, const pos_t* __restrict__ cy,
    const pos_t* __restrict__ cz, const pos_t* open_z,
    const typename Term::Param* __restrict__ params,
    const int* __restrict__ index, const int* __restrict__ packed_ci,
    const int* __restrict__ packed_j, const std::uint32_t* __restrict__ masks,
    const int* __restrict__ tile_count, Box box_arg,
    const ClusterImage* __restrict__ images, force_t cut2, int owned_rows,
    const int* __restrict__ row_counts, fixed_t* fx, fixed_t* fy, fixed_t* fz,
    ForceFault* fault, acc_t* partial, int partial_stride, const int* enabled) {
    if (enabled && !*enabled)
        return;
    using Param = typename Term::Param;
    constexpr bool checks_overlap =
        requires(Term t, Param p) { t.singular_at_zero(p, p); };
    const ForceBox box = box_arg.current().as<force_t>();
    // Device-decided owned count (multi-GPU), else the host count.
    const int n_owned = row_counts != nullptr ? row_counts[0] : owned_rows;
    const int num_pairs = *tile_count;
    const int warps = blockDim.x / kClusterSize;
    const int chunk = blockIdx.x;
    if (chunk * warps >= num_pairs)
        return;
    const int lane = threadIdx.x % kClusterSize;
    const int p = chunk * warps + threadIdx.x / kClusterSize;
    acc_t e = 0, derivative = 0, v[6] = {};
    DeferredForceAdds<6> adds;
    if (p < num_pairs) {
        const int ci = packed_ci[p];
        const int si = ci * kClusterSize + lane;
        const std::size_t slot =
            static_cast<std::size_t>(p) * kClusterSize + lane;
        const int sj = packed_j[slot];
        const int ai = index[si], bj = sj >= 0 ? index[sj] : -1;
        force_t ax = cx[si], ay = cy[si], az = cz[si];
        force_t bx = 0, by = 0, bz = 0;
        const Param pa = params[si];
        Param pb{};
        if (sj >= 0) {
            bx = cx[sj];
            by = cy[sj];
            bz = cz[sj];
            pb = params[sj];
        }
        const auto site = [&](Param id, int row) {
            if constexpr (requires { term.live(id, row); })
                return term.live(id, row);
            else
                return id;
        };
        const auto a = site(pa, ai), b = site(pb, bj);
        if constexpr (OpenZ) {
            // Open coordinates follow Frame rows, not sorted cluster slots.
            if (ai >= 0)
                az = open_z[ai];
            if (bj >= 0)
                bz = open_z[bj];
        }
        const unsigned mask = masks[slot];
        force_t fi[3] = {}, fj[3] = {};
        if (warp::any(mask != 0)) {
            bool single_copy = false;
            if constexpr (Ortho) {
                const ClusterImage image = images[ci];
                // The slab needs the original z even in a compact cluster.
                single_copy = !OpenZ && image.single;
                if (single_copy) {
                    wrap_to(ax, ay, az, image, box);
                    if (bj >= 0)
                        wrap_to(bx, by, bz, image, box);
                }
            }
            for (int step = 0; step < kClusterSize; ++step) {
                const int jlane = (lane + step) & (kClusterSize - 1);
                const int aj = warp::shuffle_converged(bj, jlane);
                force_t dx = warp::shuffle_converged(bx, jlane) - ax;
                force_t dy = warp::shuffle_converged(by, jlane) - ay;
                force_t dz = warp::shuffle_converged(bz, jlane) - az;
                const auto pj = Term::shfl(b, jlane);
                if constexpr (Ortho) {
                    if (!single_copy) {
                        dx -= box.cell[0] * nearbyint(dx * box.inv_l[0]);
                        dy -= box.cell[4] * nearbyint(dy * box.inv_l[1]);
                        if constexpr (!OpenZ)
                            dz -= box.cell[8] * nearbyint(dz * box.inv_l[2]);
                    }
                } else {
                    box.min_image(dx, dy, dz);
                }
                force_t r2 = dx * dx + dy * dy + dz * dz;
                force_t contribution[3] = {};
                if (ai >= 0 && aj >= 0 && ai != aj
                    && (mask & (warp::lane_bit(jlane)))
                    && (r2 > 0 || checks_overlap) && r2 < cut2) {
                    // Virtual sites keep the physical neighbor guard but
                    // use their own separation for both force and virial.
                    if constexpr (requires {
                                      term.displace(a, pj, dx, dy, dz);
                                  }) {
                        term.displace(a, pj, dx, dy, dz);
                        r2 = dx * dx + dy * dy + dz * dz;
                    }
                    const auto c = [&] {
                        if constexpr (checks_overlap) {
                            if (r2 == 0 && term.singular_at_zero(a, pj)) {
                                raise_force_fault(fault,
                                                  ForceFault::kSoftOverlap, ai);
                                return decltype(term.pair(r2, a, pj)){};
                            }
                        }
                        if constexpr (requires {
                                          term.pair(r2, a, pj, dx, dy, dz);
                                      })
                            return term.pair(r2, a, pj, dx, dy, dz);
                        else
                            return term.pair(r2, a, pj);
                    }();
                    const force_t fr = c.fpair;
                    contribution[0] = fr * dx;
                    contribution[1] = fr * dy;
                    contribution[2] = fr * dz;
                    for (int d = 0; d < 3; ++d)
                        fi[d] -= contribution[d];
                    if constexpr (Energy || Virial || soft_term<Term>) {
                        const acc_t w =
                            acc_t(0.5)
                            * acc_t(int(ai < n_owned) + int(aj < n_owned));
                        if constexpr (Energy)
                            e += w * acc_t(c.energy);
                        if constexpr (soft_term<Term>)
                            derivative += w * acc_t(c.derivative);
                        if constexpr (Virial) {
                            force_t fv = fr;
                            if constexpr (requires { c.fvirial; })
                                fv = c.fvirial;
                            v[0] += w * acc_t(fv * dx * dx);
                            v[1] += w * acc_t(fv * dy * dy);
                            v[2] += w * acc_t(fv * dz * dz);
                            v[3] += w * acc_t(fv * dx * dy);
                            v[4] += w * acc_t(fv * dx * dz);
                            v[5] += w * acc_t(fv * dy * dz);
                        }
                    }
                }
                // Send each contribution back to its original j lane. Tail
                // lanes and excluded pairs still reach every shuffle.
                const int source = (lane - step) & (kClusterSize - 1);
                for (int d = 0; d < 3; ++d)
                    fj[d] += warp::shuffle_converged(contribution[d], source);
            }
        }
        // Issue the six atomics now; their wraparound check runs after the
        // energy/virial reduction below.
        fixed_t* const columns[3] = {fx, fy, fz};
        const int row_i = ai < n_owned ? ai : -1;
        const int row_j = bj < n_owned ? bj : -1;
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            adds.add(d, columns[d], row_i, fi[d], fault);
            adds.add(3 + d, columns[d], row_j, fj[d], fault);
        }
    }
    if constexpr (Energy || Virial || soft_term<Term>)
        tally<Virial, kTileBlock, soft_term<Term>>(
            e, v, partial, partial_stride, chunk, derivative);
    adds.check(fault);
}

// The curvature walk of the same packed tiles (configurational
// temperature, `cuda/component/curvature_protocol.cuh`): per pair, with
// e = (r_i − r_j)/r and u = u_i − u_j, h = (U′/r) u + (U″ − U′/r)(e·u) e is
// added to (Hu)_i and subtracted from (Hu)_j, ∇²U to both Laplacians and
// 2 (∇²U)′ e to the Laplacian gradient of i (minus that of j), exactly
// `cpu::md::add_pair_curvature`. Pair math runs in force_t; each lane sums
// its I and J rows in FP64 and issues one atomic per row and field.
template <class Term, bool Ortho>
__global__
__launch_bounds__(kTileBlock, kTileMinBlocks) void cluster_tile_curvature(
    Term term, const pos_t* __restrict__ cx, const pos_t* __restrict__ cy,
    const pos_t* __restrict__ cz,
    const typename Term::Param* __restrict__ params,
    const int* __restrict__ index, const int* __restrict__ packed_ci,
    const int* __restrict__ packed_j, const std::uint32_t* __restrict__ masks,
    const int* __restrict__ tile_count, Box box_arg,
    const ClusterImage* __restrict__ images, force_t cut2, CurvatureRows rows) {
    using Param = typename Term::Param;
    constexpr int kFields = 7; // (Hu)xyz, ∇²U, (∇ Σ∇²U)xyz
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
    const int ai = index[si], bj = sj >= 0 ? index[sj] : -1;
    force_t ax = cx[si], ay = cy[si], az = cz[si];
    force_t bx = 0, by = 0, bz = 0;
    const Param pa = params[si];
    Param pb{};
    if (sj >= 0) {
        bx = cx[sj];
        by = cy[sj];
        bz = cz[sj];
        pb = params[sj];
    }
    const bool owned_i = ai >= 0 && ai < rows.n;
    const bool owned_j = bj >= 0 && bj < rows.n;
    const double ui[3] = {owned_i ? rows.ux[ai] : 0.0,
                          owned_i ? rows.uy[ai] : 0.0,
                          owned_i ? rows.uz[ai] : 0.0};
    const double ub[3] = {owned_j ? rows.ux[bj] : 0.0,
                          owned_j ? rows.uy[bj] : 0.0,
                          owned_j ? rows.uz[bj] : 0.0};
    const unsigned mask = masks[slot];
    if (!warp::any(mask != 0))
        return;
    bool single_copy = false;
    if constexpr (Ortho) {
        const ClusterImage image = images[ci];
        single_copy = image.single;
        if (single_copy) {
            wrap_to(ax, ay, az, image, box);
            if (bj >= 0)
                wrap_to(bx, by, bz, image, box);
        }
    }
    double acc_i[kFields] = {}, acc_j[kFields] = {};
    for (int step = 0; step < kClusterSize; ++step) {
        const int jlane = (lane + step) & (kClusterSize - 1);
        const int aj = warp::shuffle_converged(bj, jlane);
        force_t dx = warp::shuffle_converged(bx, jlane) - ax;
        force_t dy = warp::shuffle_converged(by, jlane) - ay;
        force_t dz = warp::shuffle_converged(bz, jlane) - az;
        const double du[3] = {ui[0] - warp::shuffle_converged(ub[0], jlane),
                              ui[1] - warp::shuffle_converged(ub[1], jlane),
                              ui[2] - warp::shuffle_converged(ub[2], jlane)};
        const Param pj = Term::shfl(pb, jlane);
        if constexpr (Ortho) {
            if (!single_copy) {
                dx -= box.cell[0] * nearbyint(dx * box.inv_l[0]);
                dy -= box.cell[4] * nearbyint(dy * box.inv_l[1]);
                dz -= box.cell[8] * nearbyint(dz * box.inv_l[2]);
            }
        } else {
            box.min_image(dx, dy, dz);
        }
        const force_t r2 = dx * dx + dy * dy + dz * dz;
        // Contribution to row i; row j takes −h, +∇²U, −gradient.
        double c[kFields] = {};
        if (ai >= 0 && aj >= 0 && ai != aj && (mask & warp::lane_bit(jlane))
            && r2 > 0 && r2 < cut2) {
            const tile::RadialCurvature k = term.curvature(r2, pa, pj);
            const double inv_r = 1.0 / sqrt(static_cast<double>(r2));
            // e = (r_i − r_j)/r; the tile holds d = r_j − r_i.
            const double e[3] = {-double(dx) * inv_r, -double(dy) * inv_r,
                                 -double(dz) * inv_r};
            const double eu = e[0] * du[0] + e[1] * du[1] + e[2] * du[2];
            const double radial = double(k.d1) * inv_r;
            const double along = (double(k.d2) - radial) * eu;
            for (int d = 0; d < 3; ++d) {
                c[d] = radial * du[d] + along * e[d];
                c[4 + d] = 2.0 * double(k.dlap) * e[d];
            }
            c[3] = double(k.lap);
            for (int d = 0; d < kFields; ++d)
                acc_i[d] += c[d];
        }
        const int source = (lane - step) & (kClusterSize - 1);
        for (int d = 0; d < kFields; ++d) {
            const double back = warp::shuffle_converged(c[d], source);
            acc_j[d] += d == 3 ? back : -back;
        }
    }
    double* const columns[kFields] = {rows.hx, rows.hy, rows.hz, rows.lap,
                                      rows.gx, rows.gy, rows.gz};
#pragma unroll
    for (int d = 0; d < kFields; ++d) {
        if (owned_i)
            atomicAdd(columns[d] + ai, acc_i[d]);
        if (owned_j)
            atomicAdd(columns[d] + bj, acc_j[d]);
    }
}

/// @brief Host side of the engine for one term: the packed tiles, the
///        slot-ordered parameters and the energy/virial partials of one
///        pair style, kept current by a hook in the neighbor rebuild.
template <class Term, bool OpenZ = false>
class ClusterTileEngine {
  public:
    ClusterTileEngine() = default;
    ClusterTileEngine(const ClusterTileEngine&) = delete;
    ClusterTileEngine& operator=(const ClusterTileEngine&) = delete;
    ~ClusterTileEngine() { destroy(); }

    /// @brief Size everything for the frame capacity and the neighbor
    ///        list's CSR reserve, and hook packing and the parameter gather
    ///        into every rebuild of that list. Re-callable.
    /// @param ctx Build context (the list must be built and published).
    /// @param term Term with its device parameter columns.
    /// @param extra_partials Partial slots reserved after the tiles for the
    ///        style's own correction pass.
    void build(const BuildContext& ctx, const Term& term, int extra_partials) {
        destroy();
        const PairList* list = ctx.runtime.md.pair_list;
        if (!list)
            throw std::invalid_argument(
                "cuda pair tile engine: build NeighborList before the pair "
                "style");
        if (!list->hooks)
            throw std::invalid_argument("cuda pair tile engine: the neighbor "
                                        "list publishes no rebuild hooks");
        list_ = list;
        term_ = term;
        fault_ = ctx.frame.force_fault;
        slots_ = ((ctx.frame.capacity() + (kClusterSize - 1)) / kClusterSize)
                 * kClusterSize;
        const int max_clusters = slots_ / kClusterSize;
        if (slots_)
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &params_, std::size_t(slots_) * sizeof(typename Term::Param)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packed_.valid, sizeof(int)));
        ATV_CUDA_CHECK(cudaMemset(packed_.valid, 0, sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &packed_.counts, (max_clusters + 1) * sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &packed_.offsets, (max_clusters + 1) * sizeof(int)));
        // No tile before the first rebuild packs some.
        ATV_CUDA_CHECK(
            cudaMemset(packed_.offsets, 0, (max_clusters + 1) * sizeof(int)));
        packed_.scan_bytes = packed_tiles_scan_bytes(max_clusters);
        if (packed_.scan_bytes)
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packed_.scan_temp,
                                                    packed_.scan_bytes));
        extra_ = extra_partials;
        size_tiles_();
        hooks_ = list->hooks;
        hooks_->add(
            this,
            [this](void* stream ATV_REBUILD_GATE_PARAM) {
                const auto s = static_cast<cudaStream_t>(stream);
                pack_tiles(*list_, packed_, fault_, s ATV_REBUILD_GATE_ARG);
                gather(s ATV_REBUILD_GATE_ARG);
            },
            // The list grew its CSR reserve after a capacity fault: the
            // packed tiles and partials follow it (recovery boundary).
            [this] {
                size_tiles_();
                ATV_CUDA_CHECK(cudaMemset(packed_.valid, 0, sizeof(int)));
            });
    }

    /// @brief Re-gather the slot parameters (an input edit changed them).
    void gather(cudaStream_t stream ATV_REBUILD_GATE_DEFAULT) const {
        const int slots = list_ ? list_->num_clusters * kClusterSize : 0;
        if (slots <= 0 || !params_)
            return;
        gather_tile_params<Term>
            <<<grid_size(slots), kDefaultBlock, 0, stream>>>(
                term_, list_->cl_orig_index, slots,
                params_ ATV_REBUILD_GATE_ARG);
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    /// @brief Enqueue the tile force of the step.
    /// @param ctx Launch context (the list of build() is the published one).
    /// @param cut2 Outer squared cutoff of the term [Å²].
    /// @param open_z Frame-order unwrapped coordinates for OpenZ tiles.
    template <bool Energy, bool Virial>
    void tiles(const LaunchContext& ctx, force_t cut2,
               const Term* live = nullptr,
               const pos_t* open_z = nullptr) const {
        const PairList* p = ctx.runtime.md.pair_list;
        if (p != list_ || p->hooks != hooks_)
            throw std::runtime_error("cuda pair tile engine: neighbor list "
                                     "replaced after pair build");
        if (p->num_clusters * kClusterSize > slots_)
            throw std::runtime_error(
                "cuda pair tile engine: Frame grew after build");
        if (!tile_slots_ || p->num_clusters == 0)
            return;
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        // Rebuild hooks run before pre_force, even on a rebuild step.
        if (ctx.runtime.md.dynamic_charges)
            gather(stream);
        auto& f = ctx.frame;
        const int n_owned = f.n_local();
        const auto& term = live ? *live : term_;
        auto fx = f.atoms.fx, fy = f.atoms.fy, fz = f.atoms.fz;
        if constexpr (requires { term.force_columns(fx, fy, fz); })
            term.force_columns(fx, fy, fz);
        auto run = [&](auto ortho) {
            constexpr bool O = decltype(ortho)::value;
            cluster_tile<Term, O, Energy, Virial, OpenZ>
                <<<tile_grid_, kTileBlock, 0, stream>>>(
                    term, p->cl_x, p->cl_y, p->cl_z, open_z, params_,
                    p->cl_orig_index, packed_.ci, packed_.j, packed_.masks,
                    tile_count_(), ctx.runtime.host_box, p->cl_image, cut2,
                    n_owned, f.row_counts, fx, fy, fz, f.force_fault, partial_,
                    partial_capacity_, ctx.runtime.opt.enabled);
        };
        if (ctx.runtime.host_box.ortho)
            run(std::true_type{});
        else
            run(std::false_type{});
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    /// @brief Enqueue the curvature walk of the step's tiles (the pairs of
    ///        `tiles()`): the term's `curvature()` accumulated into `rows`.
    /// @param ctx Launch context (the list of build() is the published one).
    /// @param cut2 Outer squared cutoff of the term [Å²].
    /// @param rows Device accumulators and the field u (frame-row indexed).
    void curvature(const LaunchContext& ctx, force_t cut2,
                   const CurvatureRows& rows) const {
        const PairList* p = ctx.runtime.md.pair_list;
        if (p != list_ || p->hooks != hooks_)
            throw std::runtime_error("cuda pair tile engine: neighbor list "
                                     "replaced after pair build");
        if (!tile_slots_ || p->num_clusters == 0)
            return;
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        auto run = [&](auto ortho) {
            constexpr bool O = decltype(ortho)::value;
            cluster_tile_curvature<Term, O>
                <<<tile_grid_, kTileBlock, 0, stream>>>(
                    term_, p->cl_x, p->cl_y, p->cl_z, params_, p->cl_orig_index,
                    packed_.ci, packed_.j, packed_.masks, tile_count_(),
                    ctx.runtime.host_box, p->cl_image, cut2, rows);
        };
        if (ctx.runtime.host_box.ortho)
            run(std::true_type{});
        else
            run(std::false_type{});
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    /// @brief Fold the tile partials and the extra slots into the frame.
    template <bool Energy, bool Virial>
    void reduce(const LaunchContext& ctx, EnergyTerm energy,
                acc_t* stress) const {
        acc_t* derivative = nullptr;
        if constexpr (soft_term<Term>) {
            // The final word after the eight planes belongs to this evaluator.
            // Clear it even when the new list has no live tiles.
            derivative = partial_ + std::size_t(8) * partial_capacity_;
            ATV_CUDA_CHECK(
                cudaMemsetAsync(derivative, 0, sizeof(acc_t),
                                static_cast<cudaStream_t>(ctx.runtime.stream)));
        }
        if constexpr (Energy || Virial || soft_term<Term>) {
            if (!partial_capacity_ || !list_ || list_->num_clusters == 0)
                return;
            reduce_partials<Energy, Virial, soft_term<Term>>
                <<<grid_size(partial_capacity_), kDefaultBlock, 0,
                   static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
                    partial_, tile_count_(), tile_slots_, extra_,
                    partial_capacity_, energy, stress, derivative,
                    ctx.runtime.opt.enabled);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }

    /// @brief Read the last soft derivative during end-of-run retrieval.
    acc_t derivative() const
        requires soft_term<Term>
    {
        acc_t value;
        ATV_CUDA_CHECK(cudaMemcpy(&value,
                                  partial_ + std::size_t(8) * partial_capacity_,
                                  sizeof(value), cudaMemcpyDeviceToHost));
        return value;
    }

    /// @brief Enqueue an uncorrected pair pass with the requested tallies.
    void compute(const LaunchContext& ctx, force_t cut2,
                 const Term* live = nullptr) const {
        auto run = [&]<bool E, bool V>() {
            tiles<E, V>(ctx, cut2, live);
            auto* scalars = ctx.frame.scalars;
            reduce<E, V>(ctx, energy_term(scalars, EnergyKind::Pair, E),
                         V ? &scalars->stress[0] : nullptr);
        };
        if (ctx.energy_requested) {
            if (ctx.stress_requested)
                run.template operator()<true, true>();
            else
                run.template operator()<true, false>();
        } else if (ctx.stress_requested)
            run.template operator()<false, true>();
        else
            run.template operator()<false, false>();
    }

    /// @brief Update the by-value kernel argument before launch or capture.
    void set_law(potentials::internal::BeutlerKernel law)
        requires soft_term<Term>
    {
        term_.law = law;
    }

    acc_t* partial() const { return partial_; }
    int partial_stride() const { return partial_capacity_; }
    /// First extra partial slot (after the tile reserve).
    int extra_offset() const { return tile_slots_; }

    /// @brief Packed tiles of the latest rebuild (synchronizes).
    int packed_tiles() const {
        if (!packed_.offsets || !list_)
            return 0;
        int count = 0;
        ATV_CUDA_CHECK(cudaMemcpy(&count, tile_count_(), sizeof(int),
                                  cudaMemcpyDeviceToHost));
        return count;
    }
    /// @brief CSR entries with an upper-triangle bit (synchronizes).
    int valid_tiles() const {
        if (!packed_.valid)
            return 0;
        int count = 0;
        ATV_CUDA_CHECK(cudaMemcpy(&count, packed_.valid, sizeof(int),
                                  cudaMemcpyDeviceToHost));
        return count;
    }

    /// @brief Detach the hook and free everything.
    void destroy() {
        if (hooks_)
            hooks_->remove(this);
        hooks_ = nullptr;
        list_ = nullptr;
        cudaFree(params_);
        cudaFree(partial_);
        cudaFree(packed_.counts);
        cudaFree(packed_.offsets);
        cudaFree(packed_.ci);
        cudaFree(packed_.j);
        cudaFree(packed_.masks);
        cudaFree(packed_.scan_temp);
        cudaFree(packed_.valid);
        params_ = nullptr;
        partial_ = nullptr;
        packed_ = {};
        slots_ = tile_slots_ = tile_grid_ = extra_ = partial_capacity_ = 0;
    }

  private:
    /// Size the packed tiles and the tile partials for the list's current
    /// CSR reserve (build, and again after the reserve grew). A row
    /// contributes at most 32 columns per CSR entry, hence its packed tile
    /// count cannot exceed its entry count: the CSR reserve bounds both.
    void size_tiles_() {
        cudaFree(packed_.ci);
        cudaFree(packed_.j);
        cudaFree(packed_.masks);
        cudaFree(partial_);
        packed_.ci = nullptr;
        packed_.j = nullptr;
        packed_.masks = nullptr;
        partial_ = nullptr;
        packed_.capacity = list_->cluster_pair_capacity;
        if (packed_.capacity) {
            const std::size_t cap = static_cast<std::size_t>(packed_.capacity);
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&packed_.ci, cap * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &packed_.j, cap * kClusterSize * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &packed_.masks, cap * kClusterSize * sizeof(std::uint32_t)));
        }
        tile_slots_ =
            static_cast<int>((static_cast<long long>(packed_.capacity)
                              + warp::subgroups_per_block(kTileBlock) - 1)
                             / warp::subgroups_per_block(kTileBlock));
        // One block per reserved chunk; blocks past the live (device) count
        // exit. A resident striding grid measured 15% slower on GH200.
        tile_grid_ = std::max(1, tile_slots_);
        partial_capacity_ = tile_slots_ + extra_;
        if (partial_capacity_ > 0 || soft_term<Term>)
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &partial_,
                (std::size_t(partial_capacity_) * (soft_term<Term> ? 8 : 7)
                 + int(soft_term<Term>))
                    * sizeof(acc_t)));
    }
    const int* tile_count_() const {
        return packed_.offsets + list_->num_clusters;
    }

    const PairList* list_ = nullptr;
    RebuildHooks* hooks_ = nullptr;
    Term term_{};
    ForceFault* fault_ = nullptr;
    typename Term::Param* params_ = nullptr;
    PackedTileWorkspace packed_{};
    acc_t* partial_ =
        nullptr; ///< Energy, six virials, optional derivative plane and total.
    int slots_ = 0;
    int tile_slots_ = 0;
    int tile_grid_ = 0;
    int extra_ = 0;
    int partial_capacity_ = 0;
};

} // namespace
} // namespace ATV::cuda::internal
