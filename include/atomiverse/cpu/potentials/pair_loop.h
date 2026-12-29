/// @file cpu/potentials/pair_loop.h
/// @brief `PairLoop` — the one CPU half-list pair traversal.
///
/// Every CPU pair style used to carry its own walk: CSR traversal, cutoff
/// test, Newton-third-law scatter, threaded force buffers, virial and
/// energy sums — and several were serial, with an O(N²) fallback when no
/// list was published. This header holds that walk once; a style owns a
/// `PairLoop` (it caches the row partition of the list it walks) and supplies
/// only the per-pair physics as a kernel:
///
/// @code{.cpp}
/// struct Kernel {
///     double cutoff_sq() const;                 // outer cutoff² [length²]
///     Row row(int i) const;                     // per-i state hoisted once
///     md::PairTerm operator()(const Row& ri, const md::PairSite& p,
///                             const md::PairChunk& chunk) const;
///     // optional, once per survivor chunk of row i (or the same with the
///     // survivors' partner rows `j[0..n)` before `n`, for per-pair
///     // coefficients):
///     void prepare(const Row& ri, const double* r2, int n,
///                  md::PairChunk& chunk) const;
///     // optional: rows that contribute nothing (e.g. q_i = 0)
///     bool skip(const Row& ri) const;
///     // optional: evaluate distinct coincident sites unless singular
///     bool singular_at_zero(int j) const;
///     // or, for pair-dependent coefficients and exclusions:
///     bool singular_at_zero(int i, int j) const;
///     // optional: walk rows [ii_begin, ii_end) of `rows` itself (a SIMD
///     // ket loop) instead of the generic survivor walk; adds their forces
///     // to `f` (i and every partner) and energy / virial to `acc`.
///     void walk(const md::PairRows& rows, int ii_begin, int ii_end,
///               md::ForceRows f, md::PairAcc& acc, bool do_force,
///               bool do_virial) const;
/// };
/// @endcode
///
/// A kernel returns `PairTerm`, or `PairTermX` when it also carries a style
/// extra (summed into `PairTotals::extra`, e.g. a soft-core dU/dλ) and a
/// virial force factor that differs from the force (DPD's thermostat forces
/// are not part of its virial).
///
/// `PairSite` carries the partner row `j`, the CSR slot `entry` of the pair
/// (for per-pair side tables such as special-bond tiers; −1 in the all-pairs
/// walk), the survivor index `k` within the current chunk (so `prepare` can
/// fill `chunk.a[k]` / `chunk.b[k]` with batched factors, e.g. the Ewald
/// erfc pair, `ewald_erfc.h`), `r2` (strictly inside `cutoff_sq()`)
/// and the separation `r_i − r_j`.
///
/// The walk (Newton on): geometry for a chunk of 512 neighbours is computed
/// branch-free, survivors are compacted in ascending order (totals accumulate
/// in list order), only they reach the kernel. The i-force is stored once per
/// row; the virial is summed only when stress is requested. Without a published
/// half list (single process only) the same kernel runs over all owned pairs
/// with minimum-image separations.
///
/// **Threads and determinism.** The rows are cut into chunks of balanced pair
/// count (`PairRowPartition`, rebuilt when the walked list changes); a list
/// whose pair count does not repay the team runs the single-thread direct
/// path, any other opens every thread (`device::team_for`). With one chunk
/// per thread, thread c runs chunk c; more chunks are handed out
/// dynamically. Either way every chunk scatters into its own `md::ForcePass`
/// slot and stores its own energy / virial partials, all combined in chunk
/// order: for a given thread count the result is bit-identical run to run,
/// whichever thread ran which chunk.
///
/// **Ghost partners.** Under a single-process halo every ghost row is a
/// periodic image of an owned row (`Context::md.image_owner`); the generic
/// walk then adds a ghost partner's force to its owner directly, so the
/// chunk buffers, their zeroing and the flush span the owned rows only and
/// the reverse halo pass has nothing left to fold for these styles.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/pair_partition.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu::md
{

/// @brief One pair's contribution: force on i is `fpair·(r_i − r_j)`.
struct PairTerm
{
    double fpair = 0.0;
    double energy = 0.0;
};

/// @brief `PairTerm` plus a style extra and the force factor the virial
///        takes (`fvirial`, in place of `fpair`).
struct PairTermX
{
    double fpair = 0.0;
    double energy = 0.0;
    double extra = 0.0;
    double fvirial = 0.0;
};

/// @brief One surviving pair as the kernel sees it.
struct PairSite
{
    int j;             ///< partner row
    int entry;         ///< CSR slot of the pair in the walked list (−1: all pairs)
    int k;             ///< survivor index within the current chunk
    double r2;         ///< |r_i − r_j|², inside the cutoff, nonzero by default
    double dx, dy, dz; ///< r_i − r_j
};

/// @brief Survivors per chunk; a chunk and its scratch stay L1-resident.
inline constexpr int kPairChunk = 512;

/// @brief Per-chunk batch scratch a kernel's `prepare` may fill; padded so
///        SIMD batches may run past the last survivor.
struct PairChunk
{
    alignas(64) double a[kPairChunk + 16];
    alignas(64) double b[kPairChunk + 16];
};

/// @brief Energy and virial one `PairLoop::run` accumulated (forces went
///        to the frame / the shared chunk buffers).
struct PairTotals
{
    double energy = 0.0;
    Voigt6 virial;
    double extra = 0.0;

    /// @brief Add this walk's energy and requested virial to the frame.
    /// @param ctx Launch context for the accumulating frame.
    void flush_to(const LaunchContext& ctx) const
    {
        auto& meta = ctx.frame.meta;
        meta.get(kEnergy) += energy;
        meta.get(kEnergyPair) += energy;
        if (ctx.stress_requested)
            virial.flush_to(meta.get(kStress));
    }
};

/// @brief A chunk's running energy and virial, for kernels that `walk`
///        their rows themselves.
struct PairAcc
{
    double energy = 0.0;
    Voigt6 virial;
};

/// @brief A half list as `PairLoop` walks it: the published `PairList` or a
///        style's filtered copy of it. `source` + `version` identify it for
///        the cached row partition.
struct PairRows
{
    int inum;
    const int* ilist;
    const int* numneigh;
    const int* firstneigh;
    const int* neighbors;
    const void* source;
    unsigned long long version;

    static PairRows of(const PairList& pl)
    {
        return {pl.inum, pl.ilist.data(), pl.numneigh.data(), pl.firstneigh.data(), pl.neighbors.data(),
                &pl,     pl.version};
    }
};

/// @brief Kernel for a radial pair potential that depends on r² alone:
///        `term(r2)` returns the `PairTerm` (use with CTAD,
///        `md::RadialKernel{cutoff_sq, [&](double r2) { ... }}`).
template <class Term>
struct RadialKernel
{
    double rc_sq;
    Term term;

    [[nodiscard]] double cutoff_sq() const { return rc_sq; }
    [[nodiscard]] int row(int /*unused*/) const { return 0; }
    PairTerm operator()(int /*unused*/, const PairSite& p, const PairChunk& /*unused*/) const { return term(p.r2); }
};

class PairLoop
{
  public:
    /// @brief Select an optional half list only if it covers the interaction.
    /// @param ctx Launch context with the published list.
    /// @param cutoff_sq Required squared cutoff in run length units squared.
    /// @return The covering list, or null for a minimum-image walk.
    static const PairList* covering_list(const LaunchContext& ctx, double cutoff_sq)
    {
        const auto* list = ctx.runtime.md.pair_list;
        return list && list->cutoff * list->cutoff >= cutoff_sq ? list : nullptr;
    }

    /// @brief Evaluate a single-type radial law and accumulate its totals.
    /// @param ctx Launch context with force and stress requests.
    /// @param cutoff Interaction radius in run length units.
    /// @param law Unmasked radial force and energy kernel.
    /// @param style Style name for decomposition errors.
    template <class Law>
    void run_radial(const LaunchContext& ctx, double cutoff, const Law& law, const char* style)
    {
        const auto term = [&](double r2) {
            const auto c = law.raw(r2);
            return PairTerm{c.fpair, c.energy};
        };
        run(ctx, RadialKernel{cutoff * cutoff, term}, style).flush_to(ctx);
    }

    /// @brief Walk a covering half list or every owned pair on a single rank.
    /// @param ctx Launch context with force and stress requests.
    /// @param kernel Per-pair physics.
    /// @param style Style name for error messages.
    /// @return Accumulated pair totals.
    template <class Kernel>
    PairTotals run(const LaunchContext& ctx, const Kernel& kernel, const char* style)
    {
        if (const auto* pairs = covering_list(ctx, kernel.cutoff_sq()))
            return run(ctx, PairRows::of(*pairs), kernel);
        if (multi_rank_dd(ctx.runtime))
        {
            throw std::runtime_error(std::string(style) + ": spatial decomposition requires a "
                                                          "covering half neighbor list");
        }
        return all_pairs_(ctx, kernel);
    }

    /// @brief Walk `rows` (the published list or a style's filtered copy).
    template <class Kernel>
    PairTotals run(const LaunchContext& ctx, const PairRows& rows, const Kernel& kernel);

    /// @brief Reset the partition and reserve shared force buffers.
    /// @param ctx Build context with the frame capacity and optional arena.
    void build(const BuildContext& ctx)
    {
        reset();
        int n_threads = 1;
#ifdef _OPENMP
        n_threads = omp_get_max_threads();
#endif
        if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
            arena->reserve(n_threads, ctx.frame.capacity());
    }

    /// @brief Forget the cached partition (a style's `build` / `destroy`).
    void reset() noexcept { source_ = nullptr; }

  private:
    // Only kernels opting in can see zero distance. Report a singular
    // endpoint after the team joins, never throw inside an OpenMP region.
    template <class K>
    static bool skip_zero_(const K& kernel, int i, int j, bool& singular)
    {
        if (i == j)
            return true;
        bool hard = false;
        if constexpr (requires { kernel.singular_at_zero(i, j); })
        {
            hard = kernel.singular_at_zero(i, j);
        }
        else if constexpr (requires { kernel.singular_at_zero(j); })
        {
            hard = kernel.singular_at_zero(j);
        }
        else
        {
            return true;
        }
        singular |= hard;
        return hard;
    }

    // Row types are spelled through declval, not through the parameter `k`:
    // nvcc's front end (cudafe++) asserts on a requires-parameter whose type
    // names an earlier parameter, and CUDA translation units include this.
    template <class K>
    using row_t_ = decltype(std::declval<const K&>().row(0));
    template <class K>
    static constexpr bool has_prepare_ =
        requires(const K& k, const row_t_<K>& r, const double* p, PairChunk& c) { k.prepare(r, p, 0, c); };
    template <class K>
    static constexpr bool has_prepare_rows_ = requires(const K& k, const row_t_<K>& r, const double* p, const int* j,
                                                       PairChunk& c) { k.prepare(r, p, j, 0, c); };
    template <class K>
    static constexpr bool has_skip_ = requires(const K& k, const row_t_<K>& r) { k.skip(r); };
    template <class K>
    static constexpr bool has_walk_ =
        requires(const K& k, const PairRows& L, ForceRows f, PairAcc& a) { k.walk(L, 0, 0, f, a, true, true); };
    template <class K>
    static constexpr bool extended_ =
        std::is_same_v<decltype(std::declval<const K&>()(
                           std::declval<const decltype(std::declval<const K&>().row(0))&>(),
                           std::declval<const PairSite&>(), std::declval<const PairChunk&>())),
                       PairTermX>;

    template <class Kernel>
    PairTotals all_pairs_(const LaunchContext& ctx, const Kernel& kernel);

    PairRowPartition partition_;
    const void* source_ = nullptr;
    unsigned long long version_ = 0;
};

template <class Kernel>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one parallel loop over the pair rows; its steps share the chunk buffers
PairTotals PairLoop::run(const LaunchContext& ctx, const PairRows& rows, const Kernel& kernel_in)
{
    Frame& f = ctx.frame;
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const int* __restrict ilist = rows.ilist;
    const int* __restrict numneigh = rows.numneigh;
    const int* __restrict firstneigh = rows.firstneigh;
    const int* __restrict neighbors = rows.neighbors;
    const double rc_sq = kernel_in.cutoff_sq();
    const bool do_force = ctx.forces_requested;
    const bool do_virial = ctx.stress_requested;

    if (source_ != rows.source || version_ != rows.version)
    {
        partition_.rebuild(rows.inum, ilist, numneigh, firstneigh, neighbors);
        source_ = rows.source;
        version_ = rows.version;
    }
    ForcePass forces(ctx);
    // A single-process halo makes every ghost an image of an owned row: a
    // partner's force then goes straight to its owner, and the chunk
    // buffers span the owned rows only instead of every listed ghost (a
    // small box with a long cutoff has several ghosts per atom). A kernel
    // that walks its rows itself scatters to the listed rows.
    const int* __restrict owner = nullptr;
    if constexpr (!has_walk_<Kernel>)
    {
        if (ctx.runtime.md.image_owner != nullptr && ctx.runtime.md.image_owner_rows == f.n_total())
            owner = ctx.runtime.md.image_owner;
    }
    // Rows past the list's highest reference receive nothing.
    const int n_rows = owner != nullptr ? f.nlocal() : std::min(partition_.n_touch(), force_count(ctx));
    const int team = PairRowPartition::team_for(partition_.total(), n_rows, forces.team());
    const int n_chunks = PairRowPartition::chunks_for(partition_.total(), n_rows, team);
    forces.open(team, n_chunks, n_rows);
    const PairRowPartition& part = partition_;
    int next_chunk = 0; // dynamic pickup counter (more chunks than threads)

    bool singular = false;
#pragma omp parallel num_threads(team) if (team > 1) reduction(|| : singular)
    // NOLINTNEXTLINE(openmp-exception-escape): the scratch was reserved before the region, so nothing allocates
    {
        // A private copy: force stores cannot alias its coefficients, so
        // they stay in registers across the scatter.
        const Kernel kernel = kernel_in;
        alignas(64) double dxb[kPairChunk];
        alignas(64) double dyb[kPairChunk];
        alignas(64) double dzb[kPairChunk];
        alignas(64) double r2b[kPairChunk];
        alignas(64) int surv[kPairChunk];
        alignas(64) double r2s[kPairChunk + 16];
        alignas(64) int js[kPairChunk];
        PairChunk chunk; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path

        int rank = 0;
        int size = 1;
#ifdef _OPENMP
        rank = omp_get_thread_num();
        size = omp_get_num_threads();
#endif
        // One chunk per thread: thread c runs chunk c, so chunk c (and its
        // force buffer) stays on thread c across styles and steps; dynamic
        // pickup would only move buffers between cores, with no slack to
        // balance. More chunks than threads are picked up dynamically. The
        // body stays inline (no per-chunk closure), so the scratch arrays
        // stay private locals the force stores cannot alias.
        const bool own = n_chunks == size;
        const auto pickup = [&next_chunk] {
            int c = 0;
#pragma omp atomic capture
            c = next_chunk++;
            return c;
        };
        for (int c = own ? rank : pickup(); c < n_chunks; c = own ? n_chunks : pickup())
        {
            const ForceRows tf = forces.rows(c);
            double energy = 0.0;
            double extra = 0.0;
            double v_xx = 0;
            double v_yy = 0;
            double v_zz = 0;
            double v_xy = 0;
            double v_xz = 0;
            double v_yz = 0;
            const auto [ii_begin, ii_end] = part.range(c, n_chunks);
            if constexpr (has_walk_<Kernel>)
            {
                PairAcc acc;
                kernel.walk(rows, ii_begin, ii_end, tf, acc, do_force, do_virial);
                forces.store(c, acc.energy, acc.virial);
                continue;
            }
            for (int ii = ii_begin; ii < ii_end; ++ii)
            {
                const int i = ilist[ii];
                const auto ri = kernel.row(i);
                if constexpr (has_skip_<Kernel>)
                {
                    if (kernel.skip(ri))
                        continue;
                }
                const int jnum = numneigh[i];
                const int off = firstneigh[i];
                const double xi = x[i];
                const double yi = y[i];
                const double zi = z[i];
                double fi_x = 0;
                double fi_y = 0;
                double fi_z = 0;
                for (int base = 0; base < jnum; base += kPairChunk)
                {
                    const int nc = std::min(kPairChunk, jnum - base);
                    // Halo-resolved rows carry their own image: plain
                    // differences, no minimum image.
                    for (int t = 0; t < nc; ++t)
                    {
                        const int j = neighbors[off + base + t];
                        const double dx = xi - x[j];
                        const double dy = yi - y[j];
                        const double dz = zi - z[j];
                        dxb[t] = dx;
                        dyb[t] = dy;
                        dzb[t] = dz;
                        r2b[t] = dx * dx + dy * dy + dz * dz;
                    }
                    // Ascending compaction keeps list order.
                    int ns = 0;
                    for (int t = 0; t < nc; ++t)
                    {
                        const double r2 = r2b[t];
                        surv[ns] = t;
                        r2s[ns] = r2;
                        const bool skip = r2 == 0.0 && skip_zero_(kernel, i, neighbors[off + base + t], singular);
                        ns += !(r2 >= rc_sq || skip);
                    }
                    if constexpr (has_prepare_<Kernel> || has_prepare_rows_<Kernel>)
                    {
                        // Harmless padding for batch tails; never read back.
                        for (int p = ns; p < ns + 16; ++p)
                            r2s[p] = 1.0;
                        if constexpr (has_prepare_rows_<Kernel>)
                        {
                            for (int k = 0; k < ns; ++k)
                                js[k] = neighbors[off + base + surv[k]];
                            if (ns > 0)
                                kernel.prepare(ri, r2s, js, ns, chunk);
                        }
                        else if (ns > 0)
                        {
                            kernel.prepare(ri, r2s, ns, chunk);
                        }
                    }
                    for (int k = 0; k < ns; ++k)
                    {
                        const int slot = surv[k];
                        const int entry = off + base + slot;
                        const int j = neighbors[entry];
                        const double dx = dxb[slot];
                        const double dy = dyb[slot];
                        const double dz = dzb[slot];
                        const auto term = kernel(ri, PairSite{j, entry, k, r2b[slot], dx, dy, dz}, chunk);
                        if constexpr (extended_<Kernel>)
                        {
                            if (term.fpair == 0.0 && term.energy == 0.0 && term.extra == 0.0 && term.fvirial == 0.0)
                                continue;
                            extra += term.extra;
                        }
                        else
                        {
                            if (term.fpair == 0.0 && term.energy == 0.0)
                                continue;
                        }
                        const double fxp = dx * term.fpair;
                        const double fyp = dy * term.fpair;
                        const double fzp = dz * term.fpair;
                        fi_x += fxp;
                        fi_y += fyp;
                        fi_z += fzp;
                        if (do_force)
                        {
                            const int target = owner != nullptr ? owner[j] : j;
                            tf.fx[target] -= fxp;
                            tf.fy[target] -= fyp;
                            tf.fz[target] -= fzp;
                        }
                        energy += term.energy;
                        if (do_virial)
                        {
                            double vx = fxp;
                            double vy = fyp;
                            double vz = fzp;
                            if constexpr (extended_<Kernel>)
                            {
                                vx = dx * term.fvirial;
                                vy = dy * term.fvirial;
                                vz = dz * term.fvirial;
                            }
                            v_xx += dx * vx;
                            v_yy += dy * vy;
                            v_zz += dz * vz;
                            v_xy += dx * vy;
                            v_xz += dx * vz;
                            v_yz += dy * vz;
                        }
                    }
                }
                if (do_force)
                {
                    const int is = owner != nullptr ? owner[i] : i;
                    tf.fx[is] += fi_x;
                    tf.fy[is] += fi_y;
                    tf.fz[is] += fi_z;
                }
            }
            forces.store(c, energy, Voigt6{{v_xx, v_yy, v_zz, v_xy, v_xz, v_yz}}, extra);
        }
    }
    if (singular)
        throw std::runtime_error("singular pair interaction at coincident sites");
    return {forces.energy(), forces.virial(), forces.extra()};
}

/// No list (single process): every owned pair once, minimum image. Rows are
/// cut so every chunk holds about the same number of the n(n−1)/2 pairs.
template <class Kernel>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one parallel loop over the pairs; its steps share the chunk buffers
PairTotals PairLoop::all_pairs_(const LaunchContext& ctx, const Kernel& kernel_in)
{
    Frame& f = ctx.frame;
    const int n = f.nlocal();
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const double rc_sq = kernel_in.cutoff_sq();
    const bool do_force = ctx.forces_requested;
    const bool do_virial = ctx.stress_requested;

    // Pairs of rows [0, i): i·n − i(i+1)/2.
    const auto before = [n](std::int64_t i) { return i * n - i * (i + 1) / 2; };
    const std::int64_t total = before(n);
    ForcePass forces(ctx);
    const int team = PairRowPartition::team_for(total, n, forces.team());
    const int n_chunks = PairRowPartition::chunks_for(total, n, team);
    forces.open(team, n_chunks, n);
    const auto cut = [&](int c) {
        if (c <= 0)
            return 0;
        if (c >= n_chunks)
            return n;
        const std::int64_t target = total * c / n_chunks;
        int lo = 0;
        int hi = n;
        while (lo < hi)
        {
            const int mid = (lo + hi) / 2;
            if (before(mid) < target)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        return lo;
    };

    bool singular = false;
#pragma omp parallel num_threads(team) if (team > 1) reduction(|| : singular)
    {
        const Kernel kernel = kernel_in; // private copy, as in run()
        PairChunk chunk;                 // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
        double r2one[16];
        std::fill(r2one, r2one + 16, 1.0);
#pragma omp for schedule(dynamic, 1)
        for (int c = 0; c < n_chunks; ++c)
        // NOLINTNEXTLINE(openmp-exception-escape): the scratch was reserved before the region, so nothing allocates
        {
            const ForceRows tf = forces.rows(c);
            double energy = 0.0;
            double extra = 0.0;
            Voigt6 vir;
            const int i_end = cut(c + 1);
            for (int i = cut(c); i < i_end; ++i)
            {
                const auto ri = kernel.row(i);
                if constexpr (has_skip_<Kernel>)
                {
                    if (kernel.skip(ri))
                        continue;
                }
                for (int j = i + 1; j < n; ++j)
                {
                    double dx = x[i] - x[j];
                    double dy = y[i] - y[j];
                    double dz = z[i] - z[j];
                    f.box.min_image(dx, dy, dz);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= rc_sq || (r2 == 0.0 && skip_zero_(kernel, i, j, singular)))
                        continue;
                    if constexpr (has_prepare_rows_<Kernel>)
                    {
                        r2one[0] = r2;
                        kernel.prepare(ri, r2one, &j, 1, chunk);
                    }
                    else if constexpr (has_prepare_<Kernel>)
                    {
                        r2one[0] = r2;
                        kernel.prepare(ri, r2one, 1, chunk);
                    }
                    const auto term = kernel(ri, PairSite{j, -1, 0, r2, dx, dy, dz}, chunk);
                    const double fxp = dx * term.fpair;
                    const double fyp = dy * term.fpair;
                    const double fzp = dz * term.fpair;
                    if (do_force)
                    {
                        tf.fx[i] += fxp;
                        tf.fy[i] += fyp;
                        tf.fz[i] += fzp;
                        tf.fx[j] -= fxp;
                        tf.fy[j] -= fyp;
                        tf.fz[j] -= fzp;
                    }
                    energy += term.energy;
                    if constexpr (extended_<Kernel>)
                    {
                        extra += term.extra;
                        if (do_virial)
                            vir.add_pair(dx, dy, dz, dx * term.fvirial, dy * term.fvirial, dz * term.fvirial);
                    }
                    else
                    {
                        if (do_virial)
                            vir.add_pair(dx, dy, dz, fxp, fyp, fzp);
                    }
                }
            }
            forces.store(c, energy, vir, extra);
        }
    }
    if (singular)
        throw std::runtime_error("singular pair interaction at coincident sites");
    return {forces.energy(), forces.virial(), forces.extra()};
}

} // namespace ATV::cpu::md
