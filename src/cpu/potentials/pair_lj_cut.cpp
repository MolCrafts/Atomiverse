/// @file cpu/potentials/pair_lj_cut.cpp
/// @brief CPU PairLJCut — LJ 12-6 shifted, SIMD ket loop, OMP force reduction.
///
/// The tail correction (`core/lj_type_table.h`) adds etail/V to the energy and
/// ptail/V to the diagonal of the virial.

#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

// SIMD vector batch<double> for the LJ inner kernel (Track B.2). Linked
// directly to atomiverse via target_link_libraries; -march=native is already
// gated to CXX in the top-level CMakeLists. We use the *default* architecture
// (NEON64 on Apple silicon, AVX2/AVX-512 on x86-64); on architectures without
// SIMD support the batch_t::size collapses to 1 and the loop degenerates into
// the scalar code path with no measurable overhead.
#include <xsimd/xsimd.hpp>

#include "atomiverse/cpu/frame/box_simd.h"

namespace ATV::cpu
{

PairLJCut::PairLJCut(double epsilon, double sigma, double cutoff)
    : Pair(static_cast<AccReal>(cutoff)), epsilon_(epsilon), sigma_(sigma),
      sigma6_(sigma * sigma * sigma * sigma * sigma * sigma), cutoff_sq_(cutoff * cutoff)
{
    // Compute V_shift = V(r_cutoff). The base's cutoff holds the
    // canonical Å value; the derived caches (cutoff_sq_, v_shift_,
    // sigma6_) are computed once from it.
    double r2inv = static_cast<double>(1) / cutoff_sq_;
    double r6inv = r2inv * r2inv * r2inv * sigma6_;
    v_shift_ = static_cast<double>(4) * epsilon_ * (r6inv * r6inv - r6inv);
}

PairLJCut::PairLJCut(std::vector<LJTypeCoeff> coeffs, double cutoff, LJCutMix mix)
    : Pair(static_cast<AccReal>(cutoff)), epsilon_(0.0), sigma_(0.0), mix_(mix)
{
    if (cutoff <= 0.0)
        throw std::invalid_argument("PairLJCut: cutoff must be positive");
    if (coeffs.empty())
    {
        throw std::invalid_argument("PairLJCut: the per-type constructor needs at least one "
                                    "coefficient. There "
                                    "is no system-wide epsilon/sigma to fall back on, deliberately.");
    }

    // epsilon_/sigma_ are never read on this path — every coefficient comes from the
    // table. But the cutoff-derived caches ARE read by the hot loop, and a constructor
    // establishes EVERY invariant of the object, not just the ones it is thinking
    // about. (Leaving cutoff_sq_ at zero made `r2 >= rc_sq` true for every pair, so the
    // kernel silently computed nothing and every energy came back exactly 0.0.)
    sigma6_ = 0.0;
    v_shift_ = 0.0;
    refresh_cutoff_(table_.emplace(std::move(coeffs), cutoff));
}

void PairLJCut::refresh_cutoff_(const LJTypeTable& table)
{
    // The largest per-pair cutoff. The neighbor list must cover it; the hot
    // loop's outer test uses it before the per-pair one.
    const double rc = table.max_cutoff();
    set_pair_cutoff_(static_cast<AccReal>(rc));
    cutoff_sq_ = rc * rc;
}

void PairLJCut::set_type_coeff(const LJTypeCoeff& row)
{
    if (!table_)
    {
        throw std::logic_error("PairLJCut::set_type_coeff: this PairLJCut was built with a single "
                               "epsilon/sigma and has no type table. Construct it from a "
                               "coefficient list "
                               "instead.");
    }
    table_->set_coeff(row);
    refresh_cutoff_(*table_);
}

void PairLJCut::set_r4_attraction(std::vector<R4TypeCoeff> rows)
{
    if (!table_)
    {
        throw std::logic_error("PairLJCut::set_r4_attraction: this PairLJCut was built with a "
                               "single epsilon/sigma and has no type table; the r^-4 term is "
                               "per type pair. Construct it from a coefficient list instead.");
    }
    table_->set_r4(std::move(rows));
    refresh_cutoff_(*table_);
}

void PairLJCut::set_special_bonds(double s12, double s13, double s14)
{
    s12_ = s12;
    s13_ = s13;
    s14_ = s14;
}

void PairLJCut::set_tail_correction(bool on)
{
    tail_ = on;
    tail_ready_ = false;
}

void PairLJCut::set_compute_stress(bool on) { compute_stress_ = on; }

void PairLJCut::set_energy_shift(bool on) { energy_shift_ = on; }

void PairLJCut::build(const BuildContext& ctx)
{
    split_source_ = nullptr;
    loop_.reset();
    curvature_.reset();
    // No "did you remember to set coefficients?" check is needed: the per-type
    // constructor refuses an empty list, so a PairLJCut cannot exist in that state.
    // That is the point of moving the table into the constructor.
    if (table_)
    {
        // The kernel indexes the table by (type_i, type_j) of every pair, so
        // it must span every type the Frame carries. A type no coefficient
        // names is an unset pair like any other: it does not interact.
        const int* type = ctx.frame.span(kAtom_type);
        int max_type = -1;
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
        {
            if (type[i] < 0)
                throw std::runtime_error("PairLJCut: atom types must be >= 0 for a per-type table");
            max_type = std::max(max_type, type[i]);
        }
        table_->build(max_type + 1, energy_shift_, mix_);
        n_types_ = table_->n_types();
        // An explicit cross coefficient can activate a type with no diagonal.
        // Only the LJ-only SIMD walk uses this mask. The r^-4 walk has its
        // own cutoffs.
        active_lj_types_.resize(n_types_);
        auto first = table_->pairs().begin();
        // Compare the actual SIMD inputs, including unset and explicit cross
        // pairs. Equal mixing rules alone do not imply equal coefficients.
        constant_lj_ = std::ranges::all_of(table_->pairs(), [&ref = *first](const LJPairCoeff& c) {
            return c.lj1 == ref.lj1 && c.lj2 == ref.lj2 && c.lj3 == ref.lj3 && c.lj4 == ref.lj4 &&
                   c.cut_ljsq == ref.cut_ljsq && c.offset == ref.offset;
        });
        for (auto& active : active_lj_types_)
        {
            active = static_cast<unsigned char>(
                std::any_of(first, first + n_types_, [](const LJPairCoeff& c) { return c.cut_ljsq > 0; }));
            first += n_types_;
        }
    }
    types_source_ = nullptr;
    if (!table_)
    {
        const double r2inv = 1.0 / cutoff_sq_;
        const double r6inv = r2inv * r2inv * r2inv * sigma6_;
        v_shift_ = energy_shift_ ? 4.0 * epsilon_ * (r6inv * r6inv - r6inv) : 0.0;
    }
    // The tail's type counts belong to this build's Frame.
    tail_ready_ = false;
    special_.build(ctx.frame, s12_, s13_, s14_);
    // A short row has at most W-1 partners. Reserve once, outside launch.
    if (!table_ && !special_.has_fractional_weights())
    {
        const std::size_t capacity = ctx.frame.capacity();
        short_pairs_.reserve(capacity * (xsimd::batch<double>::size - 1));
        offsets_.reserve(capacity + 1);
        full_rows_.reserve(capacity);
        // Bound the additional CSR storage. Larger lists and halos
        // continue to use the provider's rows without allocating.
        inner_.numneigh.resize(capacity);
        inner_.firstneigh.resize(capacity);
        inner_.neighbors.reserve(64 * capacity);
        for (auto& axis : reference_)
            axis.reserve(2 * capacity);
    }
}

namespace
{

/// Per-pair physics: 12-6 with the per-pair cutoff and offset (per-type form),
/// the ATV r⁻⁴ term (`ATV::r4_attraction`) and the special weight of the walked
/// CSR slot.
struct LJCutKernel
{
    const int* type = nullptr;        ///< force-field types (per-type form)
    const LJPairCoeff* tab = nullptr; ///< (type_i, type_j) records; null on
                                      ///< the single-type form
    const double* scales = nullptr;   ///< per CSR slot; null: weight 1
    int ntypes = 0;
    double rc_sq = 0, sig6 = 0, eps4 = 0, eps24 = 0, vshift = 0;

    struct Row
    {
        std::size_t ti_base; ///< type_i · ntypes (per-type form)
    };

    [[nodiscard]] double cutoff_sq() const { return rc_sq; }

    [[nodiscard]] Row row(int i) const
    {
        return {tab ? static_cast<std::size_t>(type[i]) * static_cast<std::size_t>(ntypes) : 0};
    }

    [[nodiscard]] md::PairTerm uniform_term(double r2, double sc) const
    {
        const double r2inv = 1.0 / r2;
        const double r6inv = r2inv * r2inv * r2inv * sig6;
        const double fpair = sc * eps24 * r2inv * (2.0 * r6inv * r6inv - r6inv);
        const double epair = sc * (eps4 * (r6inv * r6inv - r6inv) - vshift);
        return {fpair, epair};
    }

    [[nodiscard]] md::PairTerm term(const Row& ri, int j, double sc, double r2) const
    {
        double fpair = 0;
        double epair = 0;
        if (tab)
        {
            // Table record of (type_i, type_j): its own LJ cutoff and offset,
            // plus the r^-4 term. A pair with no LJ site has cut_ljsq = 0 and
            // is skipped here, which is why an unset pair resolves to eps = 0
            // rather than silently falling back to the single-sigma value.
            const LJPairCoeff& c = tab[ri.ti_base + static_cast<std::size_t>(type[j])];
            fpair = 0.0;
            epair = 0.0;
            if (r2 < c.cut_ljsq)
            {
                const double r2inv = static_cast<double>(1) / r2;
                const double r6inv = r2inv * r2inv * r2inv;
                fpair = r2inv * r6inv * (c.lj1 * r6inv - c.lj2);
                epair = r6inv * (c.lj3 * r6inv - c.lj4) - c.offset;
            }
            if (r2 < c.r4_cutsq)
            {
                const R4Term<double> t = r4_attraction(r2, c.r4_a, c.r4_rc5inv, c.r4_e0);
                fpair += t.fpair;
                epair += t.energy;
            }
            fpair *= sc;
            epair *= sc;
        }
        else
        {
            return uniform_term(r2, sc);
        }
        return {fpair, epair};
    }

    md::PairTerm operator()(const Row& ri, const md::PairSite& p, const md::PairChunk& /*unused*/) const
    {
        return term(ri, p.j, scales ? scales[p.entry] : 1.0, p.r2);
    }
};

/// Cut LJ with its SIMD ket loop as the `md::PairLoop` row walk: the hoisted
/// single-type loop (with optional special weights), or the gathered loop
/// for a per-type table without r⁻⁴ rows, then the scalar tail.
///
/// SIMD inner loop: pack W=batch_t::size neighbors into vector registers and run distance,
/// cutoff, polynomial and force in SIMD. Excluded and out-of-cutoff lanes are masked to zero by a
/// lane select, without branches.
///
/// Forces are reduced per atom, energy and virial per chunk, with the scalar tails accumulated
/// separately.
struct LJCutSimdKernel : LJCutKernel
{
    const StorageReal* px = nullptr;
    const StorageReal* py = nullptr;
    const StorageReal* pz = nullptr;
    const std::uint8_t* active_lj_types = nullptr;
    bool constant_lj = false;

    const std::array<int, 2>* short_pairs = nullptr;
    const std::pair<std::size_t, int>* offsets = nullptr;
    const int* full_rows = nullptr;
    const PairList* inner = nullptr;

    [[nodiscard]] md::PairTerm masked_term(double r2, double weight = 1.0) const
    {
        auto t = uniform_term(r2, weight);
        const auto mask = -static_cast<std::uint64_t>(r2 < rc_sq);
        t.fpair = std::bit_cast<double>(std::bit_cast<std::uint64_t>(t.fpair) & mask);
        t.energy = std::bit_cast<double>(std::bit_cast<std::uint64_t>(t.energy) & mask);
        return t;
    }

    using Batch = xsimd::batch<double>;
    [[nodiscard]] std::pair<Batch, Batch> masked_term(Batch r2, Batch weight = Batch(1.)) const
    {
        const auto mask = r2 < Batch(rc_sq);
        // The reciprocal can run alongside the cutoff comparison. Masking
        // it zeros both radial powers, leaving only the energy shift to mask.
        const Batch inv = xsimd::select(mask, Batch(1.) / r2, Batch(0.));
        const Batch r6 = inv * inv * inv * Batch(sig6);
        const Batch force = weight * Batch(eps24) * inv * (Batch(2.) * r6 * r6 - r6);
        const Batch energy = weight * (Batch(eps4) * (r6 * r6 - r6) - Batch(vshift));
        return {force, xsimd::select(mask, energy, Batch(0.))};
    }

    void walk(const md::PairRows& L, int ii_begin, int ii_end, md::ForceRows rows, md::PairAcc& acc, bool do_forces,
              bool do_virial) const
    {
        if (do_forces)
        {
            if (do_virial)
            {
                walk_chunk<true, true>(L, ii_begin, ii_end, rows, acc);
            }
            else
            {
                walk_chunk<false, true>(L, ii_begin, ii_end, rows, acc);
            }
        }
        else if (do_virial)
        {
            walk_chunk<true, false>(L, ii_begin, ii_end, rows, acc);
        }
        else
        {
            walk_chunk<false, false>(L, ii_begin, ii_end, rows, acc);
        }
    }

    enum class Coefficients
    {
        Uniform,
        Weighted,
        Gather,
        Broadcast
    };

    template <bool Virial, bool Forces>
    void walk_chunk(const md::PairRows& L, int ii_begin, int ii_end, md::ForceRows rows, md::PairAcc& acc) const
    {
        if (tab)
        {
            if (constant_lj)
            {
                walk_rows<Virial, Forces, Coefficients::Broadcast>(L, ii_begin, ii_end, rows, acc);
            }
            else
            {
                walk_rows<Virial, Forces, Coefficients::Gather>(L, ii_begin, ii_end, rows, acc);
            }
            return;
        }
        // Fractional weights are contiguous in the filtered rows. With uniform
        // coefficients they need one vector load, no type-table gather.
        if (scales)
        {
            walk_rows<Virial, Forces, Coefficients::Weighted>(L, ii_begin, ii_end, rows, acc);
            return;
        }
        if (!offsets)
        {
            walk_rows<Virial, Forces, Coefficients::Uniform>(L, ii_begin, ii_end, rows, acc);
            return;
        }
        // Keep PairLoop's chunk ownership. Within each chunk, run full
        // rows together and stream the shorter rows as a single pair list.
        const auto [begin, first] = offsets[ii_begin];
        const auto [end, last] = offsets[ii_end];
        if (first != last)
        {
            auto full = inner ? md::PairRows::of(*inner) : L;
            full.ilist = full_rows;
            walk_rows<Virial, Forces, Coefficients::Uniform>(full, first, last, rows, acc);
        }
        double* __restrict fx_rows = rows.fx;
        double* __restrict fy_rows = rows.fy;
        double* __restrict fz_rows = rows.fz;
        // Batch across short rows. A centre can occur more than once in
        // a batch, so keep the Newton updates in pair order.
        constexpr auto W = Batch::size;
        Batch sum(0.);
        auto k = begin;
        for (; end - k >= W; k += W)
        {
            alignas(64) double dx[W];
            alignas(64) double dy[W];
            alignas(64) double dz[W];
            alignas(64) double scale[W];
            for (std::size_t lane = 0; lane < W; ++lane)
            {
                const auto [i, j] = short_pairs[k + lane];
                dx[lane] = static_cast<double>(px[i]) - px[j];
                dy[lane] = static_cast<double>(py[i]) - py[j];
                dz[lane] = static_cast<double>(pz[i]) - pz[j];
            }
            const Batch x = Batch::load_aligned(dx);
            const Batch y = Batch::load_aligned(dy);
            const Batch z = Batch::load_aligned(dz);
            const auto [force, energy] = masked_term(x * x + y * y + z * z);
            sum += energy;
            if constexpr (!Forces && !Virial)
                continue;
            force.store_aligned(scale);
            for (std::size_t lane = 0; lane < W; ++lane)
            {
                const auto [i, j] = short_pairs[k + lane];
                const double fx = scale[lane] * dx[lane];
                const double fy = scale[lane] * dy[lane];
                const double fz = scale[lane] * dz[lane];
                if constexpr (Forces)
                {
                    fx_rows[i] += fx;
                    fx_rows[j] -= fx;
                    fy_rows[i] += fy;
                    fy_rows[j] -= fy;
                    fz_rows[i] += fz;
                    fz_rows[j] -= fz;
                }
                if constexpr (Virial)
                    acc.virial.add_pair(dx[lane], dy[lane], dz[lane], fx, fy, fz);
            }
        }
        double energy = acc.energy + xsimd::reduce_add(sum);
        for (; k < end; ++k)
        {
            const auto [i, j] = short_pairs[k];
            const double dx = static_cast<double>(px[i]) - px[j];
            const double dy = static_cast<double>(py[i]) - py[j];
            const double dz = static_cast<double>(pz[i]) - pz[j];
            const auto t = masked_term(dx * dx + dy * dy + dz * dz);
            const double fx = t.fpair * dx;
            const double fy = t.fpair * dy;
            const double fz = t.fpair * dz;
            if constexpr (Forces)
            {
                fx_rows[i] += fx;
                fx_rows[j] -= fx;
                fy_rows[i] += fy;
                fy_rows[j] -= fy;
                fz_rows[i] += fz;
                fz_rows[j] -= fz;
            }
            if constexpr (Virial)
                acc.virial.add_pair(dx, dy, dz, fx, fy, fz);
            energy += t.energy;
        }
        acc.energy = energy;
    }

    // Dispatch once per chunk. A runtime guard inside the SIMD reduction
    // lost virial terms with GCC 14.3 at -O3 -march=native.
    template <bool Virial, bool Forces, Coefficients Mode>
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the pair rows
    void walk_rows(const md::PairRows& L, int ii_begin, int ii_end, md::ForceRows rows, md::PairAcc& acc) const
    {
        constexpr bool Constant = Mode == Coefficients::Broadcast;
        constexpr bool Gather = Mode == Coefficients::Gather || Constant;
        constexpr bool Weighted = Mode == Coefficients::Weighted;
        // Restrict-qualified locals: the scatter must not alias the
        // coordinates for the loads to stay hoisted.
        const StorageReal* __restrict x = px;
        const StorageReal* __restrict y = py;
        const StorageReal* __restrict z = pz;
        double* __restrict fx = rows.fx;
        double* __restrict fy = rows.fy;
        double* __restrict fz = rows.fz;
        using batch_t = xsimd::batch<double>;
        constexpr std::size_t W = batch_t::size;

        const batch_t v_one(1.0);
        const batch_t v_zero(0.0);

        // Stack-resident packing buffers reused per ket iteration.
        // alignas(64) keeps store_aligned legal on AVX-512 boxes; on NEON
        // 16-byte alignment suffices but 64 is cheap and harmless.
        alignas(64) double xj_buf[16];
        alignas(64) double yj_buf[16];
        alignas(64) double zj_buf[16];
        alignas(64) double fxp_buf[16];
        alignas(64) double fyp_buf[16];
        alignas(64) double fzp_buf[16];
        alignas(64) double r2_buf[16];
        alignas(64) double r6inv_buf[16];
        alignas(64) double lj1_buf[16];
        alignas(64) double lj2_buf[16];
        alignas(64) double lj3_buf[16];
        alignas(64) double lj4_buf[16];
        alignas(64) double offset_buf[16];
        alignas(64) double cutsq_buf[16];
        alignas(64) std::int32_t mask_buf[16];

        batch_t acc_vxx(0.0);
        batch_t acc_vyy(0.0);
        batch_t acc_vzz(0.0);
        batch_t acc_vxy(0.0);
        batch_t acc_vxz(0.0);
        batch_t acc_vyz(0.0);
        batch_t acc_e(0.0);

        for (int ii = ii_begin; ii < ii_end; ++ii)
        {
            const int i = L.ilist[ii];
            if constexpr (Gather)
            {
                if (!active_lj_types[type[i]])
                    continue;
            }
            const Row ri = Gather ? row(i) : Row{};
            const int jnum = L.numneigh[i];
            const int entry0 = L.firstneigh[i];
            const int* __restrict nb = L.neighbors + entry0;

            const double xi = x[i];
            const double yi = y[i];
            const double zi = z[i];
            const batch_t v_xi(xi);
            const batch_t v_yi(yi);
            const batch_t v_zi(zi);
            batch_t acc_fix(0.0);
            batch_t acc_fiy(0.0);
            batch_t acc_fiz(0.0);

            int jj = 0;
            // ── SIMD ket loop: W neighbors per iteration ────────────
            // Per-type coefficients use the gathered loop below.
            for (; !Gather && jj + static_cast<int>(W) <= jnum; jj += static_cast<int>(W))
            {
                // Manual gather: pack the next W neighbor coords into the
                // aligned stack buffers. j-indices are non-contiguous (NL
                // is a permutation), so a true SIMD gather instruction
                // would be needed for 1-cycle load -- on NEON64 there is
                // no double-precision gather, so the scalar-load loop is
                // the right thing here.
                for (std::size_t lane = 0; lane < W; ++lane)
                {
                    const int j = nb[jj + static_cast<int>(lane)];
                    xj_buf[lane] = x[j];
                    yj_buf[lane] = y[j];
                    zj_buf[lane] = z[j];
                }
                batch_t v_xj = batch_t::load_aligned(xj_buf);
                batch_t v_yj = batch_t::load_aligned(yj_buf);
                batch_t v_zj = batch_t::load_aligned(zj_buf);

                batch_t v_dx = v_xi - v_xj;
                batch_t v_dy = v_yi - v_yj;
                batch_t v_dz = v_zi - v_zj;
                const batch_t weight = Weighted ? batch_t::load_unaligned(scales + entry0 + jj) : v_one;
                const auto [v_fpair, v_epair] = masked_term(v_dx * v_dx + v_dy * v_dy + v_dz * v_dz, weight);
                batch_t v_fxp = v_fpair * v_dx;
                batch_t v_fyp = v_fpair * v_dy;
                batch_t v_fzp = v_fpair * v_dz;

                // i-force, virial and energy: whole-batch accumulation
                // (masked lanes contribute 0). Per-pair energy is masked so
                // out-of-cutoff lanes add nothing.
                acc_fix = acc_fix + v_fxp;
                acc_fiy = acc_fiy + v_fyp;
                acc_fiz = acc_fiz + v_fzp;
                if constexpr (Virial)
                {
                    acc_vxx = acc_vxx + v_dx * v_fxp;
                    acc_vyy = acc_vyy + v_dy * v_fyp;
                    acc_vzz = acc_vzz + v_dz * v_fzp;
                    acc_vxy = acc_vxy + v_dx * v_fyp;
                    acc_vxz = acc_vxz + v_dx * v_fzp;
                    acc_vyz = acc_vyz + v_dy * v_fzp;
                }
                acc_e += v_epair;

                // Newton 3rd-law scatter to j (random index) stays scalar;
                // masked lanes have fxp=0 so the subtract is a harmless no-op.
                v_fxp.store_aligned(fxp_buf);
                v_fyp.store_aligned(fyp_buf);
                v_fzp.store_aligned(fzp_buf);
                for (std::size_t lane = 0; lane < W; ++lane)
                {
                    const int j = nb[jj + static_cast<int>(lane)];
                    if constexpr (Forces)
                    {
                        fx[j] -= fxp_buf[lane];
                        fy[j] -= fyp_buf[lane];
                        fz[j] -= fzp_buf[lane];
                    }
                }
                (void)mask_buf;
                (void)r2_buf;
                (void)r6inv_buf;
            }

            // ── Gathered SIMD ket loop: per-type table and optional
            // special weights. Same arithmetic as the scalar tail below, W lanes at a
            // time: each lane's init_one record (lj1..lj4, offset, own LJ
            // cutoff) is gathered from the table row of type_i by type_j, and
            // its weight read from the filtered list (contiguous). Lanes
            // outside their pair's cutoff are masked to 0.
            const std::size_t g_row = ri.ti_base;
            for (; Gather && jj + static_cast<int>(W) <= jnum; jj += static_cast<int>(W))
            {
                for (std::size_t lane = 0; lane < W; ++lane)
                {
                    const int j = nb[jj + static_cast<int>(lane)];
                    xj_buf[lane] = x[j];
                    yj_buf[lane] = y[j];
                    zj_buf[lane] = z[j];
                    const LJPairCoeff& c = tab[Constant ? 0 : g_row + static_cast<std::size_t>(type[j])];
                    lj1_buf[lane] = c.lj1;
                    lj2_buf[lane] = c.lj2;
                    lj3_buf[lane] = c.lj3;
                    lj4_buf[lane] = c.lj4;
                    offset_buf[lane] = c.offset;
                    cutsq_buf[lane] = c.cut_ljsq;
                }
                const batch_t v_dx = v_xi - batch_t::load_aligned(xj_buf);
                const batch_t v_dy = v_yi - batch_t::load_aligned(yj_buf);
                const batch_t v_dz = v_zi - batch_t::load_aligned(zj_buf);
                const batch_t v_r2 = (v_dx * v_dx + v_dy * v_dy) + v_dz * v_dz;
                // A pair with no LJ site has cut_ljsq = 0: always masked.
                const auto mask = v_r2 < batch_t::load_aligned(cutsq_buf);
                const batch_t v_r2inv = v_one / xsimd::select(mask, v_r2, v_one);
                const batch_t v_sc = (scales != nullptr) ? batch_t::load_unaligned(scales + entry0 + jj) : v_one;

                const batch_t v_r6inv = (v_r2inv * v_r2inv) * v_r2inv;
                batch_t v_fpair =
                    (v_r2inv * v_r6inv) * (batch_t::load_aligned(lj1_buf) * v_r6inv - batch_t::load_aligned(lj2_buf));
                batch_t v_epair =
                    v_r6inv * (batch_t::load_aligned(lj3_buf) * v_r6inv - batch_t::load_aligned(lj4_buf)) -
                    batch_t::load_aligned(offset_buf);
                v_fpair = v_sc * v_fpair;
                v_epair = v_sc * v_epair;
                v_fpair = xsimd::select(mask, v_fpair, v_zero);
                const batch_t v_fxp = v_fpair * v_dx;
                const batch_t v_fyp = v_fpair * v_dy;
                const batch_t v_fzp = v_fpair * v_dz;
                acc_fix = acc_fix + v_fxp;
                acc_fiy = acc_fiy + v_fyp;
                acc_fiz = acc_fiz + v_fzp;
                if constexpr (Virial)
                {
                    acc_vxx = acc_vxx + v_dx * v_fxp;
                    acc_vyy = acc_vyy + v_dy * v_fyp;
                    acc_vzz = acc_vzz + v_dz * v_fzp;
                    acc_vxy = acc_vxy + v_dx * v_fyp;
                    acc_vxz = acc_vxz + v_dx * v_fzp;
                    acc_vyz = acc_vyz + v_dy * v_fzp;
                }
                acc_e = acc_e + xsimd::select(mask, v_epair, v_zero);
                v_fxp.store_aligned(fxp_buf);
                v_fyp.store_aligned(fyp_buf);
                v_fzp.store_aligned(fzp_buf);
                if constexpr (Forces)
                {
                    for (std::size_t lane = 0; lane < W; ++lane)
                    {
                        const int j = nb[jj + static_cast<int>(lane)];
                        fx[j] -= fxp_buf[lane];
                        fy[j] -= fyp_buf[lane];
                        fz[j] -= fzp_buf[lane];
                    }
                }
            }

            double fi_x = 0;
            double fi_y = 0;
            double fi_z = 0;
            // Rows shorter than one batch have only the scalar tail.
            if (jj != 0)
            {
                fi_x = xsimd::reduce_add(acc_fix);
                fi_y = xsimd::reduce_add(acc_fiy);
                fi_z = xsimd::reduce_add(acc_fiz);
            }

            // ── Scalar tail (last jnum % W neighbors) ──────────────
            for (; jj < jnum; ++jj)
            {
                const int j = nb[jj];
                const double dx = xi - x[j];
                const double dy = yi - y[j];
                const double dz = zi - z[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                md::PairTerm t;
                if constexpr (Gather)
                {
                    if (r2 >= rc_sq)
                        continue;
                    t = term(ri, j, scales ? scales[entry0 + jj] : 1.0, r2);
                }
                else
                {
                    // Short rows can spend the entire walk in the tail.
                    // Mask the uniform term as in the vector loop to avoid
                    // a hard-to-predict cutoff branch for every neighbor.
                    t = masked_term(r2, Weighted ? scales[entry0 + jj] : 1.0);
                }
                const double fxp = t.fpair * dx;
                const double fyp = t.fpair * dy;
                const double fzp = t.fpair * dz;
                fi_x += fxp;
                fi_y += fyp;
                fi_z += fzp;
                if constexpr (Forces)
                {
                    fx[j] -= fxp;
                    fy[j] -= fyp;
                    fz[j] -= fzp;
                }
                if constexpr (Virial)
                    acc.virial.add_pair(dx, dy, dz, fxp, fyp, fzp);
                acc.energy += t.energy;
            }
            if constexpr (Forces)
            {
                fx[i] += fi_x;
                fy[i] += fi_y;
                fz[i] += fi_z;
            }
        }
        acc.energy += xsimd::reduce_add(acc_e);
        if constexpr (Virial)
        {
            acc.virial.v[0] += xsimd::reduce_add(acc_vxx);
            acc.virial.v[1] += xsimd::reduce_add(acc_vyy);
            acc.virial.v[2] += xsimd::reduce_add(acc_vzz);
            acc.virial.v[3] += xsimd::reduce_add(acc_vxy);
            acc.virial.v[4] += xsimd::reduce_add(acc_vxz);
            acc.virial.v[5] += xsimd::reduce_add(acc_vyz);
        }
    }
};

} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): picks one hot loop by the terms that are switched on
void PairLJCut::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    if (!ctx.runtime.md.pair_list)
    {
        throw std::runtime_error("PairLJCut::compute: runtime.md.pair_list is null. Did you add a "
                                 "NeighborList component to the force phase ahead of LJ?");
    }
    const auto& pairs = *ctx.runtime.md.pair_list;
    const int n_force = cpu::force_count(ctx);
    // Rows (and with them types) change only at a neighbor rebuild. A type
    // outside the table, e.g. one an MC insertion introduced after build(),
    // would index past it; refuse it at the rebuild that brings it in.
    if (n_types_ > 0 && (types_source_ != &pairs || pairs.version != types_version_))
    {
        const int* type = f.span(kAtom_type);
        for (int i = 0; i < n_force; ++i)
        {
            if (type[i] < 0 || type[i] >= n_types_)
            {
                throw std::runtime_error("PairLJCut: atom type " + std::to_string(type[i]) +
                                         " is outside the coefficient table (types 0.." + std::to_string(n_types_ - 1) +
                                         "); name it in a coefficient before build()");
            }
        }
        types_source_ = &pairs;
        types_version_ = pairs.version;
    }

    // Skip the 6-component pair virial when no stress consumer is active (plain
    // NVE); forces/energy are unaffected.
    const bool do_virial = compute_stress_ && ctx.stress_requested;
    LaunchContext walk = ctx;
    walk.stress_requested = do_virial;

    const auto [rows, scales, direct] = special_.rows(f, pairs);

    // Only the per-type table indexes by the force-field type.
    const int* __restrict k_type = n_types_ > 0 ? f.span(kAtom_type).data() : nullptr;
    LJCutKernel base;
    base.type = k_type;
    base.tab = table_ ? table_->pairs().data() : nullptr;
    base.scales = scales;
    base.ntypes = n_types_;
    base.rc_sq = cutoff_sq_;
    base.sig6 = sigma6_;
    base.eps4 = static_cast<double>(4) * epsilon_;
    base.eps24 = static_cast<double>(24) * epsilon_;
    base.vshift = v_shift_;

    md::PairTotals sums;
    if (direct)
    {
        sums = loop_.run(walk, rows, internal::SpecialPairRows::Direct{base, special_.topology(f)});
    }
    else if (table_ && table_->has_r4())
    {
        // The r^-4 term has its own cutoff and formula per pair: the
        // generic survivor walk with the scalar kernel.
        sums = loop_.run(walk, rows, base);
    }
    else
    {
        LJCutSimdKernel simd{base};
        simd.active_lj_types = active_lj_types_.data();
        simd.constant_lj = constant_lj_;
        simd.px = f.span(kAtom_x);
        simd.py = f.span(kAtom_y);
        simd.pz = f.span(kAtom_z);
        // If the frame grew since build, keep walking the original CSR
        // until the next build rather than allocating during a force pass.
        constexpr auto width = xsimd::batch<double>::size;
        const auto nrows = static_cast<std::size_t>(rows.inum);
        if (!table_ && !special_.has_fractional_weights() && nrows <= full_rows_.capacity() &&
            nrows < offsets_.capacity() && nrows * (width - 1) <= short_pairs_.capacity())
        {
            const bool reuse = split_source_ == &pairs && split_version_ == pairs.version;
            if (!reuse)
            {
                for (auto& axis : reference_)
                    axis.clear();
                short_pairs_.clear();
                full_rows_.clear();
                offsets_.clear();
                offsets_.emplace_back(0, 0);
                for (std::size_t ii = 0; ii < nrows; ++ii)
                {
                    const int i = rows.ilist[ii];
                    const int count = rows.numneigh[i];
                    if (count >= static_cast<int>(width))
                    {
                        full_rows_.push_back(i);
                    }
                    else
                    {
                        for (int j = 0; j < count; ++j)
                            short_pairs_.push_back({i, rows.neighbors[rows.firstneigh[i] + j]});
                    }
                    offsets_.emplace_back(short_pairs_.size(), static_cast<int>(full_rows_.size()));
                }
                split_source_ = &pairs;
                split_version_ = pairs.version;
            }
            // Prune only full rows, after special exclusions. PairLoop still
            // partitions the outer rows. A discarded pair cannot enter rc
            // until at least one explicit endpoint moves half the buffer.
            const auto count = static_cast<std::size_t>(n_force);
            // Defer pruning until a second use so one-shot evaluations
            // never pay for building an additional neighbor list.
            if (reuse && !full_rows_.empty() && count <= reference_[0].capacity() &&
                f.nlocal() <= static_cast<int>(inner_.numneigh.size()) &&
                pairs.neighbors.size() <= inner_.neighbors.capacity())
            {
                const double buffer = 0.03 * pair_cutoff();
                bool refresh = reference_[0].size() != count;
                if (!refresh)
                {
                    double max_sq = 0;
#pragma omp simd reduction(max : max_sq)
                    for (int i = 0; i < n_force; ++i)
                    {
                        const double dx = static_cast<double>(simd.px[i]) - reference_[0][i];
                        const double dy = static_cast<double>(simd.py[i]) - reference_[1][i];
                        const double dz = static_cast<double>(simd.pz[i]) - reference_[2][i];
                        max_sq = std::max(max_sq, dx * dx + dy * dy + dz * dz);
                    }
                    // Leave rounding margin at the displacement boundary.
                    refresh = max_sq >= 0.24 * buffer * buffer;
                }
                if (refresh)
                {
                    const double radius = pair_cutoff() + buffer;
                    reference_[0].assign(simd.px, simd.px + count);
                    reference_[1].assign(simd.py, simd.py + count);
                    reference_[2].assign(simd.pz, simd.pz + count);
                    // The outer list bounds every write, even when the last candidate is rejected.
                    // Advance only for survivors to preserve pair order without a cutoff branch.
                    inner_.neighbors.resize(pairs.neighbors.size());
                    int cursor = 0;
                    for (int i : full_rows_)
                    {
                        const int start = cursor;
                        inner_.firstneigh[i] = start;
                        for (int k = 0; k < rows.numneigh[i]; ++k)
                        {
                            const int j = rows.neighbors[rows.firstneigh[i] + k];
                            const double dx = static_cast<double>(simd.px[i]) - simd.px[j];
                            const double dy = static_cast<double>(simd.py[i]) - simd.py[j];
                            const double dz = static_cast<double>(simd.pz[i]) - simd.pz[j];
                            inner_.neighbors[cursor] = j;
                            cursor += static_cast<int>(!(dx * dx + dy * dy + dz * dz > radius * radius));
                        }
                        inner_.numneigh[i] = cursor - start;
                    }
                }
                simd.inner = &inner_;
            }
            simd.short_pairs = short_pairs_.data();
            simd.offsets = offsets_.data();
            simd.full_rows = full_rows_.data();
        }
        sums = loop_.run(walk, rows, simd);
    }
    const double energy_total = sums.energy;

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyPair) += energy_total;
    if (do_virial)
        sums.virial.flush_to(f.meta.get(kStress));

    // ── LJ tail correction ───────────────── A global constant over the fixed
    // type counts: it lands on the first rank only (the energy/virial
    // reductions sum ranks). The volume is read every step because barostats
    // move the cell.
    if (tail_)
    {
#ifdef ATV_HAS_MPI
        const bool mpi = cpu::multi_rank_dd(ctx.runtime);
#else
        const bool mpi = false;
#endif
        if (!tail_ready_)
        {
            const int n_owned = f.nlocal();
            LJTail t;
            if (table_)
            {
                std::vector<double> cnt(static_cast<std::size_t>(n_types_), 0.0);
                for (int i = 0; i < n_owned; ++i)
                    cnt[static_cast<std::size_t>(k_type[i])] += 1.0;
#ifdef ATV_HAS_MPI
                if (mpi)
                    MPI_Allreduce(MPI_IN_PLACE, cnt.data(), n_types_, MPI_DOUBLE, MPI_SUM,
                                  ctx.runtime.md.dd->cart_comm);
#endif
                t = table_->tail(cnt);
            }
            else
            {
                // Single-type form: every atom is the one LJ type.
                auto n = static_cast<double>(n_owned);
#ifdef ATV_HAS_MPI
                if (mpi)
                    MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_DOUBLE, MPI_SUM, ctx.runtime.md.dd->cart_comm);
#endif
                t = lj_tail_pair(epsilon_, sigma_, std::sqrt(cutoff_sq_), n, n);
            }
            etail_pref_ = t.energy;
            ptail_pref_ = t.virial;
            tail_ready_ = true;
        }
        const bool first_rank = !mpi || ctx.runtime.mpi_rank == 0;
        if (first_rank)
        {
            const double vol = f.box.volume();
            f.meta.get(kEnergy) += etail_pref_ / vol;
            f.meta.get(kEnergyPair) += etail_pref_ / vol;
            if (do_virial)
            {
                for (int d = 0; d < 3; ++d)
                    f.meta.get(kStress)[d] += ptail_pref_ / vol;
            }
        }
    }
}

CurvatureSource* PairLJCut::as_curvature_source()
{
    if (table_ && table_->has_r4())
        throw std::runtime_error("PairLJCut: remove the r^-4 attraction to use configurational temperature");
    return this;
}

void PairLJCut::add_curvature(const LaunchContext& ctx, const CurvatureRows& rows)
{
    as_curvature_source(); // Also guard direct calls outside driver negotiation.
    const auto& list = md::PairLoop::covering_list(ctx, cutoff_sq_, "PairLJCut");
    const auto view = special_.rows(ctx.frame, list);

    struct Kernel
    {
        const LJTypeTable* table;
        const int* type;
        double rc_sq, lj1, lj2;
        const double* scales;
        std::optional<decltype(special_.topology(ctx.frame))> topology;

        [[nodiscard]] double cutoff_sq() const { return rc_sq; }
        [[nodiscard]] int row(int i) const { return i; }

        md::RadialCurvature operator()(int i, const md::PairSite& p, const md::CurvatureChunk& chunk) const
        {
            const double weight = topology ? topology->scale(i, p.j) : (scales ? scales[p.entry] : 1.0);
            if (weight == 0.0)
                return {};
            const auto* c = table ? &(*table)(type[i], type[p.j]) : nullptr;
            if (c && p.r2 >= c->cut_ljsq)
                return {};

            // a and b are the two contributions to -phi'/r before subtraction.
            // Each inverse power r^-n contributes (n-1) times that amount
            // to the radial Laplacian, which scales as r^-(n+2).
            const double inv2 = 1.0 / p.r2;
            const double inv6 = inv2 * inv2 * inv2;
            const double common = weight * inv2 * inv6;
            const double a = common * inv6 * (c ? c->lj1 : lj1);
            const double b = common * (c ? c->lj2 : lj2);
            return {(b - a) * chunk.r[p.k], 13 * a - 7 * b, 11 * a - 5 * b, (40 * b - 154 * a) * chunk.inv_r[p.k]};
        }
    };

    Kernel kernel{table_ ? &*table_ : nullptr,
                  table_ ? ctx.frame.span(kAtom_type).data() : nullptr,
                  cutoff_sq_,
                  48 * epsilon_ * sigma6_ * sigma6_,
                  24 * epsilon_ * sigma6_,
                  view.scales,
                  std::nullopt};
    if (view.direct)
        kernel.topology = special_.topology(ctx.frame);
    curvature_.run(ctx, rows, view.rows, kernel);
}

void PairLJCut::destroy(const DestroyContext& ctx)
{
    (void)ctx;
    special_ = {};
    inner_ = {};
    reference_ = {};
    active_lj_types_.clear();
    short_pairs_.clear();
    offsets_.clear();
    full_rows_.clear();
    split_source_ = nullptr;
    loop_.reset();
    curvature_.reset();
    types_source_ = nullptr;
}

std::size_t PairLJCut::memory_bytes() const
{
    return curvature_.memory_bytes() + special_.memory_bytes() + active_lj_types_.size() +
           short_pairs_.size() * sizeof(short_pairs_[0]) + offsets_.size() * sizeof(offsets_[0]) +
           full_rows_.size() * sizeof(int) + inner_.bytes() + 3 * reference_[0].size() * sizeof(StorageReal);
}

} // namespace ATV::cpu
