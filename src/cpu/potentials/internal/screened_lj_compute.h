/// @brief CPU half-list compute shared by the 12-6 and 9-6 Ewald pair styles.
/// Special Coulomb compensation and LJ tally ported from LAMMPS
/// src/KSPACE/pair_lj_cut_coul_long.cpp and src/CLASS2/pair_lj_class2_coul_long.cpp at e8c4c278a8.
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */
#pragma once
#include "atomiverse/cpu/potentials/internal/screened_lj_walk.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/ewald_erfc.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#ifdef ATV_HAS_MPI
#include "atomiverse/cpu/communication/domain.h"
#endif

namespace ATV::cpu::internal {
/// Multi-type LJ (+ optional r⁻⁴ attraction) and the real-space Ewald term
/// of one pair with LAMMPS special-bond tiers.
template <class Repulsion>
struct LJCoulLongKernel {
    Repulsion repulsion;
    const LJForceSwitch* switches = nullptr; ///< per type pair; null: none
    double switch_inner = 0;                 ///< r₁ [Å]
    const StorageReal* q = nullptr;
    const int* type = nullptr;
    const LJPairCoeff* tab = nullptr;
    const std::uint8_t* tier = nullptr; ///< per CSR slot; null: no specials
    double t_lj[4] = {1, 1, 1, 1};
    double t_coul[4] = {1, 1, 1, 1};
    int ntypes = 0;
    double rc_sq = 0, coul_sq = 0, qqr2e = 1, alpha = 0;
    bool has_r4 = false;

    struct Row {
        double qi_scale; ///< qqr2e · q_i
        std::size_t ti_base;
    };

    double cutoff_sq() const { return rc_sq; }

    Row row(int i) const {
        return {qqr2e * q[i], static_cast<std::size_t>(type[i])
                                  * static_cast<std::size_t>(ntypes)};
    }

    /// erfc(αr)/r and its force factor for every survivor, one xsimd batch
    /// at a time (`ewald_erfc.h`); the walk pads `r2` past `n`.
    void prepare(const Row& ri, const double* r2, int n,
                 md::PairChunk& c) const {
        if (ri.qi_scale != 0.0)
            md::ewald_pair_factors(r2, n, alpha, c.a, c.b);
    }

    md::PairTerm operator()(const Row& ri, const md::PairSite& p,
                            const md::PairChunk& c) const {
        const int j = p.j, entry = p.entry, k = p.k;
        const double r2 = p.r2;
        double fpair = 0.0;
        double epair = 0.0;
        const double sl = tier ? t_lj[tier[entry]] : 1.0;
        if (sl != 0.0) {
            // LAMMPS: factor_lj * (forcelj, evdwl - offset) inside the
            // pair's own cut_ljsq.
            const LJPairCoeff& cf =
                tab[ri.ti_base + static_cast<std::size_t>(type[j])];
            if (r2 < cf.cut_ljsq) {
                const double r2inv = 1.0 / r2;
                const double r6inv = r2inv * r2inv * r2inv;
                const double rep = repulsion(r6inv);
                fpair += sl * r2inv * (cf.lj1 * rep * r6inv - cf.lj2 * r6inv);
                epair +=
                    sl * (cf.lj3 * rep * r6inv - cf.lj4 * r6inv - cf.offset);
                // GROMACS force switch on ordinary pairs only: bonded pairs
                // (every tier is tagged when switching) keep the plain LJ.
                if (switches && (!tier || tier[entry] == 0)) {
                    const LJForceSwitch& sw =
                        switches[ri.ti_base
                                 + static_cast<std::size_t>(type[j])];
                    epair += sw.energy_offset;
                    if (r2 > switch_inner * switch_inner) {
                        const double r = std::sqrt(r2), x = r - switch_inner;
                        fpair += x * x
                                 * (sw.quadratic_force + x * sw.cubic_force)
                                 / r;
                        epair -=
                            x * x * x
                            * (sw.quadratic_force / 3 + x * sw.cubic_force / 4);
                    }
                }
            }
            if (has_r4 && r2 < cf.r4_cutsq) {
                const R4Term<double> t =
                    r4_attraction(r2, cf.r4_a, cf.r4_rc5inv, cf.r4_e0);
                fpair += sl * t.fpair;
                epair += sl * t.energy;
            }
        }
        // LAMMPS special convention with a kspace partner: the erfc part is
        // UNscaled; scaled/excluded bonded pairs subtract (1-f)*qq/r — the
        // plain-Coulomb share the reciprocal sum added for them.
        if (ri.qi_scale != 0.0 && r2 < coul_sq) {
            const double qj = q[j];
            if (qj != 0.0) {
                const double qq = ri.qi_scale * qj;
                double ec = qq * c.a[k];
                double fc = qq * c.b[k];
                const double sc = tier ? t_coul[tier[entry]] : 1.0;
                if (sc != 1.0) {
                    const double r2i = 1.0 / r2;
                    const double comp = (1.0 - sc) * qq * std::sqrt(r2i);
                    ec -= comp;
                    fc -= comp * r2i;
                }
                fpair += fc;
                epair += ec;
            }
        }
        return {fpair, epair};
    }
};

template <class Table, class Repulsion>
void ScreenedLJWalk::compute(const LaunchContext& ctx, const Table& table,
                             double alpha, double coul_sq, double cut_sq,
                             bool stress, bool tail, Repulsion repulsion,
                             const LJForceSwitch* switches,
                             double switch_inner) {
    auto& f = ctx.frame;
    if (!ctx.runtime.md.pair_list) {
        throw std::runtime_error(
            "Screened LJ pair: runtime.md.pair_list is null");
    }
    const auto& pairs = *ctx.runtime.md.pair_list;

    const int n_force = cpu::force_count(ctx);
#ifdef ATV_HAS_MPI
    const auto* dd = ctx.runtime.md.dd;
    const bool mpi = cpu::multi_rank_dd(ctx.runtime);
#endif

    // Rows (and with them types) change only at a neighbor rebuild. A type
    // outside the table would index past it; refuse it at that rebuild.
    if (types_source_ != &pairs || pairs.version != types_version_) {
        const int* type = f.span(kAtom_type);
        for (int i = 0; i < n_force; ++i)
            if (type[i] < 0 || type[i] >= table.n_types())
                throw std::runtime_error(
                    "Screened LJ pair: atom type " + std::to_string(type[i])
                    + " is outside the coefficient table (types 0.."
                    + std::to_string(table.n_types() - 1)
                    + "); name it in a coefficient before build()");
        types_source_ = &pairs;
        types_version_ = pairs.version;
    }

    if (any_special_
        && (scale_source_ != &pairs || pairs.version != scale_version_)) {
        rebuild_filtered_list(f, pairs);
        scale_version_ = pairs.version;
        scale_source_ = &pairs;
    }

    LJCoulLongKernel<Repulsion> kernel{repulsion};
    kernel.switches = switches;
    kernel.switch_inner = switch_inner;
    kernel.q = f.span(kAtom_charge);
    kernel.type = f.span(kAtom_type);
    kernel.tab = table.pairs().data();
    kernel.tier = any_special_ ? pair_tier_.data() : nullptr;
    for (int t = 0; t < 4; ++t) {
        kernel.t_lj[t] = tier_lj_[t];
        kernel.t_coul[t] = tier_coul_[t];
    }
    kernel.ntypes = table.n_types();
    kernel.rc_sq = cut_sq;
    kernel.coul_sq = coul_sq;
    kernel.qqr2e = ctx.runtime.units.coulomb_constant();
    kernel.alpha = alpha;
    kernel.has_r4 = table.has_r4();
    const int* __restrict type_ptr = kernel.type;
    const int ntypes = table.n_types();

    // The style's own stress switch narrows the launch's request.
    const bool do_virial = stress && ctx.stress_requested;
    LaunchContext walk = ctx;
    walk.stress_requested = do_virial;
    // Special tiers are indexed by entry in this exact CSR list.
    const md::PairTotals sums =
        loop_.run(walk, md::PairRows::of(pairs), kernel);

    f.meta.get(kEnergy) += sums.energy;
    f.meta.get(kEnergyPair) += sums.energy;
    if (do_virial)
        sums.virial.flush_to(f.meta.get(kStress));

    // ── LJ tail correction (LAMMPS pair_modify tail yes) ─────────────────
    // E_tail = (2π/V)·Σ_i Σ_j N_i N_j ∫_rc^∞ u_ij r² dr = etail_pref_/V,
    // P_tail = ptail_pref_/V² — a global constant over the fixed type
    // counts, so it lands on rank 0 only (the energy/virial reduction sums
    // ranks). Volume is re-read every step (barostats move the cell).
    if (tail) {
        if (!tail_ready_) {
            // LAMMPS init_one: global per-type counts (Allreduce over the
            // owned atoms), each pair's tail from its own cut_lj.
            std::vector<double> cnt(static_cast<std::size_t>(ntypes), 0.0);
            const int n_owned = f.nlocal();
            for (int i = 0; i < n_owned; ++i) {
                const int t = type_ptr[i];
                if (t >= 0 && t < ntypes)
                    cnt[static_cast<std::size_t>(t)] += 1.0;
            }
#ifdef ATV_HAS_MPI
            if (mpi)
                MPI_Allreduce(MPI_IN_PLACE, cnt.data(), ntypes, MPI_DOUBLE,
                              MPI_SUM, dd->cart_comm);
#endif
            const LJTail t = table.tail(cnt);
            etail_pref_ = t.energy;
            ptail_pref_ = t.virial;
            tail_ready_ = true;
        }
#ifdef ATV_HAS_MPI
        const bool first_rank = !mpi || ctx.runtime.mpi_rank == 0;
#else
        const bool first_rank = true;
#endif
        if (first_rank) {
            const double vol = f.box.volume();
            f.meta.get(kEnergy) += etail_pref_ / vol;
            f.meta.get(kEnergyPair) += etail_pref_ / vol;
            if (do_virial) {
                // Each diagonal += ptail_pref_/V so tr(W)/(3V) = P_tail.
                f.meta.get(kStress)[0] += ptail_pref_ / vol;
                f.meta.get(kStress)[1] += ptail_pref_ / vol;
                f.meta.get(kStress)[2] += ptail_pref_ / vol;
            }
        }
    }
}

} // namespace ATV::cpu::internal
