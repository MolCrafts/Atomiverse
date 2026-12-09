/// @brief Port of LAMMPS src/CLASS2/dihedral_class2.cpp (e8c4c278a8), DihedralClass2::compute.
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
------------------------------------------------------------------------- */
#include "atomiverse/cpu/potentials/class2/dihedral_class2.h"
#include "atomiverse/core/log.h"
#include "bonded_walk.h"

namespace ATV::cpu {
DihedralClass2::DihedralClass2(std::vector<DihedralClass2Coeff> rows)
    : rows_(std::move(rows)) {
    internal::prepare_class2_rows(rows_, [](const DihedralClass2Coeff& c) {
        auto check = [&](double x) {
            if (!std::isfinite(x))
                throw std::invalid_argument(
                    "DihedralClass2: supply finite coefficients for type "
                    + std::to_string(c.type_id));
        };
        for (const auto& triple :
             {c.k, c.phase, c.mbt_a, c.ebt_b, c.ebt_c, c.at_d, c.at_e})
            for (double x : triple)
                check(x);
        for (double x :
             {c.mbt_r2, c.ebt_r1, c.ebt_r3, c.at_theta1, c.at_theta2, c.aat_m,
              c.aat_theta1, c.aat_theta2, c.bb13_n, c.bb13_r1, c.bb13_r3})
            check(x);
    });
}
void DihedralClass2::build(const BuildContext& ctx) {
    internal::reserve_bonded_forces(ctx);
}
void DihedralClass2::compute(const LaunchContext& ctx) {
    const auto partner = ctx.frame.span(kAtom_dihedral_atom);
    internal::resolve_class2(
        ctx, cache_, rows_, ctx.frame.span(kAtom_num_dihedral),
        ctx.frame.span(kAtom_dihedral_type),
        [&](const md::ResolveView& v, int owner, int slot) {
            return std::array{v.resolve(partner(owner, 3 * slot)), owner,
                              v.resolve(partner(owner, 3 * slot + 1)),
                              v.resolve(partner(owner, 3 * slot + 2))};
        });
    const internal::BondedPositions pos{ctx.frame};
    internal::evaluate_bonded<5>(
        ctx, cache_, kEnergyDihedral, name(), rows_,
        [&](const int* t, md::ForceRows forces, md::Voigt6& virial) {
            // LAMMPS vb1, vb2, vb3 point from 2→1, 2→3 and 3→4.
            const auto b1 = pos.displacement(t[0], t[1]),
                       b2 = pos.displacement(t[2], t[1]),
                       b3 = pos.displacement(t[3], t[2]);
            const auto term =
                potentials::class2::dihedral(rows_[t[4]], b1, b2, b3);
            if (!potentials::class2::finite(term.energy))
                return term.energy;
            // LAMMPS warns outside 1 + TOLERANCE, then clamps.
            if (std::abs(term.projected) > 1.05) {
                const auto tags = ctx.frame.span(kAtom_tag);
                ATV_WARN_CAT("md",
                             "dihedral/class2: projected cosine {} for atom "
                             "tags {} {} {} {}; check geometry",
                             term.projected, tags[t[0]], tags[t[1]], tags[t[2]],
                             tags[t[3]]);
            }
            internal::tally_leg(ctx, forces, virial, t[0], t[1], b1, term.f1);
            internal::tally_leg(ctx, forces, virial, t[2], t[1], b2, term.f2);
            internal::tally_leg(ctx, forces, virial, t[3], t[2], b3, term.f3);
            return term.energy;
        });
}
} // namespace ATV::cpu
