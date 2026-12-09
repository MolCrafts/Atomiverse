/// @brief Port of LAMMPS src/CLASS2/angle_class2.cpp (e8c4c278a8), AngleClass2::compute.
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
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "bonded_walk.h"

namespace ATV::cpu {
AngleClass2::AngleClass2(std::vector<AngleClass2Coeff> rows)
    : rows_(std::move(rows)) {
    internal::prepare_class2_rows(rows_, [](const AngleClass2Coeff& c) {
        for (double value : {c.theta0, c.k2, c.k3, c.k4, c.bb_m, c.bb_r1,
                             c.bb_r2, c.ba_n1, c.ba_n2, c.ba_r1, c.ba_r2})
            if (!std::isfinite(value))
                throw std::invalid_argument(
                    "AngleClass2: supply finite coefficients for type "
                    + std::to_string(c.type_id));
    });
}
void AngleClass2::build(const BuildContext& ctx) {
    internal::reserve_bonded_forces(ctx);
}
void AngleClass2::compute(const LaunchContext& ctx) {
    const auto partner = ctx.frame.span(kAtom_angle_atom);
    internal::resolve_class2(
        ctx, cache_, rows_, ctx.frame.span(kAtom_num_angle),
        ctx.frame.span(kAtom_angle_type),
        [&](const md::ResolveView& v, int center, int slot) {
            return std::array{v.resolve(partner(center, 2 * slot)), center,
                              v.resolve(partner(center, 2 * slot + 1))};
        });
    const internal::BondedPositions pos{ctx.frame};
    internal::evaluate_bonded<4>(
        ctx, cache_, kEnergyAngle, name(), rows_,
        [&](const int* t, md::ForceRows forces, md::Voigt6& virial) {
            const auto d1 = pos.displacement(t[0], t[1]),
                       d3 = pos.displacement(t[2], t[1]);
            const auto term = potentials::class2::angle(rows_[t[3]], d1, d3);
            if (!potentials::class2::finite(term.energy))
                return term.energy;
            internal::tally_leg(ctx, forces, virial, t[0], t[1], d1, term.f1);
            internal::tally_leg(ctx, forces, virial, t[2], t[1], d3, term.f3);
            return term.energy;
        });
}
} // namespace ATV::cpu
