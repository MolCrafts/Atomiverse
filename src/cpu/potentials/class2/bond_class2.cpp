/// @brief Port of LAMMPS src/CLASS2/bond_class2.cpp (e8c4c278a8), BondClass2::compute.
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
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "bonded_walk.h"

namespace ATV::cpu {
BondClass2::BondClass2(std::vector<BondClass2Coeff> rows)
    : rows_(std::move(rows)) {
    internal::prepare_class2_rows(rows_, [](const BondClass2Coeff& c) {
        for (double value : {c.r0, c.k2, c.k3, c.k4})
            if (!std::isfinite(value))
                throw std::invalid_argument(
                    "BondClass2: supply finite coefficients for type "
                    + std::to_string(c.type_id));
    });
}
void BondClass2::build(const BuildContext& ctx) {
    internal::reserve_bonded_forces(ctx);
}
void BondClass2::compute(const LaunchContext& ctx) {
    const auto partner = ctx.frame.span(kAtom_bond_atom);
    internal::resolve_class2(
        ctx, cache_, rows_, ctx.frame.span(kAtom_num_bond),
        ctx.frame.span(kAtom_bond_type),
        [&](const md::ResolveView& v, int owner, int slot) {
            return std::array{owner, v.resolve(partner(owner, slot))};
        });
    const internal::BondedPositions pos{ctx.frame};
    internal::evaluate_bonded<3>(
        ctx, cache_, kEnergyBond, name(), rows_,
        [&](const int* t, md::ForceRows forces, md::Voigt6& virial) {
            const auto& c = rows_[t[2]];
            const Vec3 d = pos.displacement(t[0], t[1]);
            const double r = d.norm(), dr = r - c.r0;
            const double slope = internal::quartic_slope(dr, c.k2, c.k3, c.k4);
            internal::tally_leg(ctx, forces, virial, t[0], t[1], d,
                                d * (r > 0 ? -slope / r : 0));
            return internal::quartic_energy(dr, c.k2, c.k3, c.k4);
        });
}
} // namespace ATV::cpu
