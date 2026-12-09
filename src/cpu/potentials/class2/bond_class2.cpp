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
    : rows_(potentials::class2::prepare_rows(std::move(rows), "BondClass2")) {}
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
    internal::evaluate_class2(ctx, cache_, kEnergyBond, name(), rows_);
}
} // namespace ATV::cpu
