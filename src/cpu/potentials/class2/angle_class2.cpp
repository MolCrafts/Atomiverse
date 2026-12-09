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
    : rows_(potentials::class2::prepare_rows(std::move(rows), "AngleClass2")) {}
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
    internal::evaluate_class2(ctx, cache_, kEnergyAngle, name(), rows_);
}
} // namespace ATV::cpu
