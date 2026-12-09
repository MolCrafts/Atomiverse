/// @brief Port of LAMMPS src/CLASS2/improper_class2.cpp (e8c4c278a8),
/// ImproperClass2::compute and ImproperClass2::angleangle.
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
#include "atomiverse/cpu/potentials/class2/improper_class2.h"
#include "bonded_walk.h"

namespace ATV::cpu {
ImproperClass2::ImproperClass2(std::vector<ImproperClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows),
                                             "ImproperClass2")) {}
void ImproperClass2::build(const BuildContext& ctx) {
    internal::reserve_bonded_forces(ctx);
}
void ImproperClass2::compute(const LaunchContext& ctx) {
    const auto partner = ctx.frame.span(kAtom_improper_atom);
    internal::resolve_class2(
        ctx, cache_, rows_, ctx.frame.span(kAtom_num_improper),
        ctx.frame.span(kAtom_improper_type),
        [&](const md::ResolveView& v, int owner, int slot) {
            return std::array{v.resolve(partner(owner, 3 * slot)), owner,
                              v.resolve(partner(owner, 3 * slot + 1)),
                              v.resolve(partner(owner, 3 * slot + 2))};
        });
    internal::evaluate_class2(ctx, cache_, kEnergyImproper, name(), rows_);
}
} // namespace ATV::cpu
