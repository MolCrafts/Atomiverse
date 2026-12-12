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
    : rows_(potentials::class2::prepare_rows(std::move(rows),
                                             "DihedralClass2")) {}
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
    // LAMMPS warns outside 1 + TOLERANCE, then clamps.
    internal::evaluate_class2(
        ctx, cache_, kEnergyDihedral, name(), rows_,
        [&](const int* t, const auto& term) {
            if (std::abs(term.projected) <= 1.05)
                return;
            const auto tags = ctx.frame.span(kAtom_tag);
            ATV_WARN_CAT("md",
                         "dihedral/class2: projected cosine {} for atom "
                         "tags {} {} {} {}; check geometry",
                         term.projected, tags[t[0]], tags[t[1]], tags[t[2]],
                         tags[t[3]]);
        });
}
} // namespace ATV::cpu
