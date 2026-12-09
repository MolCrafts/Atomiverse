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
    : rows_(std::move(rows)) {
    internal::prepare_class2_rows(rows_, [](const ImproperClass2Coeff& c) {
        for (double x : {c.k, c.chi0, c.aa_k1, c.aa_k2, c.aa_k3, c.aa_theta1,
                         c.aa_theta2, c.aa_theta3})
            if (!std::isfinite(x))
                throw std::invalid_argument(
                    "ImproperClass2: supply finite coefficients for type "
                    + std::to_string(c.type_id));
    });
}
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
    const internal::BondedPositions pos{ctx.frame};
    internal::evaluate_bonded<5>(
        ctx, cache_, kEnergyImproper, name(), rows_,
        [&](const int* t, md::ForceRows forces, md::Voigt6& virial) {
            const int outer[3] = {t[0], t[2], t[3]};
            potentials::class2::Vec leg[3];
            for (int i = 0; i < 3; ++i)
                leg[i] = pos.displacement(outer[i], t[1]);
            const auto term = potentials::class2::improper(rows_[t[4]], leg);
            if (!potentials::class2::finite(term.energy))
                return term.energy;
            for (int i = 0; i < 3; ++i)
                internal::tally_leg(ctx, forces, virial, outer[i], t[1], leg[i],
                                    term.f[i]);
            return term.energy;
        });
}
} // namespace ATV::cpu
