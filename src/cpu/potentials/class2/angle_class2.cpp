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
            const auto& c = rows_[t[3]];
            const Vec3 d1 = pos.displacement(t[0], t[1]),
                       d2 = pos.displacement(t[2], t[1]);
            const double r1 = d1.norm(), r2 = d2.norm();
            if (r1 == 0 || r2 == 0)
                return std::numeric_limits<double>::quiet_NaN();
            const Vec3 u1 = d1 / r1, u2 = d2 / r2;
            const double cosine = std::clamp(u1.dot(u2), -1., 1.);
            const double sine =
                std::max(0.001, std::sqrt(1 - cosine * cosine)); // LAMMPS SMALL
            const double dt = std::acos(cosine) - c.theta0;
            const double dr1 = r1 - c.bb_r1, dr2 = r2 - c.bb_r2;
            const double ba =
                c.ba_n1 * (r1 - c.ba_r1) + c.ba_n2 * (r2 - c.ba_r2);

            // Project the three internal-coordinate derivatives onto the ordered legs.
            const double angular =
                (internal::quartic_slope(dt, c.k2, c.k3, c.k4) + ba) / sine;
            const Vec3 f1 = (u2 - u1 * cosine) * (angular / r1)
                            - u1 * (c.bb_m * dr2 + c.ba_n1 * dt);
            const Vec3 f2 = (u1 - u2 * cosine) * (angular / r2)
                            - u2 * (c.bb_m * dr1 + c.ba_n2 * dt);
            internal::tally_leg(ctx, forces, virial, t[0], t[1], d1, f1);
            internal::tally_leg(ctx, forces, virial, t[2], t[1], d2, f2);
            return internal::quartic_energy(dt, c.k2, c.k3, c.k4)
                   + c.bb_m * dr1 * dr2 + dt * ba;
        });
}
} // namespace ATV::cpu
