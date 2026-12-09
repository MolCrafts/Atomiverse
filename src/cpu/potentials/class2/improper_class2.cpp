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
            const auto& c = rows_[t[4]];
            if (c.k == 0 && c.aa_k1 == 0 && c.aa_k2 == 0 && c.aa_k3 == 0)
                return 0.;
            const std::array outer{t[0], t[2], t[3]};
            std::array<Vec3, 3> leg, u;
            std::array<double, 3> length, cosine, theta, sine;
            constexpr double invalid = std::numeric_limits<double>::quiet_NaN();
            for (int i = 0; i < 3; ++i) {
                leg[i] = pos.displacement(outer[i], t[1]);
                length[i] = leg[i].norm();
                if (length[i] == 0)
                    return invalid;
                u[i] = leg[i] / length[i];
            }
            // theta[i] is opposite outer atom i: CBD, DBA, ABC.
            for (int i = 0; i < 3; ++i) {
                const int j = (i + 1) % 3, k = (i + 2) % 3;
                cosine[i] = std::clamp(
                    leg[j].dot(leg[k]) / (length[j] * length[k]), -1., 1.);
                theta[i] = std::acos(cosine[i]);
                sine[i] = std::sqrt(1 - cosine[i] * cosine[i]);
                // The reference divides by this sine without a SMALL floor.
                if (sine[i] == 0)
                    return invalid;
            }
            const double abc = theta[2] - c.aa_theta1,
                         abd = theta[1] - c.aa_theta2,
                         cbd = theta[0] - c.aa_theta3;
            double energy =
                c.aa_k2 * abc * abd + c.aa_k1 * abc * cbd + c.aa_k3 * abd * cbd;
            std::array<double, 3> dE_dtheta{c.aa_k1 * abc + c.aa_k3 * abd,
                                            c.aa_k2 * abc + c.aa_k3 * cbd,
                                            c.aa_k2 * abd + c.aa_k1 * cbd};
            std::array<Vec3, 3> gradient{};
            if (c.k != 0) {
                // Wilson's three signed angles share the scalar triple
                // product T of the unit legs: sin(chi_i) = T / sin(theta_i).
                const std::array normal{u[1].cross(u[2]), u[2].cross(u[0]),
                                        u[0].cross(u[1])};
                std::array<double, 3> chi, sin_chi, sin_theta;
                for (int i = 0; i < 3; ++i) {
                    sin_theta[i] = std::sin(theta[i]);
                    sin_chi[i] = u[i].dot(normal[i]) / sin_theta[i];
                    chi[i] = std::asin(sin_chi[i]);
                }
                const double delta = (chi[0] + chi[1] + chi[2]) / 3 - c.chi0;
                energy += c.k * delta * delta;
                double dE_dtriple = 0;
                for (int i = 0; i < 3; ++i) {
                    const double slope = (2 * c.k * delta / 3)
                                         / (std::cos(chi[i]) * sin_theta[i]);
                    dE_dtriple += slope;
                    dE_dtheta[i] -= slope * sin_chi[i] * cosine[i];
                }
                for (int i = 0; i < 3; ++i)
                    gradient[i] = normal[i] * dE_dtriple;
            }
            // Differentiate acos(u_j·u_k), then project dE/du onto each
            // leg's tangent plane to account for normalization.
            for (int i = 0; i < 3; ++i) {
                const int j = (i + 1) % 3, k = (i + 2) % 3;
                const double slope = dE_dtheta[i] / sine[i];
                gradient[j] = gradient[j] - u[k] * slope;
                gradient[k] = gradient[k] - u[j] * slope;
            }
            if (!std::isfinite(energy))
                return invalid;
            std::array<Vec3, 3> force;
            for (int i = 0; i < 3; ++i) {
                force[i] =
                    (u[i] * u[i].dot(gradient[i]) - gradient[i]) / length[i];
                if (!std::isfinite(force[i].x()) || !std::isfinite(force[i].y())
                    || !std::isfinite(force[i].z()))
                    return invalid;
            }
            for (int i = 0; i < 3; ++i)
                internal::tally_leg(ctx, forces, virial, outer[i], t[1], leg[i],
                                    force[i]);
            return energy;
        });
}
} // namespace ATV::cpu
