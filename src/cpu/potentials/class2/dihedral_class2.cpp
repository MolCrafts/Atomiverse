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
namespace {
constexpr double small = 1e-7; // SMALL in DihedralClass2::compute
using Triple = std::array<double, 3>;
double dot(const Triple& a, const Triple& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
double clamp_cosine(double x) { return std::clamp(x, -1., 1.); }
double sine_magnitude(double c) {
    return std::max(small, std::sqrt(1. - c * c));
}
} // namespace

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
            const auto& c = rows_[t[4]];
            // LAMMPS vb1, vb2, vb3 point from 2→1, 2→3 and 3→4.
            const Vec3 b1 = pos.displacement(t[0], t[1]),
                       b2 = pos.displacement(t[2], t[1]),
                       b3 = pos.displacement(t[3], t[2]);
            const double r1 = b1.norm(), r2 = b2.norm(), r3 = b3.norm();
            if (r1 == 0 || r2 == 0 || r3 == 0)
                return std::numeric_limits<double>::quiet_NaN();
            const double i1 = 1 / r1, i2 = 1 / r2, i3 = 1 / r3;
            const double c12 = clamp_cosine(b1.dot(b2) * (i1 * i2)),
                         c23 = clamp_cosine(-b2.dot(b3) * (i2 * i3)),
                         c13 = clamp_cosine(b1.dot(b3) * i1 * i3);
            const double s1 = 1 / sine_magnitude(c12),
                         s2 = 1 / sine_magnitude(c23), s12 = s1 * s2;
            const double projected = (c13 + c12 * c23) * s12;
            // LAMMPS warns outside 1 + TOLERANCE, then clamps.
            if (std::abs(projected) > 1.05) {
                const auto tags = ctx.frame.span(kAtom_tag);
                ATV_WARN_CAT("md",
                             "dihedral/class2: projected cosine {} for atom "
                             "tags {} {} {} {}; check geometry",
                             projected, tags[t[0]], tags[t[1]], tags[t[2]],
                             tags[t[3]]);
            }
            const double cp = clamp_cosine(projected);
            const double sign = b1.cross(b2).dot(b3) > 0 ? -1. : 1.;
            const double phi = sign * std::acos(cp),
                         sp = sign * sine_magnitude(cp);
            const double theta1 = std::acos(c12), theta2 = std::acos(c23);
            const Triple harmonics{cp, std::cos(2 * phi), std::cos(3 * phi)};
            const Triple slopes{-sp, -2 * std::sin(2 * phi),
                                -3 * std::sin(3 * phi)};
            double energy = 0, dE_dphi = 0;
            for (int n = 1; n <= 3; ++n) {
                const double arg = n * phi - c.phase[n - 1];
                energy += c.k[n - 1] * (1 - std::cos(arg));
                dE_dphi += n * c.k[n - 1] * std::sin(arg);
            }
            // For a term delta*S(phi), return its derivative with respect to
            // length or angle and add its energy and torsion derivative.
            auto coupling = [&](double delta, const Triple& coeff) {
                const double value = dot(coeff, harmonics);
                energy += delta * value;
                dE_dphi += delta * dot(coeff, slopes);
                return value;
            };
            const double dE_dr2 = coupling(r2 - c.mbt_r2, c.mbt_a);
            double dE_dr1 = coupling(r1 - c.ebt_r1, c.ebt_b),
                   dE_dr3 = coupling(r3 - c.ebt_r3, c.ebt_c);
            double dE_dtheta1 = coupling(theta1 - c.at_theta1, c.at_d),
                   dE_dtheta2 = coupling(theta2 - c.at_theta2, c.at_e);
            const double da1 = theta1 - c.aat_theta1,
                         da2 = theta2 - c.aat_theta2;
            energy += c.aat_m * da1 * da2 * cp;
            dE_dphi -= c.aat_m * da1 * da2 * sp;
            dE_dtheta1 += c.aat_m * da2 * cp;
            dE_dtheta2 += c.aat_m * da1 * cp;
            if (std::abs(c.bb13_n) > small) {
                const double dx = r1 - c.bb13_r1, dy = r3 - c.bb13_r3;
                energy += c.bb13_n * dx * dy;
                dE_dr1 += c.bb13_n * dy;
                dE_dr3 += c.bb13_n * dx;
            }
            // Gradients of cos(phi) on the three bond vectors (reference a11…a23).
            // Project the summed internal-coordinate derivatives only once.
            const double a11 = -cp * i1 * i1 * s1 * s1,
                         a33 = -cp * i3 * i3 * s2 * s2;
            const double a22 =
                i2 * i2 * (2 * c13 * s12 - cp * (s1 * s1 + s2 * s2));
            const double a12 = i1 * i2 * (c12 * cp * s1 * s1 + c23 * s12);
            const double a13 = i1 * i3 * s12,
                         a23 = -i2 * i3 * (c23 * cp * s2 * s2 + c12 * s12);
            const Vec3 u1 = b1 * i1, u2 = b2 * i2, u3 = b3 * i3;
            const double torsion = dE_dphi / sp;
            const Vec3 f1 = (b1 * a11 + b2 * a12 + b3 * a13) * torsion
                            - u1 * dE_dr1
                            + (u2 - u1 * c12) * (dE_dtheta1 * s1 * i1);
            const Vec3 f2 = (b1 * a12 + b2 * a22 + b3 * a23) * torsion
                            - u2 * dE_dr2
                            + (u1 - u2 * c12) * (dE_dtheta1 * s1 * i2)
                            - (u3 + u2 * c23) * (dE_dtheta2 * s2 * i2);
            const Vec3 f3 = (b1 * a13 + b2 * a23 + b3 * a33) * torsion
                            - u3 * dE_dr3
                            - (u2 + u3 * c23) * (dE_dtheta2 * s2 * i3);
            internal::tally_leg(ctx, forces, virial, t[0], t[1], b1, f1);
            internal::tally_leg(ctx, forces, virial, t[2], t[1], b2, f2);
            internal::tally_leg(ctx, forces, virial, t[3], t[2], b3, f3);
            return energy;
        });
}
} // namespace ATV::cpu
