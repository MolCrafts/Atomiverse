/// @file potentials/class2/terms.h
/// @brief The class2 per-pair and per-tuple laws, the one implementation the
///        CPU and CUDA styles call (host and device, FP64 bonded).
///
/// Ports of the per-tuple bodies of LAMMPS src/CLASS2/{bond,angle,dihedral,
/// improper}_class2.cpp and of the 9-6 repulsion of pair_lj_class2*.cpp at
/// e8c4c278a8, restated over internal coordinates. Each bonded law takes the
/// minimum-image leg vectors of one tuple and returns its energy and the force
/// on the far atom of every leg; the near atom of a leg takes the opposite
/// force and the leg contributes d ⊗ f to the virial. A NaN energy marks a
/// degenerate geometry the caller reports.
///
/// Coefficient rows hold std::array members: an nvcc translation unit that
/// calls these laws compiles with `--expt-relaxed-constexpr`.
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */
#pragma once

#include "atomiverse/potentials/class2/coefficients.h"

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_CLASS2_HD __host__ __device__
#else
#define ATV_CLASS2_HD
#endif

namespace ATV::potentials::class2 {

/// @brief The r⁻³ factor that turns the r⁻⁶ of the LJ walk into the 9-6
///        repulsion: forcelj = r6inv (lj1 rep − lj2), evdwl = r6inv (lj3 rep
///        − lj4) with rep = r⁻³ = √r6inv.
struct Repulsion {
    template <class T>
    ATV_CLASS2_HD T operator()(T r6inv) const {
        return sqrt(r6inv);
    }
};

/// @brief A leg vector or force [length or energy/length].
struct Vec {
    double x = 0, y = 0, z = 0;
};
ATV_CLASS2_HD inline Vec operator+(Vec a, Vec b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
ATV_CLASS2_HD inline Vec operator-(Vec a, Vec b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
ATV_CLASS2_HD inline Vec operator*(Vec a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}
ATV_CLASS2_HD inline Vec operator/(Vec a, double s) {
    return {a.x / s, a.y / s, a.z / s};
}
ATV_CLASS2_HD inline double dot(Vec a, Vec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
ATV_CLASS2_HD inline Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
ATV_CLASS2_HD inline double norm(Vec a) { return sqrt(dot(a, a)); }
ATV_CLASS2_HD inline bool finite(double x) {
    // Not x - x == 0: ROCm 6.3 amdclang folds that to false in the class2
    // bond kernel.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}
ATV_CLASS2_HD inline double clamp_unit(double x) {
    return x < -1 ? -1. : (x > 1 ? 1. : x);
}

/// @brief d² (k2 + k3 d + k4 d²) and its derivative in d.
ATV_CLASS2_HD inline double quartic_energy(double d, double k2, double k3,
                                           double k4) {
    return d * d * (k2 + d * (k3 + d * k4));
}
ATV_CLASS2_HD inline double quartic_slope(double d, double k2, double k3,
                                          double k4) {
    // Fuse the displacement term, not the exact doubling of k2. Losing
    // its low bits perturbs nearly parallel forces in NEB projection.
    return d * ::fma(d, ::fma(4 * d, k4, 3 * k3), 2 * k2);
}

constexpr double kNaN = __builtin_nan("");

/// @brief Energy of one tuple and the force on the far atom of each of its
///        L legs. `projected` is the unclamped cos φ of a torsion (0
///        otherwise).
template <int L>
struct TupleTerm {
    double energy;
    Vec f[L];
    double projected = 0;
};

/// @brief One bond: leg = x_1 − x_2, force on atom 1.
ATV_CLASS2_HD inline TupleTerm<1> bond(const BondClass2Coeff& c,
                                       const Vec (&leg)[1]) {
    const Vec d = leg[0];
    const double r = norm(d), dr = r - c.r0;
    const double slope = quartic_slope(dr, c.k2, c.k3, c.k4);
    return {quartic_energy(dr, c.k2, c.k3, c.k4),
            {d * (r > 0 ? -slope / r : 0)}};
}

/// @brief One angle 1-2-3: legs x_1 − x_2 and x_3 − x_2; forces on atoms 1
///        and 3.
ATV_CLASS2_HD inline TupleTerm<2> angle(const AngleClass2Coeff& c,
                                        const Vec (&leg)[2]) {
    const Vec d1 = leg[0], d3 = leg[1];
    const double r1 = norm(d1), r2 = norm(d3);
    if (r1 == 0 || r2 == 0)
        return {kNaN, {}};
    const Vec u1 = d1 / r1, u2 = d3 / r2;
    const double cosine = clamp_unit(dot(u1, u2));
    const double sine = fmax(0.001, sqrt(1 - cosine * cosine)); // SMALL
    const double dt = acos(cosine) - c.theta0;
    const double dr1 = r1 - c.bb_r1, dr2 = r2 - c.bb_r2;
    const double ba = c.ba_n1 * (r1 - c.ba_r1) + c.ba_n2 * (r2 - c.ba_r2);
    // Project the three internal-coordinate derivatives onto the legs.
    const double angular = (quartic_slope(dt, c.k2, c.k3, c.k4) + ba) / sine;
    return {quartic_energy(dt, c.k2, c.k3, c.k4) + c.bb_m * dr1 * dr2 + dt * ba,
            {(u2 - u1 * cosine) * (angular / r1)
                 - u1 * (c.bb_m * dr2 + c.ba_n1 * dt),
             (u1 - u2 * cosine) * (angular / r2)
                 - u2 * (c.bb_m * dr1 + c.ba_n2 * dt)}};
}

/// @brief One torsion 1-2-3-4 with its five cross terms. Legs (LAMMPS vb1,
///        vb2, vb3): x_1 − x_2 (force on 1), x_3 − x_2 (on 3), x_4 − x_3 (on
///        4). LAMMPS warns when `projected` exceeds 1.05 and clamps.
ATV_CLASS2_HD inline TupleTerm<3> dihedral(const DihedralClass2Coeff& c,
                                           const Vec (&leg)[3]) {
    constexpr double small = 1e-7; // SMALL in DihedralClass2::compute
    const Vec b1 = leg[0], b2 = leg[1], b3 = leg[2];
    const double r1 = norm(b1), r2 = norm(b2), r3 = norm(b3);
    if (r1 == 0 || r2 == 0 || r3 == 0)
        return {kNaN, {}};
    const double i1 = 1 / r1, i2 = 1 / r2, i3 = 1 / r3;
    const double c12 = clamp_unit(dot(b1, b2) * (i1 * i2)),
                 c23 = clamp_unit(-dot(b2, b3) * (i2 * i3)),
                 c13 = clamp_unit(dot(b1, b3) * i1 * i3);
    const double s1 = 1 / fmax(small, sqrt(1 - c12 * c12)),
                 s2 = 1 / fmax(small, sqrt(1 - c23 * c23)), s12 = s1 * s2;
    const double projected = (c13 + c12 * c23) * s12;
    const double cp = clamp_unit(projected);
    const double sign = dot(cross(b1, b2), b3) > 0 ? -1. : 1.;
    const double sp = sign * fmax(small, sqrt(1 - cp * cp));
    const double theta1 = acos(c12), theta2 = acos(c23);
    // cos nφ and d(cos nφ)/dφ by the multiple-angle formulas.
    const double harmonics[3] = {cp, 2 * cp * cp - 1, cp * (4 * cp * cp - 3)};
    const double slopes[3] = {-sp, -4 * sp * cp, -3 * sp * (4 * cp * cp - 1)};
    double energy = 0, dE_dphi = 0;
    for (int n = 0; n < 3; ++n) {
        // PCFF's phases are zero; only another phase needs φ itself.
        if (c.phase[n] == 0) {
            energy += c.k[n] * (1 - harmonics[n]);
            dE_dphi -= c.k[n] * slopes[n];
        } else {
            const double arg = (n + 1) * sign * acos(cp) - c.phase[n];
            energy += c.k[n] * (1 - cos(arg));
            dE_dphi += (n + 1) * c.k[n] * sin(arg);
        }
    }
    // For a term delta·S(φ): add its energy and torsion derivative, return
    // S, its derivative in the length or angle behind delta.
    auto coupling = [&](double delta, const std::array<double, 3>& coeff) {
        double value = 0, slope = 0;
        for (int n = 0; n < 3; ++n) {
            value += coeff[n] * harmonics[n];
            slope += coeff[n] * slopes[n];
        }
        energy += delta * value;
        dE_dphi += delta * slope;
        return value;
    };
    const double dE_dr2 = coupling(r2 - c.mbt_r2, c.mbt_a);
    double dE_dr1 = coupling(r1 - c.ebt_r1, c.ebt_b),
           dE_dr3 = coupling(r3 - c.ebt_r3, c.ebt_c);
    double dE_dtheta1 = coupling(theta1 - c.at_theta1, c.at_d),
           dE_dtheta2 = coupling(theta2 - c.at_theta2, c.at_e);
    const double da1 = theta1 - c.aat_theta1, da2 = theta2 - c.aat_theta2;
    energy += c.aat_m * da1 * da2 * cp;
    dE_dphi -= c.aat_m * da1 * da2 * sp;
    dE_dtheta1 += c.aat_m * da2 * cp;
    dE_dtheta2 += c.aat_m * da1 * cp;
    if (fabs(c.bb13_n) > small) {
        const double dx = r1 - c.bb13_r1, dy = r3 - c.bb13_r3;
        energy += c.bb13_n * dx * dy;
        dE_dr1 += c.bb13_n * dy;
        dE_dr3 += c.bb13_n * dx;
    }
    // Gradients of cos φ on the three legs (reference a11…a23); the summed
    // internal-coordinate derivatives are projected once.
    const double a11 = -cp * i1 * i1 * s1 * s1, a33 = -cp * i3 * i3 * s2 * s2;
    const double a22 = i2 * i2 * (2 * c13 * s12 - cp * (s1 * s1 + s2 * s2));
    const double a12 = i1 * i2 * (c12 * cp * s1 * s1 + c23 * s12);
    const double a13 = i1 * i3 * s12,
                 a23 = -i2 * i3 * (c23 * cp * s2 * s2 + c12 * s12);
    const Vec u1 = b1 * i1, u2 = b2 * i2, u3 = b3 * i3;
    const double torsion = dE_dphi / sp;
    return {energy,
            {(b1 * a11 + b2 * a12 + b3 * a13) * torsion - u1 * dE_dr1
                 + (u2 - u1 * c12) * (dE_dtheta1 * s1 * i1),
             (b1 * a12 + b2 * a22 + b3 * a23) * torsion - u2 * dE_dr2
                 + (u1 - u2 * c12) * (dE_dtheta1 * s1 * i2)
                 - (u3 + u2 * c23) * (dE_dtheta2 * s2 * i2),
             (b1 * a13 + b2 * a23 + b3 * a33) * torsion - u3 * dE_dr3
                 - (u2 + u3 * c23) * (dE_dtheta2 * s2 * i3)},
            projected};
}

/// @brief One Wilson improper A-B-C-D (B central) with AngleAngle. Legs
///        leg[i] = x_outer[i] − x_B over outer = (A, C, D); f[i] is the force
///        on outer atom i.
ATV_CLASS2_HD inline TupleTerm<3> improper(const ImproperClass2Coeff& c,
                                           const Vec (&leg)[3]) {
    TupleTerm<3> out{0, {}};
    if (c.k == 0 && c.aa_k1 == 0 && c.aa_k2 == 0 && c.aa_k3 == 0)
        return out;
    const TupleTerm<3> invalid{kNaN, {}};
    Vec u[3];
    double length[3], cosine[3], theta[3], sine[3];
    for (int i = 0; i < 3; ++i) {
        length[i] = norm(leg[i]);
        if (length[i] == 0)
            return invalid;
        u[i] = leg[i] / length[i];
    }
    // theta[i] is opposite outer atom i: CBD, DBA, ABC.
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        cosine[i] = clamp_unit(dot(leg[j], leg[k]) / (length[j] * length[k]));
        theta[i] = acos(cosine[i]);
        sine[i] = sqrt(1 - cosine[i] * cosine[i]);
        // The reference divides by this sine without a SMALL floor.
        if (sine[i] == 0)
            return invalid;
    }
    const double abc = theta[2] - c.aa_theta1, abd = theta[1] - c.aa_theta2,
                 cbd = theta[0] - c.aa_theta3;
    double energy =
        c.aa_k2 * abc * abd + c.aa_k1 * abc * cbd + c.aa_k3 * abd * cbd;
    double dE_dtheta[3] = {c.aa_k1 * abc + c.aa_k3 * abd,
                           c.aa_k2 * abc + c.aa_k3 * cbd,
                           c.aa_k2 * abd + c.aa_k1 * cbd};
    Vec gradient[3];
    if (c.k != 0) {
        // Wilson's three signed angles share the scalar triple product T of
        // the unit legs: sin(chi_i) = T / sin(theta_i), |chi_i| <= pi/2.
        const Vec normal[3] = {cross(u[1], u[2]), cross(u[2], u[0]),
                               cross(u[0], u[1])};
        double chi = 0, sin_chi[3];
        for (int i = 0; i < 3; ++i) {
            sin_chi[i] = dot(u[i], normal[i]) / sine[i];
            chi += asin(sin_chi[i]);
        }
        const double delta = chi / 3 - c.chi0;
        energy += c.k * delta * delta;
        double dE_dtriple = 0;
        for (int i = 0; i < 3; ++i) {
            const double slope =
                (2 * c.k * delta / 3)
                / (sqrt(1 - sin_chi[i] * sin_chi[i]) * sine[i]);
            dE_dtriple += slope;
            dE_dtheta[i] -= slope * sin_chi[i] * cosine[i];
        }
        for (int i = 0; i < 3; ++i)
            gradient[i] = normal[i] * dE_dtriple;
    }
    // Differentiate acos(u_j·u_k), then project dE/du onto each leg's
    // tangent plane to account for normalization.
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double slope = dE_dtheta[i] / sine[i];
        gradient[j] = gradient[j] - u[k] * slope;
        gradient[k] = gradient[k] - u[j] * slope;
    }
    if (!finite(energy))
        return invalid;
    out.energy = energy;
    for (int i = 0; i < 3; ++i) {
        out.f[i] = (u[i] * dot(u[i], gradient[i]) - gradient[i]) / length[i];
        if (!finite(out.f[i].x) || !finite(out.f[i].y) || !finite(out.f[i].z))
            return invalid;
    }
    return out;
}

/// @brief How one class2 style's tuple maps onto its law: `kAtoms` ordered
///        atoms (LAMMPS order, the coefficient row index after them in a
///        CPU tuple), `kLegs` legs x_end(l) − x_near(l), and `eval`. The
///        force on leg l acts on atom end(l) and its opposite on near(l);
///        the leg adds leg ⊗ force to the virial.
template <class Row>
struct Tuple;

template <>
struct Tuple<BondClass2Coeff> {
    static constexpr int kAtoms = 2, kLegs = 1;
    ATV_CLASS2_HD static constexpr int end(int) { return 0; }
    ATV_CLASS2_HD static constexpr int near(int) { return 1; }
    ATV_CLASS2_HD static TupleTerm<1> eval(const BondClass2Coeff& c,
                                           const Vec (&leg)[1]) {
        return bond(c, leg);
    }
};

template <>
struct Tuple<AngleClass2Coeff> {
    static constexpr int kAtoms = 3, kLegs = 2;
    ATV_CLASS2_HD static constexpr int end(int l) { return l == 0 ? 0 : 2; }
    ATV_CLASS2_HD static constexpr int near(int) { return 1; }
    ATV_CLASS2_HD static TupleTerm<2> eval(const AngleClass2Coeff& c,
                                           const Vec (&leg)[2]) {
        return angle(c, leg);
    }
};

template <>
struct Tuple<DihedralClass2Coeff> {
    static constexpr int kAtoms = 4, kLegs = 3;
    ATV_CLASS2_HD static constexpr int end(int l) { return l == 0 ? 0 : l + 1; }
    ATV_CLASS2_HD static constexpr int near(int l) { return l < 2 ? 1 : 2; }
    ATV_CLASS2_HD static TupleTerm<3> eval(const DihedralClass2Coeff& c,
                                           const Vec (&leg)[3]) {
        return dihedral(c, leg);
    }
};

template <>
struct Tuple<ImproperClass2Coeff> {
    static constexpr int kAtoms = 4, kLegs = 3;
    ATV_CLASS2_HD static constexpr int end(int l) { return l == 0 ? 0 : l + 1; }
    ATV_CLASS2_HD static constexpr int near(int) { return 1; }
    ATV_CLASS2_HD static TupleTerm<3> eval(const ImproperClass2Coeff& c,
                                           const Vec (&leg)[3]) {
        return improper(c, leg);
    }
};

} // namespace ATV::potentials::class2

#undef ATV_CLASS2_HD
