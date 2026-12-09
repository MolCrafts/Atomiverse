/// @file potentials/class2/coefficients.h
/// @brief LAMMPS class2 bonded coefficient rows (`bond_style class2`,
///        `angle_style class2`, `dihedral_style class2`, `improper_style
///        class2`), keyed by topology type and shared by the CPU and CUDA
///        styles and the per-tuple laws of `potentials/class2/terms.h`.
#pragma once

#include <array>

namespace ATV {
/// @brief PCFF bond row keyed by topology type. r0 is a length,
/// and k2, k3, k4 have units of energy / length to the corresponding power.
struct BondClass2Coeff {
    int type_id;
    double r0, k2, k3, k4;
};

/// @brief PCFF angle row in ordered 1-2-3 convention. theta0 is in radians,
/// and k2, k3, k4 are energy / radian to the corresponding power.
/// bb_m is energy / length², ba_n1 and ba_n2 are energy / (length radian).
/// Each coupling has its own two equilibrium lengths (1-2, 2-3).
struct AngleClass2Coeff {
    int type_id;
    double theta0, k2, k3, k4;
    double bb_m, bb_r1, bb_r2;
    double ba_n1, ba_n2, ba_r1, ba_r2;
};
/// @brief PCFF torsion parameters for one ordered 1-2-3-4 source type.
/// Harmonic triples are in n=1,2,3 order. Lengths use run units and angles
/// use radians. k is energy, mbt/ebt amplitudes are energy/length, at
/// amplitudes are energy/radian, aat_m is energy/radian², bb13_n energy/length².
struct DihedralClass2Coeff {
    int type_id;
    std::array<double, 3> k, phase;
    std::array<double, 3> mbt_a;
    double mbt_r2;
    std::array<double, 3> ebt_b, ebt_c;
    double ebt_r1, ebt_r3;
    std::array<double, 3> at_d, at_e;
    double at_theta1, at_theta2, aat_m, aat_theta1, aat_theta2;
    double bb13_n, bb13_r1, bb13_r3;
};
/// @brief PCFF Wilson inversion and AngleAngle coefficients for ordered A-B-C-D.
/// B is central. k and aa_k1…3 use energy/radian². chi0 and the equilibrium
/// angles ABC, ABD, CBD (aa_theta1…3) are in radians.
struct ImproperClass2Coeff {
    int type_id;
    double k, chi0, aa_k1, aa_k2, aa_k3, aa_theta1, aa_theta2, aa_theta3;
};
} // namespace ATV
