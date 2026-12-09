#pragma once
#include <array>

namespace ATV {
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
} // namespace ATV
