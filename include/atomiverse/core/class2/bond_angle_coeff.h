#pragma once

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
} // namespace ATV
