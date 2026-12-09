#pragma once

namespace ATV {
/// @brief PCFF Wilson inversion and AngleAngle coefficients for ordered A-B-C-D.
/// B is central. k and aa_k1…3 use energy/radian². chi0 and the equilibrium
/// angles ABC, ABD, CBD (aa_theta1…3) are in radians.
struct ImproperClass2Coeff {
    int type_id;
    double k, chi0, aa_k1, aa_k2, aa_k3, aa_theta1, aa_theta2, aa_theta3;
};
} // namespace ATV
