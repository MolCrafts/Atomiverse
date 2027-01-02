/// @file src/cpu/semiempirical/xtb_sto_ng.h
/// @brief Scaled and normalized Gaussian expansions of Slater orbitals.
#pragma once
#include "xtb_stewart.h"
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace ATV::cpu::semiempirical::internal::basis
{
inline constexpr double kPi = std::numbers::pi;

/// @brief Expand a Slater s, p or d orbital in `ng` normalized Gaussians.
/// @param ng Number of primitives.
/// @param n Principal quantum number.
/// @param l Angular momentum, 0, 1 or 2.
/// @param zeta Slater exponent [1/Bohr].
/// @param alpha Output, `ng` exponents [1/Bohr^2].
/// @param coeff Output, `ng` coefficients including the primitive norms.
/// @throws std::runtime_error for an expansion that is not tabulated.
inline void sto_ng(int ng, int n, int l, double zeta, double* alpha, double* coeff)
{
    for (const auto& row : kStewart)
    {
        if (row.ng != ng || row.n != n || row.l != l)
            continue;
        for (int i = 0; i < ng; ++i)
        {
            const double a = alpha[i] = row.alpha[i] * (zeta * zeta);
            // Cartesian norm (2a/pi)^(3/4) (4a)^(l/2), divided by sqrt((2l-1)!!).
            const double norm =
                std::pow(2.0 * a / kPi, 0.75) * (l == 2 ? 4 * a / std::numbers::sqrt3 : (l ? std::sqrt(4.0 * a) : 1.0));
            coeff[i] = row.coeff[i] * norm;
        }
        return;
    }
    throw std::runtime_error("xTB basis: no Stewart STO-" + std::to_string(ng) + "G for n=" + std::to_string(n) +
                             " l=" + std::to_string(l) + "; add a row to src/cpu/semiempirical/xtb_stewart.h");
}

} // namespace ATV::cpu::semiempirical::internal::basis
