/// @file cpu/scf/internal/linearized_level.h
/// @brief Linearized diagonal spectral self-energy for one RHF orbital.
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal
{
/// @brief Return the quasiparticle energy [Hartree] and dimensionless Z at the RHF energy.
inline std::pair<double, double> linearized_level(int p, int n_occ, const RealVector& eps_raw, const auto& omega,
                                                  const RealMatrix& tdm)
{
    // Re[1/(d ± iη)] and its derivative share one reciprocal.
    // Accumulate all modes in O(n_mo * nov) per orbital without storing poles.
    constexpr double eta = 1e-8; // Hartree
    constexpr double eta2 = eta * eta;
    const double ep = eps_raw(p);
    const int nov = static_cast<int>(omega.size());
    const int n_mo = static_cast<int>(eps_raw.size());
    double sigma = 0.0;
    double derivative = 0.0;
    for (int s = 0; s < nov; ++s)
    {
        for (int m = 0; m < n_mo; ++m)
        {
            const double d = ep - eps_raw(m) + (m < n_occ ? omega(s) : -omega(s));
            const double inverse = 1.0 / (d * d + eta2);
            const double weight = tdm(m, s) * tdm(m, s) * inverse;
            sigma += weight * d;
            derivative += weight * (eta2 - d * d) * inverse;
        }
    }
    // At resonance a coupling of eta gives slope one, up to reciprocal roundoff.
    const double denominator = 1.0 - derivative;
    if (!std::isfinite(sigma) || !std::isfinite(derivative) ||
        std::abs(denominator) <= std::numeric_limits<double>::epsilon())
        throw std::runtime_error("G0W0::run: nonfinite or singular self-energy linearization");
    const double z = 1.0 / denominator;
    const double energy = ep + z * sigma;
    if (!std::isfinite(z) || !std::isfinite(energy))
        throw std::runtime_error("G0W0::run: nonfinite linearized quasiparticle result");
    return {energy, z};
}

} // namespace ATV::cpu::scf::internal
