#pragma once

#include "atomiverse/electronic/smearing.h"
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu::pw::internal {

// QE 7.6 Modules/{wgauss,w1gauss}.f90 clip the exponential argument,
// but keep the Hermite polynomials at the actual energy difference.
// Apply this convention only to collinear PW MP1, after the shared μ search.
inline electronic::SmearFill
fill_pw_spectrum(const std::vector<AccReal>& energies,
                 const std::vector<AccReal>& weights, AccReal mu, AccReal width,
                 electronic::Smearing kind, int order, AccReal degeneracy,
                 int electrons) {
    auto fill = electronic::fill_occupations(energies, weights, mu, width, kind,
                                             order, degeneracy);
    if (degeneracy != 1 || kind != electronic::Smearing::methfessel_paxton
        || order != 1)
        return fill;

    const AccReal floor =
        std::exp(AccReal(-200)) * std::numbers::inv_sqrtpi_v<AccReal>;
    for (std::size_t i = 0; i < energies.size(); ++i) {
        const AccReal x = (energies[i] - mu) / width;
        if (x * x < 200)
            continue;
        const AccReal occupation = (x < 0 ? 1 : 0) - x * floor / 2;
        const AccReal entropy = (1 - 2 * x * x) * floor / 4;
        fill.n_occ += weights[i] * (occupation - fill.occ[i]);
        fill.occ[i] = occupation;
        fill.entropy += weights[i]
                        * (entropy
                           - electronic::smear_entropy_spinor(
                               energies[i], mu, width, kind, order));
    }
    if (!(std::abs(fill.n_occ - electrons) <= 1e-7)
        || !std::isfinite(fill.entropy))
        throw std::runtime_error("PW MP1: invalid weighted filling");
    return fill;
}
} // namespace ATV::cpu::pw::internal
