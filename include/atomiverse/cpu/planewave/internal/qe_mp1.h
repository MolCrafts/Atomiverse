#pragma once

#include "atomiverse/electronic/smearing.h"
#include <cmath>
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
    if (degeneracy != 1 || kind != electronic::Smearing::methfessel_paxton
        || order != 1)
        return electronic::fill_occupations(energies, weights, mu, width, kind,
                                            order, degeneracy);
    if (energies.size() != weights.size() || !(width > 0))
        throw std::invalid_argument("PW MP1: invalid spectrum or width");

    // Match the shared mp_terms division below the cap. Multiply by g
    // before the second x to avoid squaring extreme offsets.
    constexpr double sqrt_pi = 1.77245385090551602729;
    const double edge = std::sqrt(200.);
    const double floor = std::exp(-200.) / sqrt_pi;
    electronic::SmearFill fill;
    fill.occ.reserve(energies.size());
    for (std::size_t i = 0; i < energies.size(); ++i) {
        const double x = (energies[i] - mu) / width;
        const double g =
            std::abs(x) >= edge ? floor : std::exp(-x * x) / sqrt_pi;
        const double h = x * g / 2;
        const double f = (x < edge ? 0.5 * std::erfc(x) : 0.) - h;
        fill.occ.push_back(f);
        fill.n_occ += weights[i] * f;
        fill.entropy += weights[i] * (0.25 * g - x * h);
    }
    if (!(std::abs(fill.n_occ - electrons) <= 1e-10)
        || !std::isfinite(fill.entropy))
        throw std::runtime_error("PW MP1: invalid weighted filling");
    return fill;
}
} // namespace ATV::cpu::pw::internal
