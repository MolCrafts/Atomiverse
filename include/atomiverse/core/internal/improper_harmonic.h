/// @file core/internal/improper_harmonic.h
/// @brief Signed harmonic improper law for CPU and CUDA.
#pragma once

#include "atomiverse/core/dihedral_geom.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::internal {

inline void validate_improper_harmonic(const std::vector<double>& K,
                                       const std::vector<double>& chi0) {
    if (K.empty() || K.size() != chi0.size()) {
        throw std::invalid_argument(
            "ImproperHarmonic: K and chi0 must be non-empty and same size");
    }
    for (std::size_t t = 0; t < K.size(); ++t) {
        if (!std::isfinite(K[t]) || !std::isfinite(chi0[t])) {
            throw std::invalid_argument(
                "ImproperHarmonic: non-finite K or chi0 at type "
                + std::to_string(t));
        }
    }
}

// Use the principal signed angle. The displacement itself is not wrapped.
ATV_GEOM_HD inline void improper_harmonic(double K, double chi0,
                                          const dihedral_geom::Geometry& g,
                                          double& energy, double& first,
                                          double& second) {
    const double dchi = atan2(g.sin_phi, g.cos_phi) - chi0;
    energy = K * dchi * dchi;
    first = 2.0 * K * dchi;
    second = 2.0 * K;
}

} // namespace ATV::internal
