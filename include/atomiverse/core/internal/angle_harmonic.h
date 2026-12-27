/// @file core/internal/angle_harmonic.h
/// @brief Host validation shared by both harmonic angle evaluators.
#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::internal {

inline void validate_angle_harmonic(const std::vector<double>& K,
                                    const std::vector<double>& theta0) {
    if (K.empty() || K.size() != theta0.size())
        throw std::invalid_argument("AngleHarmonic: supply nonempty K and "
                                    "theta0 tables of equal length");
    for (std::size_t i = 0; i < K.size(); ++i)
        if (!std::isfinite(K[i]) || !std::isfinite(theta0[i]))
            throw std::invalid_argument(
                "AngleHarmonic: coefficients must be finite");
}

} // namespace ATV::internal
