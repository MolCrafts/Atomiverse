/// @file core/internal/angle_harmonic.h
/// @brief Host validation shared by angles with K and theta0 tables.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::internal
{

inline void validate_angle_harmonic(const std::vector<double>& K, const std::vector<double>& theta0,
                                    const char* style = "AngleHarmonic")
{
    if (K.empty() || K.size() != theta0.size())
    {
        throw std::invalid_argument(std::string(style) + ": supply nonempty K and "
                                                         "theta0 tables of equal length");
    }
    for (std::size_t i = 0; i < K.size(); ++i)
    {
        if (!std::isfinite(K[i]) || !std::isfinite(theta0[i]))
            throw std::invalid_argument(std::string(style) + ": coefficients must be finite");
    }
}

} // namespace ATV::internal
