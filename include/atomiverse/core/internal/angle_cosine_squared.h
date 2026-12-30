#pragma once
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::internal
{
inline void validate_angle_cosine_squared(const std::vector<double>& K, const std::vector<double>& theta0,
                                          const char* style = "AngleCosineSquared")
{
    if (K.empty() || K.size() != theta0.size())
        throw std::invalid_argument(std::string(style) + ": K and theta0 must have equal nonzero length");
    for (size_t i = 0; i < K.size(); ++i)
    {
        if (!std::isfinite(K[i]) || !std::isfinite(theta0[i]))
            throw std::invalid_argument(std::string(style) + ": coefficients must be finite");
    }
}
} // namespace ATV::internal
