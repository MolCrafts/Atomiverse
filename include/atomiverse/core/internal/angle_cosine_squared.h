/// Port of src/MOLECULE/angle_cosine_squared.cpp (coeff and compute) and
/// src/angle.cpp (ev_tally), c7ae612a9497437412cb787b78769570f48653dd.
/// Copyright (2003) Sandia Corporation. GNU General Public License.
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::internal {
inline void validate_angle_cosine_squared(const std::vector<double>& K,
                                          const std::vector<double>& theta0) {
    if (K.empty() || K.size() != theta0.size())
        throw std::invalid_argument(
            "AngleCosineSquared: K and theta0 must have equal nonzero length");
    for (size_t i = 0; i < K.size(); ++i) {
        if (!std::isfinite(K[i]) || !std::isfinite(theta0[i]))
            throw std::invalid_argument(
                "AngleCosineSquared: coefficients must be finite");
    }
}
} // namespace ATV::internal
