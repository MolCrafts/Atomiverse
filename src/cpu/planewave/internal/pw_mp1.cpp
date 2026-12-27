#include "atomiverse/cpu/planewave/internal/pw_mp1.h"

#include <cmath>
#include <numbers>

namespace ATV::cpu::pw::internal {
electronic::SmearFill fill_mp1(const std::vector<AccReal>& levels,
                               const std::vector<AccReal>& weights, AccReal mu,
                               AccReal width) {
    // QE 7.6 Modules/{wgauss,w1gauss}.f90 at -x, order one.
    // Only the exponential saturates. Multiply by g before the second x
    // so that large offsets do not overflow an intermediate square.
    constexpr double norm = std::numbers::inv_sqrtpi;
    const double edge = std::sqrt(200.);
    const double floor = norm * std::exp(-200.);
    electronic::SmearFill result;
    result.occ.reserve(levels.size());
    for (std::size_t i = 0; i < levels.size(); ++i) {
        const double x = (levels[i] - mu) / width;
        const double g = std::abs(x) >= edge ? floor : norm * std::exp(-x * x);
        const double h = 0.5 * x * g;
        const double f = (x < edge ? 0.5 * std::erfc(x) : 0.) - h;
        result.occ.push_back(f);
        result.n_occ += weights[i] * f;
        result.entropy += weights[i] * (0.25 * g - x * h);
    }
    return result;
}
} // namespace ATV::cpu::pw::internal
