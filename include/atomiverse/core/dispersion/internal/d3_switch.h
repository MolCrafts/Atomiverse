#pragma once
#include <cmath>

namespace ATV::dispersion::internal {
// xtb disp/cutoff.f90 smooth_cutoff. Apply before the C6 contraction so
// its coordination derivative also sees the switched energy.
#ifdef __CUDACC__
__host__ __device__
#endif
    inline void switch_d3_pair(double r2, double cutoff, double width,
                               double& energy, double& derivative_over_r) {
    if (width <= 0)
        return;
    const double r = std::sqrt(r2);
    const double span = width < cutoff ? width : cutoff;
    if (r > cutoff - span) {
        const double x = (cutoff - r) / span;
        const double sw = x * x * x * (10 + x * (-15 + 6 * x));
        const double ds = -30 * x * x * (1 - x) * (1 - x) / span;
        derivative_over_r = sw * derivative_over_r + ds * energy / r;
        energy *= sw;
    }
}
} // namespace ATV::dispersion::internal
