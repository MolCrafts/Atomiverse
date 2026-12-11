#pragma once

#include <limits>

namespace ATV::electronic {

/// @brief Prepare collinear GPW PBE densities for a point evaluation, following
/// CP2K 2026.2 xc_libxc.F (libxc_lsd_calc) and the XC density cutoff.
/// @param alpha Alpha spin density [Bohr^-3], replaced by its functional input.
/// @param beta Beta spin density [Bohr^-3], replaced by its functional input.
#ifdef __CUDACC__
__host__ __device__
#endif
    inline void prepare_gpw_pbe_spin_density(double& alpha, double& beta) {
    constexpr double floor = 1.0e4 * std::numeric_limits<double>::epsilon();
    constexpr double cutoff = 1.0e-10;
    alpha = alpha < 0.0 ? 0.0 : alpha;
    beta = beta < 0.0 ? 0.0 : beta;
    if (alpha + beta <= cutoff) {
        alpha = beta = 0.0;
    } else {
        alpha = alpha < floor ? floor : alpha;
        beta = beta < floor ? floor : beta;
    }
}

} // namespace ATV::electronic
