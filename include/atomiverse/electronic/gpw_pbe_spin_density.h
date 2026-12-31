#pragma once

#include <limits>

namespace ATV::electronic
{

/// @brief Smallest density of a spin channel in a point that is evaluated [Bohr^-3].
inline constexpr double kGpwPbeDensityFloor = 1.0e4 * std::numeric_limits<double>::epsilon();

/// @brief Prepare collinear GPW PBE densities for a point evaluation with the XC
/// density cutoff.
/// @param alpha Alpha spin density [Bohr^-3], replaced by its functional input.
/// @param beta Beta spin density [Bohr^-3], replaced by its functional input.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void prepare_gpw_pbe_spin_density(double& alpha, double& beta)
{

    constexpr double cutoff = 1.0e-10;
    alpha = alpha < 0.0 ? 0.0 : alpha;
    beta = beta < 0.0 ? 0.0 : beta;
    if (alpha + beta <= cutoff)
    {
        alpha = beta = 0.0;
    }
    else
    {
        alpha = alpha < kGpwPbeDensityFloor ? kGpwPbeDensityFloor : alpha;
        beta = beta < kGpwPbeDensityFloor ? kGpwPbeDensityFloor : beta;
    }
}

} // namespace ATV::electronic
