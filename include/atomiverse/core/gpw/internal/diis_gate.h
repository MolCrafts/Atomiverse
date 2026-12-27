#pragma once

#include <cmath>

namespace ATV::gpw::internal {

// Relative Gram diagonal shift for multigrid RKS. sqrt(FP64 epsilon)
// limits amplification of roundoff in nearly dependent residuals.
inline constexpr double multigrid_diis_shift = 0x1p-26;

/// @brief Decide whether to keep the density that produced the physical KS matrix.
/// @param previous Previous energy [Ha], NaN before the first KS build.
/// @param energy Current energy [Ha].
/// @param residual Maximum absolute orthonormal commutator entry over spins and k [Ha].
/// @param tol Strict energy change threshold [Ha].
/// @param residual_tol Strict residual threshold [Ha].
/// @return Whether to skip mixing and the orbital and density updates.
/// The driver still polls all criteria after the stages.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline bool diis_gate(double previous, double energy, double residual,
                          double tol, double residual_tol) {
    return !std::isnan(previous) && std::abs(energy - previous) < tol
           && residual < residual_tol;
}

} // namespace ATV::gpw::internal
