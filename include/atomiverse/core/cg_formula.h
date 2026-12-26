#pragma once

namespace ATV::minimizer {

/// @brief Recurrence for the conjugate-gradient direction d = -g + β d_prev.
enum class CGFormula {
    PolakRibierePlus, ///< β = max(0, g·(g − g_prev) / ‖g_prev‖²).
    FletcherReeves,   ///< β = ‖g‖² / ‖g_prev‖².
};

namespace internal {
// For positive norms, g·d < 0 iff g·d_prev < ‖g_prev‖². Compare
// before division so a rounded β cannot turn zero slope into descent.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double fletcher_reeves_beta(double norm2, double prev_norm2,
                                       double prev_slope) {
    return norm2 > 0 && prev_norm2 > 0 && prev_slope < prev_norm2
               ? norm2 / prev_norm2
               : 0;
}
} // namespace internal
} // namespace ATV::minimizer
