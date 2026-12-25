#pragma once

namespace ATV::minimizer {

/// @brief Recurrence for the conjugate-gradient direction d = -g + β d_prev.
enum class CGFormula {
    PolakRibierePlus, ///< β = max(0, g·(g − g_prev) / ‖g_prev‖²).
    FletcherReeves,   ///< β = ‖g‖² / ‖g_prev‖².
};

} // namespace ATV::minimizer
