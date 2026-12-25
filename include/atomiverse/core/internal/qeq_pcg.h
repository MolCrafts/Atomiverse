#pragma once

namespace ATV::internal::qeq {
inline constexpr int max_iterations = 500;
// Squared relative norms in the inverse hardness metric, per right-hand side.
inline constexpr double residual_tol_sq = 1e-26;
inline constexpr double recomputed_tol_sq = 1e-24;
} // namespace ATV::internal::qeq
