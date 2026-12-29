/// @file cuda/minimize/line_search_mode.cuh
/// @brief Line-search policy of `cuda::minimizer::CG` and `cuda::minimizer::LBFGS`.
#pragma once

namespace ATV::cuda::minimizer
{

/// @brief Which line-search policy an optimizer uses for its step.
enum class LineSearchMode
{
    Fixed,      ///< One step of the configured size, without a trial.
    Armijo,     ///< Backtracking that enforces sufficient decrease only.
    StrongWolfe ///< Bracketing and bisection that enforce the strong-Wolfe conditions.
};

} // namespace ATV::cuda::minimizer
