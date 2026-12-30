#pragma once
#include "atomiverse/cpu/frame/internal/search_axes.h"

#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/optimizer.h"
#include <optional>

namespace ATV::cpu::minimizer
{

/// @brief Mass-weighted steepest descent for fixed-cell Minimize.
/// Each mobile atom takes alpha times its acceleration, even if energy rises.
/// No displacement history is kept. ForceConverged judges the measurements.
class SteepestDescent final : public cpu::Optimizer
{
  public:
    /// @brief Set the fixed step and optional per-atom displacement bound.
    /// @param alpha Positive acceleration multiplier in squared run time units.
    /// @param max_step Positive length in run units, uncapped if omitted.
    explicit SteepestDescent(double alpha, std::optional<double> max_step = std::nullopt);

    /// @brief Identify the optimizer.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "steepest_descent"; }

    /// @brief Register the update and measurement phases.
    /// @return Minimize phase bindings.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::minimizer::Phase::search_direction, 0),
                ATV::make_binding(ATV::minimizer::Phase::convergence_check, 0)};
    }

    /// @brief Validate the mask and mobile masses and reset measurements.
    /// @param ctx Driver build context.
    void build(const cpu::BuildContext& ctx) override;

    /// @brief Move mobile atoms or publish force and energy metrics.
    /// @param ctx Current phase and Frame.
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Read the most recent convergence check.
    /// @return Metrics in run units.
    [[nodiscard]] const ConvergenceMetrics& metrics() const { return metrics_; }

  private:
    double alpha_;
    std::optional<double> max_step_;
    cpu::internal::SearchAxes mask_;
    ConvergenceMetrics metrics_{};
    bool measured_ = false;
};

} // namespace ATV::cpu::minimizer
