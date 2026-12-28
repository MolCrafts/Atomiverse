#pragma once
#include "atomiverse/core/minimize/distance.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/component/optimizer.cuh"
#include <map>
#include <memory>

namespace ATV::cuda::minimizer
{
/// @brief Require both distance feasibility and tangent stationarity.
class DistanceConverged final : public Criterion
{
  public:
    /// @brief Set simultaneous stopping thresholds.
    /// @param force Maximum atomic projected force norm [force].
    /// @param tolerance Maximum fractional distance error.
    explicit DistanceConverged(double force, double tolerance = 1e-12);
    /// @brief Identify the termination policy.
    /// @return Driver stop reason.
    [[nodiscard]] std::string name() const override { return "distance_converged"; }
    /// @brief Require this verdict for convergence.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    /// @brief Judge the terminal metrics.
    /// @param state Last committed iteration.
    /// @return Converged if both bounds hold.
    Verdict verdict(const LoopState& state) override;

  private:
    [[nodiscard]] DevicePolicy device_policy() const override;
    ATV::minimizer::internal::DistanceThresholds thresholds_;
};

/// @brief Fixed-cell projected descent on selected Frame bonds, with DistanceConverged.
class ProjectedGradient final : public Optimizer
{
  public:
    /// @brief Select constraints by bond type.
    /// @param targets Bond type to target length [length].
    /// @param scale Initial descent scale [length/force].
    /// @param max_step Maximum trial displacement before projection [length].
    /// @param tolerance Fractional distance tolerance.
    /// @param projections Newton correction budget per component.
    /// @param trials Armijo evaluation budget.
    explicit ProjectedGradient(std::map<int, double> targets, double scale = 0.1, double max_step = 0.2,
                               double tolerance = 1e-12, int projections = 32, int trials = 32);
    ~ProjectedGradient() override;
    ProjectedGradient(const ProjectedGradient&) = delete;
    ProjectedGradient& operator=(const ProjectedGradient&) = delete;
    ProjectedGradient& operator=(ProjectedGradient&&) = delete;
    ProjectedGradient(ProjectedGradient&&) noexcept;
    /// @brief Identify the optimizer.
    /// @return Driver name.
    [[nodiscard]] std::string name() const override { return "projected_gradient"; }
    /// @brief Schedule descent and tangent projection.
    /// @return Search and post-force bindings.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    /// @brief Enqueue a search or project the physical force.
    /// @param ctx Active stage.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the workspace.
    /// @param ctx Run teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    friend class Minimize;
    struct State;
    std::unique_ptr<State> state_;
    std::map<int, double> targets_;
    double scale_, cap_, tol_;
    int projections_, trials_;
    void setup_output(const LaunchContext& /*ctx*/) override;
    void prepare(cpu::Frame& /*host*/, const BuildContext& /*ctx*/);
    void finish(cpu::Frame& /*host*/, const BuildContext& /*ctx*/);
};
} // namespace ATV::cuda::minimizer
