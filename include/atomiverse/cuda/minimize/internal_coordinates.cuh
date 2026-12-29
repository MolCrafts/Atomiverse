#pragma once
#include "atomiverse/cuda/component/optimizer.cuh"
#include <memory>

namespace ATV::cuda::minimizer
{
/// @brief Fixed-cell, single-device redundant internal-coordinate descent.
/// Uses Frame bonds, angles and proper torsions, with Cartesian descent
/// in the remaining mobile directions. Set atoms.fixed to pin anchors.
class InternalCoordinates final : public cuda::Optimizer
{
  public:
    /// @brief Construct a bounded Wilson-coordinate optimizer.
    /// @param inverse_curvature Positive initial inverse curvature [length²/energy].
    /// @param max_step Positive Cartesian and primitive step bound [length].
    explicit InternalCoordinates(double inverse_curvature = 0.01, double max_step = 0.2);
    ~InternalCoordinates() override;
    InternalCoordinates(const InternalCoordinates&) = delete;
    InternalCoordinates& operator=(const InternalCoordinates&) = delete;
    InternalCoordinates& operator=(InternalCoordinates&&) = delete;
    InternalCoordinates(InternalCoordinates&&) noexcept;
    /// @brief Identify the optimizer.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "internal_coordinates"; }
    /// @brief Register direction, line search and metric publication.
    /// @return Minimizer phase bindings.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    /// @brief Resolve topology and reserve scratch.
    /// @param ctx Driver build context.
    void build(const BuildContext& ctx) override;
    /// @brief Execute one optimizer phase.
    /// @param ctx Current minimizer stage.
    void launch(const LaunchContext& ctx) override;
    /// @brief Request the full virial for accepted and restored states.
    /// @return True for every force evaluation.
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    /// @brief Retain the final iteration count and release device scratch.
    /// @param ctx Driver teardown context.
    void destroy(const DestroyContext& ctx) override;
    /// @brief Count sparse solver work since build.
    /// @return Total LSQR iterations across molecular components.
    [[nodiscard]] BigInt inner_iterations() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
    double inverse_, cap_;
    BigInt iterations_ = 0;
};
} // namespace ATV::cuda::minimizer
