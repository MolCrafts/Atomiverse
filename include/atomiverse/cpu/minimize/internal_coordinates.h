#pragma once
#include "atomiverse/cpu/component/optimizer.h"
#include <memory>

namespace ATV::cpu::minimizer
{
/// @brief Fixed-cell, single-rank redundant internal-coordinate descent.
/// Uses Frame bonds, angles and proper torsions, with Cartesian descent
/// in the remaining mobile directions. Set atoms.fixed to pin anchors.
class InternalCoordinates final : public cpu::Optimizer
{
  public:
    /// @brief Construct a bounded Wilson-coordinate optimizer.
    /// @param inverse_curvature Positive initial inverse curvature [length²/energy].
    /// @param max_step Positive Cartesian and primitive step bound [length].
    explicit InternalCoordinates(double inverse_curvature = 0.01, double max_step = 0.2);
    ~InternalCoordinates() override;
    InternalCoordinates(InternalCoordinates&&) noexcept;
    InternalCoordinates(const InternalCoordinates&) = delete;
    InternalCoordinates& operator=(const InternalCoordinates&) = delete;
    InternalCoordinates& operator=(InternalCoordinates&&) = delete;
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
    /// @brief Count sparse solver work since build.
    /// @return Total LSQR iterations across molecular components.
    [[nodiscard]] BigInt inner_iterations() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
    double inverse_, cap_;
};
} // namespace ATV::cpu::minimizer
