#pragma once

#include <map>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Add linear drag to owned atoms without contributing energy or virial.
class FixViscous final : public Component
{
  public:
    /// @brief Set the drag coefficient for all positive atom types.
    /// @param gamma Finite signed force per velocity in run units.
    /// @param scales Dimensionless multipliers keyed by positive type ID.
    /// Unlisted types use one. Unused entries have no effect.
    explicit FixViscous(double gamma, const std::map<int, double>& scales = {});

    /// @brief Identify the component.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_viscous"; }

    /// @brief Account for time spent adding drag.
    /// @return Modify category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }

    /// @brief Advertise the force contribution.
    /// @return Always true.
    [[nodiscard]] bool provides_force() const override { return true; }

    /// @brief Schedule drag after force evaluation.
    /// @return MD phase and order.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    /// @brief Validate owned atom types and velocity columns.
    /// @param ctx Initial frame and runtime.
    void build(const BuildContext& ctx) override;

    /// @brief Seed the first Verlet kick with drag at the initial velocity.
    /// @param ctx Initial force evaluation.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    /// @brief Subtract gamma times the current velocity from each force.
    /// @param ctx Current force evaluation.
    void launch(const LaunchContext& ctx) override;

  private:
    const double gamma_;
    std::vector<double> dense_;
    std::vector<std::pair<int, double>> sparse_;
};

} // namespace ATV::cpu::md
