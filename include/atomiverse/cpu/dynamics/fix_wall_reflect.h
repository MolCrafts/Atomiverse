#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Reflect all owned atoms across one fixed plane after the Verlet drift.
/// Register faces in the desired order. Each acts once per step, only on
/// strict crossings. The normal axis must be nonperiodic.
class FixWallReflect final : public Component
{
  public:
    /// @brief Define one specular boundary in run units.
    /// @param axis Normal dimension (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Finite plane coordinate [length].
    FixWallReflect(int axis, int side, double wall_pos);

    /// @brief Identify this component.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_wall_reflect"; }
    /// @brief Cartesian normal.
    /// @return Axis index (0, 1 or 2).
    [[nodiscard]] int axis() const noexcept { return axis_; }

    /// @brief Account for the reflection as a fix.
    /// @return Modify profile category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Schedule before neighbor and force processing.
    /// @return MD post-integrate binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_integrate, 0)};
    }
    /// @brief Reject a periodic wall normal.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Mirror overshoot and reverse normal velocity.
    /// @param ctx Frame and runtime after the drift.
    void launch(const LaunchContext& ctx) override;

  private:
    int axis_;
    int side_;
    double plane_;
};

} // namespace ATV::cpu::md
