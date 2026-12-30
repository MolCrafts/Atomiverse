#pragma once

#include <array>
#include <optional>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Keep the force component parallel to a fixed direction.
class FixLineForce final : public Component
{
  public:
    /// @brief Normalize a finite, nonzero direction once.
    /// @param dx Dimensionless x component.
    /// @param dy Dimensionless y component.
    /// @param dz Dimensionless z component.
    /// @param type_id Positive current atom type, omitted for all owned atoms.
    FixLineForce(double dx, double dy, double dz, std::optional<int> type_id = std::nullopt);

    /// @brief Identify the component.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_lineforce"; }

    /// @brief Account for time spent projecting forces.
    /// @return Modify category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }

    /// @brief Advertise the force contribution.
    /// @return Always true.
    [[nodiscard]] bool provides_force() const override { return true; }

    /// @brief Project forces after force evaluation.
    /// @return MD phase and order.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +105)};
    }

    /// @brief Validate selected type column.
    /// @param ctx Initial frame and runtime.
    void build(const BuildContext& ctx) override;

    /// @brief Seed the first Verlet kick with projected forces.
    /// @param ctx Initial force evaluation.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    /// @brief Project the forces of currently selected rows.
    /// @param ctx Current force evaluation.
    void launch(const LaunchContext& ctx) override;

  private:
    std::array<double, 3> direction_;
    std::optional<int> type_id_;
};

/// @brief Remove the force component parallel to a fixed direction.
class FixPlaneForce final : public Component
{
  public:
    /// @brief Normalize a finite, nonzero direction once.
    /// @param dx Dimensionless x component.
    /// @param dy Dimensionless y component.
    /// @param dz Dimensionless z component.
    /// @param type_id Positive current atom type, omitted for all owned atoms.
    FixPlaneForce(double dx, double dy, double dz, std::optional<int> type_id = std::nullopt);

    /// @brief Identify the component.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_planeforce"; }

    /// @brief Account for time spent projecting forces.
    /// @return Modify category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }

    /// @brief Advertise the force contribution.
    /// @return Always true.
    [[nodiscard]] bool provides_force() const override { return true; }

    /// @brief Project forces after force evaluation.
    /// @return MD phase and order.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +105)};
    }

    /// @brief Validate selected type column.
    /// @param ctx Initial frame and runtime.
    void build(const BuildContext& ctx) override;

    /// @brief Seed the first Verlet kick with projected forces.
    /// @param ctx Initial force evaluation.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    /// @brief Project the forces of currently selected rows.
    /// @param ctx Current force evaluation.
    void launch(const LaunchContext& ctx) override;

  private:
    std::array<double, 3> direction_;
    std::optional<int> type_id_;
};

} // namespace ATV::cpu::md
