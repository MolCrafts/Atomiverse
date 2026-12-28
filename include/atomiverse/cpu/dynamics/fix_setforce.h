#pragma once

#include <array>
#include <optional>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Replace selected force components during single-rank Verlet.
class FixSetForce final : public Component
{
  public:
    /// @brief Leave each absent component unchanged.
    /// @param fx Finite x force in run units or nullopt.
    /// @param fy Finite y force in run units or nullopt.
    /// @param fz Finite z force in run units or nullopt.
    /// @param type_id Positive current atom type or nullopt for all atoms.
    FixSetForce(std::optional<double> fx, std::optional<double> fy, std::optional<double> fz,
                std::optional<int> type_id = std::nullopt);

    /// @brief Read the last selected total before replacement.
    /// @return Incoming x, y and z force sums in run units.
    [[nodiscard]] std::array<double, 3> original_force() const { return original_; }
    /// @brief Identify the component.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_setforce"; }

    /// @brief Account for time spent replacing forces.
    /// @return Modify category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }

    /// @brief Advertise the force contribution.
    /// @return Always true.
    [[nodiscard]] bool provides_force() const override { return true; }

    /// @brief Replace forces after force evaluation.
    /// @return MD phase and order.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +105)};
    }

    /// @brief Validate selected type column.
    /// @param ctx Initial frame and runtime.
    void build(const BuildContext& ctx) override;

    /// @brief Seed the first Verlet kick with modified forces.
    /// @param ctx Initial force evaluation.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    /// @brief Replace the forces of currently selected rows.
    /// @param ctx Current force evaluation.
    void launch(const LaunchContext& ctx) override;

  private:
    const std::array<std::optional<double>, 3> force_;
    const std::optional<int> type_id_;
    std::array<double, 3> original_{};
};
} // namespace ATV::cpu::md
