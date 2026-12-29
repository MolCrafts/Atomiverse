#pragma once

#include <array>
#include <optional>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Replace selected force components by their group means plus offsets.
/// Single-rank Verlet only. Adds no energy or virial.
class FixAveForce final : public Component
{
  public:
    /// @brief Specify constant offsets. A missing offset preserves that axis.
    /// @param fx X offset in run force units.
    /// @param fy Y offset in run force units.
    /// @param fz Z offset in run force units.
    /// @param type_id Positive current atom type, omitted for all owned atoms.
    FixAveForce(std::optional<double> fx, std::optional<double> fy, std::optional<double> fz,
                std::optional<int> type_id = std::nullopt);

    /// @brief Read the last group total before replacement, including disabled axes.
    /// @return XYZ sums in run force units, zero before evaluation or for an empty group.
    [[nodiscard]] std::array<double, 3> last_original_force() const { return original_; }

    /// @brief Identify the component.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_aveforce"; }

    /// @brief Account for time spent averaging forces.
    /// @return Modify category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }

    /// @brief Advertise the force contribution.
    /// @return Always true.
    [[nodiscard]] bool provides_force() const override { return true; }

    /// @brief Average forces after force evaluation.
    /// @return MD phase and order.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +105)};
    }

    /// @brief Validate selected type column.
    /// @param ctx Initial frame and runtime.
    void build(const BuildContext& ctx) override;

    /// @brief Seed the first Verlet kick with averaged forces.
    /// @param ctx Initial force evaluation.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    /// @brief Average the forces of currently selected rows.
    /// @param ctx Current force evaluation.
    void launch(const LaunchContext& ctx) override;

  private:
    std::array<std::optional<double>, 3> offsets_;
    std::optional<int> type_id_;
    std::array<double, 3> original_{};
};
} // namespace ATV::cpu::md
