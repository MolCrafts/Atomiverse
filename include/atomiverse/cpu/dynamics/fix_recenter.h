/// @file cpu/dynamics/fix_recenter.h
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include <array>
#include <optional>
#include <variant>
#include <vector>

namespace ATV::cpu::md
{
/// @brief Translate a static group after drift using an unwrapped center of mass.
/// Only the overlap with the measured group contributes to moving its center.
class FixRecenter final : public Component
{
  public:
    /// @brief Non-numeric axis choices. Initial refers to the center before the first drift.
    enum class Axis
    {
        disabled,
        initial
    };
    /// @brief Cartesian targets in run length units or an Axis choice.
    using Target = std::array<std::variant<Axis, double>, 3>;

    /// @brief Specify a translation for local Verlet integration.
    /// @param target Cartesian targets in x, y, z order [length].
    /// @param group_mask Measure atoms sharing any of these positive bits, default all.
    /// @param shift_mask Move atoms sharing any of these positive bits, default the measured group.
    explicit FixRecenter(Target target, std::optional<int> group_mask = std::nullopt,
                         std::optional<int> shift_mask = std::nullopt);

    /// @brief Inspect the requested targets, including initial and disabled axes.
    /// @return Cartesian targets [length] or axis choices in x, y, z order.
    [[nodiscard]] const Target& target() const noexcept { return target_; }
    /// @brief Inspect the group used to measure the center.
    /// @return Membership bits, or nullopt for all atoms.
    [[nodiscard]] std::optional<int> group_mask() const noexcept { return group_mask_; }
    /// @brief Inspect the group translated after drift.
    /// @return Membership bits, or nullopt when omitted or equal to group_mask().
    [[nodiscard]] std::optional<int> shift_mask() const noexcept { return shift_mask_; }

    /// @brief Identify the component.
    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "fix_recenter"; }
    /// @brief Account for the translation as a position modifier.
    /// @return Modify profile category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Schedule after drift and before neighbor processing.
    /// @return One initial integration binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 300)};
    }
    /// @brief Request identity tracking for mask selections.
    /// @return True when either group uses a mask.
    [[nodiscard]] bool requires_tag_index() const override { return group_mask_ || shift_mask_; }
    /// @brief Cache group membership, total mass and any initial target.
    /// @param ctx Starting state.
    void build(const BuildContext& ctx) override;
    /// @brief Measure the center and translate owned positions only.
    /// @param ctx State after drift.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the trajectory.
    /// @param ctx Ending run.
    void destroy(const DestroyContext& ctx) override;
    /// @brief Latest center before translation.
    /// @return Unwrapped coordinates [length].
    [[nodiscard]] std::array<double, 3> com() const noexcept { return com_; }
    /// @brief Latest displacement of the shift group.
    /// @return Cartesian displacement [length].
    [[nodiscard]] std::array<double, 3> shift() const noexcept { return shift_; }
    /// @brief Magnitude of the latest displacement.
    /// @return Euclidean norm [length].
    [[nodiscard]] double distance() const noexcept;

  private:
    struct Selection
    {
        std::vector<TagInt> tags;
        std::vector<int> rows;
    };
    [[nodiscard]] std::array<double, 3> center(const Frame& frame) const;
    Target target_;
    std::optional<int> group_mask_, shift_mask_;
    Selection measured_, moved_;
    const Context* owner_ = nullptr;
    std::uint64_t revision_ = 0;
    double inv_mass_ = 0;
    std::array<double, 3> initial_{}, com_{}, shift_{};
};
} // namespace ATV::cpu::md
