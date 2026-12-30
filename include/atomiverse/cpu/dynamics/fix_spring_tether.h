/// @file cpu/dynamics/fix_spring_tether.h
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace ATV::cpu::md
{
/// @brief Harmonic restraint on the projected distance from a fixed point to an unwrapped center of mass.
///
/// A single-rank Verlet bias. Each selected atom receives its mass fraction of
/// the group force. The spring adds potential energy and no virial.
class FixSpringTether final : public cpu::Bias
{
  public:
    /// @brief Define one spring for the entire group.
    /// @param K Positive stiffness [run energy / length²].
    /// @param anchor Fixed coordinates [length]. Omit an axis with std::nullopt.
    /// @param r0 Nonnegative equilibrium distance [length].
    /// @param group_mask Match any shared bit of atoms.group_mask, or omit for all owned atoms.
    ///        Supply one nonnegative integer per atom with the kColMigrate flag when selecting a group.
    FixSpringTether(double K, std::array<std::optional<double>, 3> anchor, double r0 = 0,
                    std::optional<int> group_mask = std::nullopt);

    /// @brief Identify the restraint.
    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "fix_spring_tether"; }
    /// @brief Schedule the spring after physical forces.
    /// @return Verlet post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, 100)};
    }
    /// @brief Check the selection and integration mode.
    /// @param ctx Initial Frame and runtime.
    void build(const BuildContext& ctx) override;
    /// @brief Include the spring in the first kick.
    /// @param ctx Initial force evaluation.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Add the energy and requested forces for the current group.
    /// @param ctx Current Frame and force request.
    void launch(const LaunchContext& ctx) override;

    /// @brief Read the spring constant.
    /// @return Stiffness [energy / length²].
    [[nodiscard]] double stiffness() const noexcept { return k_; }
    /// @brief Read the fixed point.
    /// @return Enabled Cartesian coordinates [length].
    [[nodiscard]] auto anchor() const noexcept { return anchor_; }
    /// @brief Read the rest distance.
    /// @return Equilibrium distance [length].
    [[nodiscard]] double r0() const noexcept { return r0_; }
    /// @brief Read the selection.
    /// @return Bits matched on the Frame, or std::nullopt for all atoms.
    [[nodiscard]] std::optional<int> group_mask() const noexcept { return mask_; }
    /// @brief Read the latest group center.
    /// @return Unwrapped coordinates on all axes [length].
    [[nodiscard]] std::array<double, 3> com() const noexcept { return com_; }
    /// @brief Read the force on the group.
    /// @return Total Cartesian force [energy / length].
    [[nodiscard]] std::array<double, 3> force() const noexcept { return force_; }
    /// @brief Read the reaction on the support.
    /// @return Opposite of the group force [energy / length].
    [[nodiscard]] std::array<double, 3> reaction() const noexcept { return {-force_[0], -force_[1], -force_[2]}; }
    /// @brief Read the signed load.
    /// @return Force magnitude, negative under compression [energy / length].
    [[nodiscard]] double signed_force() const noexcept { return signed_force_; }
    /// @brief Read the spring contribution.
    /// @return Latest potential energy [energy].
    [[nodiscard]] double last_energy() const noexcept { return energy_; }

  private:
    const double k_;
    const std::array<std::optional<double>, 3> anchor_;
    const double r0_;
    const std::optional<int> mask_;
    std::array<double, 3> com_{};
    std::array<double, 3> force_{};
    double signed_force_ = 0;
    double energy_ = 0;
};
} // namespace ATV::cpu::md
