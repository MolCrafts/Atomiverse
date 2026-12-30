/// @file cpu/dynamics/fix_spring_couple.h
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{

/// @brief Harmonic restraint between two unwrapped centers of mass.
class FixSpringCouple final : public cpu::Bias
{
  public:
    /// @brief Couple two nonempty groups, allowing overlap.
    /// @param K Positive stiffness [energy/length²].
    /// @param group_a First positive membership bit.
    /// @param group_b Distinct second membership bit.
    /// @param offset Subtracted from B minus A [length], null disables an axis.
    /// @param r0 Nonnegative equilibrium distance [length].
    FixSpringCouple(double K, int group_a, int group_b, std::array<std::optional<double>, 3> offset, double r0 = 0);

    /// @brief Identify the component.
    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "fix_spring_couple"; }
    /// @brief Recompute membership and masses from the current Frame before each force evaluation.
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @brief Schedule after physical forces.
    /// @return Verlet post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, 100)};
    }
    /// @brief Check runtime and Frame fields.
    /// @param ctx Initial Frame and runtime.
    void build(const BuildContext& ctx) override;
    /// @brief Include springs in the initial kick.
    /// @param ctx Force evaluation context.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Accumulate spring energy and requested forces.
    /// @param ctx Current Frame and force request.
    void launch(const LaunchContext& ctx) override;
    /// @brief Return the stiffness.
    /// @return Energy per squared length.
    [[nodiscard]] double stiffness() const noexcept { return k_; }
    /// @brief Return the first membership bit.
    /// @return Bit selecting group A.
    [[nodiscard]] int group_a() const noexcept { return a_; }
    /// @brief Return the second membership bit.
    /// @return Bit selecting group B.
    [[nodiscard]] int group_b() const noexcept { return b_; }
    /// @brief Return the projected equilibrium offset.
    /// @return Lengths or null for excluded axes.
    [[nodiscard]] std::array<std::optional<double>, 3> offset() const noexcept { return offset_; }
    /// @brief Return the rest length.
    /// @return Distance in run units.
    [[nodiscard]] double r0() const noexcept { return r0_; }
    /// @brief Read the unwrapped center of mass of A.
    /// @return Cartesian coordinates [length].
    [[nodiscard]] std::array<double, 3> com_a() const noexcept { return com_a_; }
    /// @brief Read the unwrapped center of mass of B.
    /// @return Cartesian coordinates [length].
    [[nodiscard]] std::array<double, 3> com_b() const noexcept { return com_b_; }
    /// @brief Read the spring force on B.
    /// @return Cartesian force in run units.
    [[nodiscard]] std::array<double, 3> reaction() const noexcept { return {-force_[0], -force_[1], -force_[2]}; }
    /// @brief Read the latest spring contribution.
    /// @return Energy in run units.
    [[nodiscard]] double last_energy() const noexcept { return energy_; }

    /// @brief Read the spring force on A.
    /// @return Cartesian force in run units.
    [[nodiscard]] std::array<double, 3> force() const noexcept { return force_; }
    /// @brief Read tension (negative under compression).
    /// @return Signed force magnitude in run units.
    [[nodiscard]] double signed_force() const noexcept { return signed_force_; }

  private:
    double k_, r0_;
    int a_, b_;
    std::array<std::optional<double>, 3> offset_;
    std::array<double, 3> force_{}, com_a_{}, com_b_{};
    double energy_ = 0, signed_force_ = 0;
};
} // namespace ATV::cpu::md
