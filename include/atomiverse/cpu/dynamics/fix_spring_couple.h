/// @file cpu/dynamics/fix_spring_couple.h
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md {

/// @brief Harmonic restraint between two unwrapped centers of mass.
class FixSpringCouple final : public cpu::Bias {
  public:
    /// @brief Couple two nonempty groups, allowing overlap.
    /// @param K Positive stiffness [energy/length²].
    /// @param group_a First positive membership bit.
    /// @param group_b Distinct second membership bit.
    /// @param offset Subtracted from B minus A [length], null disables an axis.
    /// @param r0 Nonnegative equilibrium distance [length].
    FixSpringCouple(double K, int group_a, int group_b,
                    std::array<std::optional<double>, 3> offset, double r0 = 0);

    /// @brief Identify the component.
    /// @return Diagnostic name.
    std::string name() const override { return "fix_spring_couple"; }
    /// @brief Schedule after physical forces.
    /// @return Verlet post-force binding.
    std::vector<DefaultBinding> default_bindings() const override {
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
    /// @brief Read the latest spring contribution.
    /// @return Energy in run units.
    double last_energy() const noexcept { return energy_; }

    /// @brief Read the spring force on A.
    /// @return Cartesian force in run units.
    std::array<double, 3> force() const noexcept { return force_; }
    /// @brief Read tension (negative under compression).
    /// @return Signed force magnitude in run units.
    double signed_magnitude() const noexcept { return signed_magnitude_; }

  private:
    double k_, r0_;
    int a_, b_;
    std::array<std::optional<double>, 3> offset_;
    std::array<double, 3> force_{};
    double energy_ = 0, signed_magnitude_ = 0;
};
} // namespace ATV::cpu::md
