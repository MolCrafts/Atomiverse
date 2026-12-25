/// @file cpu/dynamics/fix_wall_lj.h
/// @brief Fixed planar Lennard-Jones walls for Evaluate and MD.
#pragma once
#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/wall_lj.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md {

/// @brief Fixed LJ 9-3 face acting on owned atoms. Energy is shifted at
/// cutoff. Force and energy vanish at and beyond cutoff. Contact at or
/// behind the plane throws before this face deposits any contribution.
class FixWallLJ93 final : public Bias {
  public:
    /// @brief Construct a single face in run units.
    /// @param axis Normal dimension (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Finite plane coordinate [length].
    /// @param epsilon Positive finite potential scale [energy].
    /// @param sigma Positive finite LJ diameter [length].
    /// @param cutoff Positive finite interaction range [length].
    FixWallLJ93(int axis, int side, double wall_pos, double epsilon,
                double sigma, double cutoff)
        : wall_(axis, side, wall_pos, epsilon, sigma, cutoff) {}

    /// @brief Identify this bias.
    /// @return Component name.
    std::string name() const override { return "fix_wall_lj93"; }
    /// @brief Schedule after the ordinary force evaluation.
    /// @return MD post-force binding.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    /// @brief Apply the wall before the first MD kick.
    /// @param ctx Initial force stage.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Add shifted energy, axial force and normal virial.
    /// @param ctx Force stage with independent force and stress requests.
    void launch(const LaunchContext& ctx) override;
    /// @brief Read the last successful local reaction on the plane.
    /// @return Signed axial force on this face [energy/length].
    double last_reaction() const noexcept { return reaction_; }

  private:
    ATV::md::internal::WallLJ<9> wall_;
    double reaction_ = 0;
};

/// @brief Fixed LJ 12-6 face acting on owned atoms. Energy is shifted at
/// cutoff. Force and energy vanish at and beyond cutoff. Contact at or
/// behind the plane throws before this face deposits any contribution.
class FixWallLJ126 final : public Bias {
  public:
    /// @brief Construct a single face in run units.
    /// @param axis Normal dimension (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Finite plane coordinate [length].
    /// @param epsilon Positive finite potential scale [energy].
    /// @param sigma Positive finite LJ diameter [length].
    /// @param cutoff Positive finite interaction range [length].
    FixWallLJ126(int axis, int side, double wall_pos, double epsilon,
                 double sigma, double cutoff)
        : wall_(axis, side, wall_pos, epsilon, sigma, cutoff) {}

    /// @brief Identify this bias.
    /// @return Component name.
    std::string name() const override { return "fix_wall_lj126"; }
    /// @brief Schedule after the ordinary force evaluation.
    /// @return MD post-force binding.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    /// @brief Apply the wall before the first MD kick.
    /// @param ctx Initial force stage.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Add shifted energy, axial force and normal virial.
    /// @param ctx Force stage with independent force and stress requests.
    void launch(const LaunchContext& ctx) override;
    /// @brief Read the last successful local reaction on the plane.
    /// @return Signed axial force on this face [energy/length].
    double last_reaction() const noexcept { return reaction_; }

  private:
    ATV::md::internal::WallLJ<12> wall_;
    double reaction_ = 0;
};
} // namespace ATV::cpu::md
