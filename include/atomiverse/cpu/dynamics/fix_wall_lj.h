/// @file cpu/dynamics/fix_wall_lj.h
/// @brief Planar Lennard-Jones walls for Evaluate and MD.
#pragma once
#include <cmath>
#include <optional>
#include <stdexcept>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/wall_lj.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{

/// @brief Planar LJ face acting on owned atoms. Energy is shifted at
/// cutoff. Force and energy vanish at and beyond cutoff. Contact at or
/// behind the plane throws before this face deposits any contribution.
/// @tparam P Repulsive exponent (9 or 12).
template <int P>
class FixWallLJ final : public Bias
{
  public:
    /// @brief Linear motion of a 9-3 face between two Verlet steps.
    struct Ramp
    {
        double stop;  ///< Final plane coordinate [length].
        BigInt first; ///< Step at the initial coordinate.
        BigInt last;  ///< Step at the final coordinate.
    };

    /// @brief Construct a single face in run units.
    /// @param axis Normal dimension (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Finite plane coordinate [length].
    /// @param epsilon Positive finite potential scale [energy].
    /// @param sigma Positive finite LJ diameter [length].
    /// @param cutoff Positive finite interaction range [length].
    FixWallLJ(int axis, int side, double wall_pos, double epsilon, double sigma, double cutoff)
        : wall_(axis, side, wall_pos, epsilon, sigma, cutoff)
    {
    }

    /// @brief Move a 9-3 face linearly over inclusive Verlet steps and hold the endpoints outside this interval.
    /// @param axis Normal dimension (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Initial plane coordinate [length], also used by Evaluate.
    /// @param epsilon Potential scale [energy].
    /// @param sigma LJ diameter [length].
    /// @param cutoff Interaction range [length].
    /// @param stop Final plane coordinate [length].
    /// @param first First step of the ramp, zero or greater.
    /// @param last Final step of the ramp, greater than first.
    FixWallLJ(int axis, int side, double wall_pos, double epsilon, double sigma, double cutoff, double stop,
              BigInt first, BigInt last)
        requires(P == 9)
        : wall_(axis, side, wall_pos, epsilon, sigma, cutoff), ramp_(Ramp{stop, first, last})
    {
        if (!std::isfinite(stop) || !std::isfinite(stop - wall_pos) || first < 0 || last <= first)
            throw std::invalid_argument("LJ wall ramp requires finite stop and displacement and 0 <= first < last");
    }

    /// @brief Identify the normal axis for slab boundaries.
    /// @return Dimension index (0=x, 1=y, 2=z).
    [[nodiscard]] int axis() const noexcept { return wall_.axis; }

    /// @brief Read the prescribed motion independently of the current step.
    /// @return The schedule, or an empty optional for a fixed face.
    [[nodiscard]] const std::optional<Ramp>& ramp() const noexcept { return ramp_; }

    /// @brief Identify this bias.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return wall_.name; }
    /// @brief Schedule after the ordinary force evaluation.
    /// @return MD post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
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
    [[nodiscard]] double last_reaction() const noexcept { return reaction_; }

  private:
    ATV::md::internal::WallLJ<P> wall_;
    const std::optional<Ramp> ramp_;
    double reaction_ = 0;
};

/// @brief Fixed or linearly moving LJ 9-3 wall.
using FixWallLJ93 = FixWallLJ<9>;
/// @brief Fixed LJ 12-6 wall.
using FixWallLJ126 = FixWallLJ<12>;
} // namespace ATV::cpu::md
