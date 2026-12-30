/// @file cpu/dynamics/fix_wall_harmonic.h
/// @brief Fixed planar harmonic repulsion for Evaluate and MD.
#pragma once
#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{
/// @brief One wall with energy epsilon * (cutoff - d)^2 for normal distances
/// 0 < d < cutoff. Energy and force vanish continuously at the cutoff.
/// Contact or penetration rejects the face before it contributes to the Frame.
class FixWallHarmonic final : public Bias
{
  public:
    /// @brief Construct a fixed face in run units.
    /// @param axis Normal dimension (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Finite plane coordinate [length].
    /// @param epsilon Positive finite quadratic coefficient [energy/length²].
    /// @param cutoff Positive finite interaction range [length].
    FixWallHarmonic(int axis, int side, double wall_pos, double epsilon, double cutoff);

    /// @brief Cartesian normal of the wall.
    /// @return Axis index (0, 1 or 2).
    [[nodiscard]] int axis() const noexcept { return wall_.axis; }
    /// @brief Orientation of the wall.
    /// @return Low (-1) or high (+1) face.
    [[nodiscard]] int side() const noexcept { return wall_.side; }
    /// @brief Position along the normal axis.
    /// @return Plane coordinate [length].
    [[nodiscard]] double wall_pos() const noexcept { return wall_.plane; }
    /// @brief Coefficient of the squared distance from the cutoff.
    /// @return Quadratic coefficient [energy/length²].
    [[nodiscard]] double epsilon() const noexcept { return wall_.epsilon; }
    /// @brief Range of the repulsion.
    /// @return Cutoff distance from the plane [length].
    [[nodiscard]] double cutoff() const noexcept { return wall_.cutoff; }
    /// @brief Identify this bias.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_wall_harmonic"; }
    /// @brief Schedule the wall after ordinary force evaluation.
    /// @return MD post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    /// @brief Apply the wall before the first Verlet kick.
    /// @param ctx Initial force stage.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Accumulate energy and the requested forces and wall-relative virial.
    /// @param ctx Force stage for the owned atoms.
    void launch(const LaunchContext& ctx) override;
    /// @brief Read the reaction from the last successful evaluation on this rank.
    /// @return Signed force on the plane along its axis [energy/length].
    [[nodiscard]] double last_reaction() const noexcept { return reaction_; }

  private:
    struct Face
    {
        int axis, side;
        double plane, cutoff, epsilon;
        struct Point
        {
            double energy, normal_force;
        };
        [[nodiscard]] Point evaluate(double d) const;
        [[noreturn]] void throw_contact(int bad, double coordinate) const;
    } wall_;
    double reaction_ = 0;
};
} // namespace ATV::cpu::md
