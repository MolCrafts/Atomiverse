/// @file cpu/dynamics/fix_wall_region.h
/// @brief Harmonic confinement by a fixed sphere or infinite cylinder.
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"
#include <array>
#include <optional>
#include <string>

namespace ATV::cpu::md
{
/// @brief Single-rank radial wall in Cartesian run coordinates, without periodic imaging.
/// Selected atoms must remain strictly on the allowed side. The interior
/// centre or axis has no unique normal and gives no contact.
class FixWallRegion final : public Bias
{
  public:
    /// @brief Set the surface and harmonic law U = epsilon (cutoff - distance)^2 within range.
    /// @param center Sphere centre or point on the axis [length].
    /// @param radius Positive surface radius [length].
    /// @param side Allowed side, "in" or "out".
    /// @param epsilon Positive coefficient [energy/length²].
    /// @param cutoff Positive range [length].
    /// @param axis Cylinder axis (0=x, 1=y, 2=z), omitted for a sphere.
    /// @param group_mask Positive bits to intersect with atoms.group_mask, omitted for all owned atoms.
    FixWallRegion(std::array<double, 3> center, double radius, const std::string& side, double epsilon, double cutoff,
                  std::optional<int> axis = std::nullopt, std::optional<int> group_mask = std::nullopt);

    /// @brief Identify the bias.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fix_wall_region"; }
    /// @brief Read membership and coordinates from the current Frame on every force evaluation.
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @brief Apply after ordinary forces.
    /// @return MD post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    /// @brief Apply before the first kick.
    /// @param ctx Initial force stage.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Add wall energy and requested forces and contact virial.
    /// @param ctx Current force stage.
    void launch(const LaunchContext& ctx) override;

    /// @brief Measure the signed radial gap.
    /// @param point Cartesian position [length].
    /// @return Distance [length], positive on the allowed side.
    [[nodiscard]] double distance(std::array<double, 3> point) const;
    /// @brief Return the sphere centre or axis point [length].
    [[nodiscard]] auto center() const noexcept { return center_; }
    /// @brief Return the radius [length].
    [[nodiscard]] double radius() const noexcept { return radius_; }
    /// @brief Return the allowed side.
    [[nodiscard]] const char* side() const noexcept { return sign_ < 0 ? "in" : "out"; }
    /// @brief Return the harmonic coefficient [energy/length²].
    [[nodiscard]] double epsilon() const noexcept { return epsilon_; }
    /// @brief Return the interaction range [length].
    [[nodiscard]] double cutoff() const noexcept { return cutoff_; }
    /// @brief Return the cylinder axis or no value for a sphere.
    [[nodiscard]] auto axis() const noexcept { return axis_; }
    /// @brief Return the selected bits or no value for all atoms.
    [[nodiscard]] auto group_mask() const noexcept { return group_mask_; }
    /// @brief Return the last successful wall contribution [energy], initially zero.
    [[nodiscard]] double last_energy() const noexcept { return energy_; }
    /// @brief Return the last force on the wall [energy/length], initially zero.
    [[nodiscard]] auto last_reaction() const noexcept { return reaction_; }

  private:
    template <int Axis>
    void apply(const LaunchContext& ctx);

    std::array<double, 3> center_;
    double radius_, sign_, epsilon_, cutoff_;
    std::optional<int> axis_, group_mask_;
    double energy_ = 0;
    std::array<double, 3> reaction_{};
};
} // namespace ATV::cpu::md
