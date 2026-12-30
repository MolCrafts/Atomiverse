/// @file cpu/dynamics/deform_wiggle.h
/// @brief Sinusoidal loading of one cell entry.
#pragma once

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

#include <optional>

namespace ATV::cpu::md
{
/// @brief Add A sin(2πt/T) to an edge or tilt after the final kick.
///
/// The cell must be periodic, upper triangular and remain in the same
/// reduced basis throughout a cycle. The force sample precedes the remap.
/// A fresh build infers the reference entry from the supplied cell and
/// elapsed time, and starts with zero velocity jump at periodic faces.
class DeformWiggle final : public cpu::Component, public cpu::TimestepConsumer
{
  public:
    /// @brief Preserve fractional positions or correct velocities on wrapping.
    enum class Remap
    {
        position,
        velocity
    };

    /// @brief Drive the whole cell using the integrator's clock.
    /// @param axis Cell entry in order x, y, z, yz, xz, xy (0 through 5).
    /// @param amplitude Signed excursion [run length].
    /// @param period Cycle duration [run time].
    /// @param remap Position or velocity remapping.
    /// @param elapsed_steps Completed steps at restart.
    DeformWiggle(int axis, double amplitude, double period, Remap remap = Remap::position, BigInt elapsed_steps = 0);

    /// @brief Identify the driven cell entry.
    /// @return Index in the order x, y, z, yz, xz, xy (0 through 5).
    [[nodiscard]] int axis() const noexcept { return axis_; }

    /// @brief Read the configured amplitude.
    /// @return Signed excursion [run length].
    [[nodiscard]] double amplitude() const noexcept { return amplitude_; }

    /// @brief Read the oscillation period.
    /// @return Duration of one cycle [run time].
    [[nodiscard]] double period() const noexcept { return period_; }

    /// @brief Identify the remapping mode.
    /// @return Position or velocity remapping.
    [[nodiscard]] Remap remap() const noexcept { return remap_; }

    /// @brief Read the initial phase offset in steps.
    /// @return Number of steps completed before this run.
    [[nodiscard]] BigInt elapsed_steps() const noexcept { return elapsed_steps_; }

    [[nodiscard]] std::string name() const override { return "deform_wiggle"; }
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return true; }
    void set_timestep(double dt) override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    [[nodiscard]] double phase_(BigInt steps) const;
    void remap_velocity_(const LaunchContext& ctx) const;

    int axis_;
    double amplitude_;
    double period_;
    Remap remap_;
    BigInt elapsed_steps_;
    std::optional<double> dt_;
    double reference_{};
    double rate_{};
};
} // namespace ATV::cpu::md
