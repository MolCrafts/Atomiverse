/// @file cpu/dynamics/fix_move.h
/// @brief Constant-velocity SMD: atoms move along a straight line.
#pragma once

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <stdexcept>

#include <array>
#include <optional>
#include <string>
#include <unordered_map>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Impose \(\mathbf{r}(t)=\mathbf{r}_0+\mathbf{v}t\) on atoms of one type.
///
/// Register the same instance after VelocityVerlet at `initial_integrate`
/// (+200) and at `post_force` (+150). The first drift advances by one
/// timestep. Origins are unwrapped at build and follow tags through sorting.
/// Force projection at setup and after each force evaluation leaves the
/// interaction energy and virial intact. No pulling spring is applied.
class FixMove : public cpu::Component, public cpu::TimestepConsumer
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Consume the enclosing integrator's timestep [time].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }
    void set_timestep(double timestep) override
    {
        if (!(timestep > 0.0) || !std::isfinite(timestep))
            throw std::invalid_argument("FixMove: timestep must be finite and > 0");
        timestep_ = timestep;
    }

    /// @brief Prescribe all three velocity components in the run unit style.
    /// @param vx Velocity x [length/time]
    /// @param vy Velocity y [length/time]
    /// @param vz Velocity z [length/time]
    /// @param type_id Atom type to move
    /// @param dt Timestep [time] used to advance the imposed trajectory
    FixMove(double vx, double vy, double vz, int type_id, double dt)
        : vx_(vx), vy_(vy), vz_(vz), type_id_(type_id), timestep_(dt)
    {
        if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz))
            throw std::invalid_argument("FixMove: velocity vx, vy, vz must be finite");
        if (!(dt > 0.0) || !std::isfinite(dt))
            throw std::invalid_argument("FixMove: timestep must be finite and > 0");
    }

    [[nodiscard]] double vx() const noexcept { return vx_; }             ///< Velocity along x [length/time].
    [[nodiscard]] double vy() const noexcept { return vy_; }             ///< Velocity along y [length/time].
    [[nodiscard]] double vz() const noexcept { return vz_; }             ///< Velocity along z [length/time].
    [[nodiscard]] int type_id() const noexcept { return type_id_; }      ///< Atom type that moves.
    [[nodiscard]] double timestep() const noexcept { return timestep_; } ///< Timestep [time].

    /// @brief Origins are local component state; spatial migration is unsupported.
    bool requires_full_frame() const override { return true; }

    std::string name() const override { return "fix_move"; }

    std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, +200),
                ATV::make_binding(ATV::md::Phase::post_force, +150)};
    }

    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

    /// @brief Unwrapped z of first selected atom after last integrate [length].
    double last_z() const { return last_z_; }

  private:
    double vx_, vy_, vz_;
    int type_id_;
    double timestep_;
    std::unordered_map<TagInt, std::array<double, 3>> origins_;
    std::optional<double> origin_time_;
    bool origin_set_ = false;
    double last_z_ = 0.0;
};

} // namespace ATV::cpu::md
