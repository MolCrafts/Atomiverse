/// @file cpu/dynamics/fix_move.h
/// @brief Constant-velocity SMD / LAMMPS-like `fix move` (linear foothold).
#pragma once

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <stdexcept>

#include <array>
#include <string>
#include <unordered_map>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Impose \(\mathbf{r}(t)=\mathbf{r}_0+\mathbf{v}t\) on atoms of one type.
///
/// Mirrors the constant-velocity path of LAMMPS `fix move` / SMD (no spring).
/// Overwrites position each `initial_integrate` after free drift is unwanted:
/// binds at `initial_integrate @ +200` (after VelocityVerlet half-kick/drift).
/// Also zeros force on the group so NVE does not double-count (v fixed).
///
/// Parameters are ctor args / members — no Config bag.
class FixMove : public cpu::Component, public cpu::TimestepConsumer {
  public:
    /// @brief A LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    /// @brief Consume the enclosing integrator's timestep [fs].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }
    void set_timestep(double timestep) override {
        if (!std::isfinite(timestep) || timestep <= 0.0)
            throw std::invalid_argument(
                "FixMove: timestep must be finite and positive");
        dt = timestep;
    }

    /// @param vx Velocity x [Å/fs]
    /// @param vy Velocity y [Å/fs]
    /// @param vz Velocity z [Å/fs]
    /// @param type_id Atom type to move
    /// @param dt Timestep [fs] used to advance the imposed trajectory
    FixMove(double vx, double vy, double vz, int type_id, double dt) noexcept
        : vx(vx), vy(vy), vz(vz), type_id(type_id), dt(dt) {}

    double vx = 0.0, vy = 0.0, vz = 0.0;
    int type_id = 0;
    double dt = 0.001; ///< [fs]

    /// @brief Origins are local component state; spatial migration is unsupported.
    bool requires_full_frame() const override { return true; }

    std::string name() const override { return "fix_move"; }

    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, +200),
                ATV::make_binding(ATV::md::Phase::post_force, +150)};
    }

    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext&) override;

    /// @brief Unwrapped z of first selected atom after last integrate [Å].
    double last_z() const { return last_z_; }

  private:
    std::unordered_map<TagInt, std::array<double, 3>> origins_;
    bool origin_set_ = false;
    double last_z_ = 0.0;
};

} // namespace md
} // namespace cpu
} // namespace ATV
