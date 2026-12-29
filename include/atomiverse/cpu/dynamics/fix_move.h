/// @file cpu/dynamics/fix_move.h
/// @brief Prescribed translation or rotation of one atom type.
#pragma once

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <stdexcept>

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Prescribe uniform translation or rotation of atoms of one type.
///
/// Register with `sim.set_observer(FixMove{vx, vy, vz, type_id})` for translation.
/// MD excludes the driven type from both Verlet kicks and drift. The same
/// component runs after VelocityVerlet at `initial_integrate`
/// (+200) and at `post_force` (+150). The first drift advances by one
/// timestep. Origins are unwrapped at build and follow tags through sorting.
/// Force projection at setup and after each force evaluation leaves the
/// interaction energy and virial intact. MD rejects force writers
/// after projection, including FixLangevin.
class FixMove : public cpu::Component, public cpu::TimestepConsumer
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Consume the enclosing integrator's timestep [time].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return !timestep_; }
    void set_timestep(double timestep) override { timestep_ = checked_timestep(timestep); }

    /// @brief Prescribe all three velocity components in the run unit style.
    /// @param vx Velocity x [length/time]
    /// @param vy Velocity y [length/time]
    /// @param vz Velocity z [length/time]
    /// @param type_id Atom type to move
    /// @param dt Optional timestep [time]. MD supplies the integrator step before build.
    FixMove(double vx, double vy, double vz, int type_id, std::optional<double> dt = std::nullopt)
        : motion_(Triple{vx, vy, vz}), type_id_(type_id)
    {
        if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz))
            throw std::invalid_argument("FixMove: velocity vx, vy, vz must be finite");
        if (type_id < 0)
            throw std::invalid_argument("FixMove: use a nonnegative atom type_id");
        if (dt)
            timestep_ = checked_timestep(*dt);
    }

    /// @brief Rotate right-handed about a fixed line in unwrapped space.
    /// @param point Point on the axis [length].
    /// @param axis Nonzero direction, normalized internally [dimensionless].
    /// @param period Time for one complete turn [time].
    /// @param type_id Atom type to move.
    /// @param dt Timestep [time], superseded by the integrator's timestep.
    FixMove(std::array<double, 3> point, std::array<double, 3> axis, double period, int type_id, double dt);

    /// @brief Constant velocity along x [length/time], for translation only.
    [[nodiscard]] double vx() const { return velocity()[0]; }
    /// @brief Constant velocity along y [length/time], for translation only.
    [[nodiscard]] double vy() const { return velocity()[1]; }
    /// @brief Constant velocity along z [length/time], for translation only.
    [[nodiscard]] double vz() const { return velocity()[2]; }
    /// @brief Point on the axis [length], for rotation only.
    [[nodiscard]] std::array<double, 3> point() const { return rotation().point; }
    /// @brief Unit axis direction [dimensionless], for rotation only.
    [[nodiscard]] std::array<double, 3> axis() const { return rotation().axis; }
    /// @brief Time per turn [time], for rotation only.
    [[nodiscard]] double period() const { return rotation().period; }
    [[nodiscard]] int type_id() const noexcept { return type_id_; }                     ///< Atom type that moves.
    [[nodiscard]] std::optional<double> timestep() const noexcept { return timestep_; } ///< Timestep [time].

    /// @brief External cell changes invalidate the unwrapped origins.
    bool supports_input_changes(InputChange changes) const override
    {
        return Component::supports_input_changes(changes) && !has_input_change(changes, InputChange::Cell);
    }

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
    static double checked_timestep(double dt)
    {
        if (!(dt > 0.0) || !std::isfinite(dt))
            throw std::invalid_argument("FixMove: timestep must be finite and > 0");
        return dt;
    }

    using Triple = std::array<double, 3>;
    struct Rotation
    {
        Triple point;
        Triple axis;
        double period;
    };
    [[nodiscard]] const Triple& velocity() const
    {
        if (const auto* v = std::get_if<Triple>(&motion_))
            return *v;
        throw std::logic_error("FixMove: rotation has no constant velocity");
    }
    [[nodiscard]] const Rotation& rotation() const
    {
        if (const auto* r = std::get_if<Rotation>(&motion_))
            return *r;
        throw std::logic_error("FixMove: translation has no rotation parameters");
    }
    std::variant<Triple, Rotation> motion_;
    int type_id_;
    std::optional<double> timestep_;
    std::unordered_map<TagInt, std::array<double, 3>> origins_;
    std::optional<double> origin_time_;
    double last_z_ = 0.0;
};

} // namespace ATV::cpu::md
