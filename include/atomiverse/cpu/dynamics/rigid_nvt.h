/// @file cpu/dynamics/rigid_nvt.h
/// @brief Rigid-body dynamics with separate translational and rotational heat baths.
#pragma once

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/constraint_protocol.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/frame/input_snapshot.h"

#include <array>
#include <span>
#include <string>
#include <vector>

namespace ATV::cpu::md
{
/// @brief Fixed-cell, three-dimensional rigid point masses with two global Nosé–Hoover chains.
/// Supply a positive atoms.body_id for every site. Each body needs at least two distinct sites.
/// The Frame keeps the physical forces and potential energy. All quantities use run units.
class RigidNVT final : public Integrator, public TimestepProvider, public ConstraintProvider
{
  public:
    /// @param temperature Constant target temperature.
    /// @param tau Thermostat damping time.
    /// @param dt Integration timestep.
    /// @param tchain Number of links per chain.
    /// @param titer Chain subcycles per step.
    /// @param order Number of Yoshida–Suzuki stages (3 or 5).
    RigidNVT(double temperature, double tau, double dt, int tchain = 10, int titer = 1, int order = 3);

    [[nodiscard]] std::string name() const override { return "rigid_nvt"; }
    [[nodiscard]] const TimestepProvider* as_timestep_provider() const override { return this; }
    [[nodiscard]] const ConstraintProvider* as_constraint() const override { return this; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] int n_constraints(const Context& ctx, const Frame& frame) const override;
    void count_constraints_by_type(const Context& ctx, const Frame& frame, std::vector<BigInt>& by_type) const override;
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Time increment per step.
    [[nodiscard]] double timestep() const override { return dt_; }
    /// @brief Bath target temperature.
    [[nodiscard]] double target_temperature() const { return target_; }
    /// @brief Damping time.
    [[nodiscard]] double tau() const { return tau_; }
    /// @brief Number of links in each bath.
    [[nodiscard]] int tchain() const { return length_; }
    /// @brief Number of subcycles.
    [[nodiscard]] int titer() const { return iterations_; }
    /// @brief Number of stages per subcycle.
    [[nodiscard]] int order() const { return order_; }
    /// @brief Body IDs in the order of the velocity arrays (ascending).
    [[nodiscard]] std::vector<int> body_ids() const;
    /// @brief Centre of mass velocities [length/time].
    [[nodiscard]] std::vector<std::array<double, 3>> com_velocities() const;
    /// @brief Laboratory angular velocities [radians/time], excluding null-axis spin.
    [[nodiscard]] std::vector<std::array<double, 3>> angular_velocities() const;
    /// @brief Translational kinetic energy of all bodies.
    [[nodiscard]] double translational_energy() const { return kinetic_[0]; }
    /// @brief Rotational kinetic energy of all bodies.
    [[nodiscard]] double rotational_energy() const { return kinetic_[1]; }
    /// @brief Constrained kinetic temperature with three overall translations removed from the count.
    [[nodiscard]] double temperature() const { return temperature_; }

  private:
    struct Member
    {
        TagInt tag{};
        int row{};
        Vec3 local, arm;
    };
    struct Body
    {
        int id{}, begin{}, end{}, rank{};
        double mass{};
        Vec3 center, velocity, momentum, omega, inverse;
        std::array<Vec3, 3> axis;
        [[nodiscard]] int constraints() const { return 3 * (end - begin) - 3 - rank; }
    };
    struct Geometry
    {
        std::vector<Member> members;
        std::vector<Body> bodies;
        int rotations = 0;
        std::uint64_t revision = 0;
    };
    struct Link
    {
        double rate, acceleration;
    };
    enum class Stage
    {
        project,
        initial,
        final
    };
    void refresh_geometry_(const BuildContext& ctx, std::span<unsigned char> translated = {});
    void prepare_(const Context& ctx, const Frame& frame) const;
    void principal_axes_(const Frame& frame) const;
    void chain_(std::vector<Link>& links, double twice_ke, double thermal, int modes) const;
    template <Stage stage>
    void update_(const BuildContext& ctx, std::span<const unsigned char> keep_momenta = {});
    double target_, tau_, dt_;
    int length_, iterations_, order_;
    std::array<double, 5> stages_{};
    std::array<std::vector<Link>, 2> chains_;
    static constexpr int kBodiesPerBlock = 128;
    std::vector<std::array<double, 2>> partials_;
    std::array<double, 2> kinetic_{};
    double temperature_ = 0;
    Geometry state_;
    // The driver queries both counts before build. Only the setup geometry is shared.
    mutable Geometry prepared_;
    mutable FrameInputSnapshot inputs_;
    mutable const Frame* source_ = nullptr;
};
} // namespace ATV::cpu::md
