/// @file cuda/dynamics/fix_move.cuh
#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"

namespace ATV::cuda::md
{

namespace internal
{
struct MoveOrigin
{
    std::int64_t tag;
    double x, y, z;
    int row;
};
} // namespace internal

/// @brief Prescribe linear motion for one atom type in full-frame Verlet.
/// Register the same instance at initial_integrate (+200) and post_force
/// (+150). Forces on moving atoms are projected to zero, including at setup.
class FixMove : public cuda::Component, public cuda::TimestepConsumer
{
  public:
    /// @brief Set the constant velocity and selection.
    /// @param vx Velocity along x [length/time].
    /// @param vy Velocity along y [length/time].
    /// @param vz Velocity along z [length/time].
    /// @param type_id Force-field type to move.
    /// @param dt Timestep [time], overridden by the integrator.
    FixMove(double vx, double vy, double vz, int type_id, double dt)
        : vx_(vx), vy_(vy), vz_(vz), type_(type_id), dt_(dt)
    {
    }

    [[nodiscard]] std::string name() const override { return "fix_move"; }
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {make_binding(ATV::md::Phase::initial_integrate, +200), make_binding(ATV::md::Phase::post_force, +150)};
    }
    TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    void set_timestep(double dt) override;
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override { return epoch_; }
    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    double vx_, vy_, vz_;
    int type_;
    double dt_;
    std::uint64_t epoch_ = 0;
    std::optional<BigInt> start_;
    thrust::device_vector<internal::MoveOrigin> origins_;
    thrust::device_vector<int> index_;
};

} // namespace ATV::cuda::md
