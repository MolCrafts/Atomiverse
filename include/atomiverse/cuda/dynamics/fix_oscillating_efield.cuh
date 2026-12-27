/// @file cuda/dynamics/fix_oscillating_efield.cuh
/// @brief Uniform cosine electric field on charged atoms.
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

namespace ATV::cuda::md {

/// @brief Apply q E0 cos(2π n dt / period + phase) in run units.
///
/// Setup samples the completed step and Verlet samples the step after drift.
/// Energy uses unwrapped coordinates and the field contributes no virial.
/// A published integrator timestep replaces the constructor timestep.
class FixOscillatingEfield : public cuda::Potential,
                             public cuda::TimestepConsumer {
  public:
    /// @brief Construct a uniform oscillating field.
    /// @param Ex0 x amplitude [run electric field].
    /// @param Ey0 y amplitude [run electric field].
    /// @param Ez0 z amplitude [run electric field].
    /// @param period Positive period [run time].
    /// @param dt Positive timestep [run time].
    /// @param phase Phase offset [rad].
    FixOscillatingEfield(double Ex0, double Ey0, double Ez0, double period,
                         double dt, double phase = 0.) noexcept
        : Ex0(Ex0), Ey0(Ey0), Ez0(Ez0), period(period), dt(dt), phase(phase) {}

    double Ex0, Ey0, Ez0; ///< Amplitude [run electric field].
    double period, dt;    ///< Period and timestep [run time].
    double phase;         ///< Phase offset [rad].

    std::string name() const override { return "fix_oscillating_efield"; }
    cuda::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }
    /// @brief Replace the field clock.
    /// @param timestep Positive timestep [run time].
    void set_timestep(double timestep) override;
    bool graph_capturable() const override { return true; }
    /// @brief Identify schedule changes at a run boundary.
    /// @return Generation of the force at the completed step.
    std::uint64_t graph_epoch() const override;
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;

  private:
    mutable ATV::internal::ForceArgumentRevision amplitude_revision_;
    mutable ATV::internal::ForceArgumentRevision clock_revision_;
};

} // namespace ATV::cuda::md
