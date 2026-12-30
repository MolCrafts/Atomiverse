/// @file cpu/dynamics/velocity_verlet.h
/// @brief CPU VelocityVerlet integrator.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV::cpu::md
{

/// @brief Velocity Verlet symplectic integrator (Swope et al., 1982).
///
/// initial_integrate: v(t+dt/2) = v(t) + (dt/2)*f(t)/m, x(t+dt) = x(t) + dt*v(t+dt/2)
/// final_integrate:   v(t+dt)   = v(t+dt/2) + (dt/2)*f(t+dt)/m
///
/// The run's `ftm2v` is folded into the half-kick (`dtf = 0.5·dt·ftm2v`,
/// `v += dtf·f/m`). Point masses only.
class VelocityVerlet : public cpu::Integrator, public cpu::TimestepProvider
{
  public:
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @param dt Timestep [run time units].
    explicit VelocityVerlet(double dt);

    [[nodiscard]] std::string name() const override { return "velocity_verlet"; }
    /// @brief rRESPA hooks: every level kicks with its own step, the innermost
    ///        level also drifts.
    [[nodiscard]] bool supports_respa() const override { return true; }
    [[nodiscard]] const cpu::TimestepProvider* as_timestep_provider() const override { return this; }
    /// @brief Published nuclear timestep [run time units] for the upcoming step.
    [[nodiscard]] double timestep() const override { return dt_; }
    /* role via Integrator base */
    /// @brief Write-set: half-kick (v) + drift (x).
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }
    /// @brief Validate finite, nonnegative masses. Zero denotes a construction row.
    /// @param ctx Bound frame and runtime.
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx) override { build(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

    void destroy(const DestroyContext& /*ctx*/) override { dt_ = initial_dt_; }

  private:
    friend class AdaptiveTimestep;
    double initial_dt_;
    double dt_;
};

} // namespace ATV::cpu::md
