/// @file cpu/dynamics/fix_langevin.h
/// @brief CPU Langevin thermostat.
#pragma once

#include "atomiverse/core/langevin.h"

#include "atomiverse/cpu/component/timestep_protocol.h"

#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/thermostat.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Schneider-Stoll Langevin thermostat applied as an additive force.
///
/// At every step, before the velocity update, two forces are added per atom:
///
/// 1. Friction (Stokes drag):  F_drag = - m / (damp · ftm2v) · v
/// 2. Random kick:              F_rand =   sqrt(2 m kB T / (damp · dt · mvv2e)) / ftm2v · ξ
///
/// where `ξ ~ N(0, 1)` per Cartesian component per atom per step, `ftm2v` and
/// `mvv2e` the run's unit factors (`ctx.runtime.units`). The combined force
/// satisfies the fluctuation-dissipation theorem so velocity-Verlet integration
/// of `f_total = f_phys + F_drag
/// + F_rand` produces the canonical NVT ensemble at the live setpoint.
///
/// `damp` is the friction *time constant* (γ = 1/damp), not a rate. Per-type
///friction scaling, a reservoir energy tally and rotational degrees of freedom
///are not supported; `ZeroMomentum` removes the centre-of-mass drift.
///
/// **Random numbers.** Gaussian samples come from a
/// per-`(seed, step, atom-tag)` splitmix stream, so the draw of an atom does
/// not depend on its row or rank. Results from another generator agree in
/// ensemble averages, not trajectory by trajectory.
///
/// ── Temperature ramp ────────────────────────────────────────────────
///
/// `T_stop` (ctor arg 2, default sentinel `< 0` ⇒ folds to `T_start`)
/// enables a linear thermostat-setpoint ramp. With the run span
/// `[nfirst, nlast]` supplied via `set_run_span()`, the live setpoint each step
/// is
///
///     delta    = clamp((step − nfirst) / (nlast − nfirst), 0, 1)
///     T_live   = T_start + delta·(T_stop − T_start)
///
/// exactly as `fix_langevin.cpp::compute_target()`. With `T_stop ==
/// T_start` (the default) the ramp is the constant `T_start`, i.e. no
/// behavioural change for existing callers.
///
/// Bound at `post_force @ +500` so the thermostat forces are added
/// after every physical-force evaluator has accumulated, but before
/// any user-defined post-force corrections that might depend on the
/// total. Pair this component with `VelocityVerlet` (or `NVELimit`
/// for far-from-equilibrium starts) -- the integrator picks up the
/// modified forces in the next velocity half-kick.
class FixLangevin : public cpu::Thermostat, public cpu::TimestepConsumer {
  public:
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }
    void set_timestep(double dt) override {
        ATV::md::internal::validate_langevin_timestep(dt);
        dt_ = dt;
    }

    /// @param T_start Ramp start temperature [K].
    /// @param T_stop Ramp end temperature [K]. A negative value (the default)
    ///                means "no ramp" — it folds to `T_start`, a constant-T
    ///                thermostat.
    /// @param damp Damping time constant [fs]. Effective friction γ = 1 / damp.
    /// @param dt      Timestep in run time units if no component publishes one.
    ///                The integrator's published timestep overrides dt for the
    ///                random force (full VelocityVerlet step or outer rRESPA step).
    /// @param seed    RNG seed; reproducible across rank counts.
    FixLangevin(double T_start, double T_stop, double damp, double dt,
                std::uint32_t seed);

    /// @brief Set the temperature-ramp run span `[nfirst, nlast]` (in MD step
    ///        indices), captured at run setup.
    ///
    /// Must be called before the driver's `run()` if a ramp
    /// (`T_stop != T_start`) is configured. With the default span
    /// (`nlast <= nfirst`) the ramp `delta` is pinned to 0, so the
    /// setpoint stays at `T_start` — a no-op, consistent with the
    /// `T_stop == T_start` default.
    ///
    /// @param nfirst First MD step index of the run.
    /// @param nlast  Last MD step index of the run.
    /// @return `*this`, so the call can chain before registration.
    FixLangevin& set_run_span(std::int64_t nfirst, std::int64_t nlast) {
        ramp_.set_run_span(nfirst, nlast);
        return *this;
    }

    /// @brief Setup uses the current step. Each Verlet or outer rRESPA
    /// step uses its end temperature, including the final ramp endpoint.
    /// @return Live thermostat setpoint [temperature] — for diagnostics / observers.
    ///         Equals `T_start` until the first `launch()` of a ramped run.
    double T_target() const noexcept { return T_live_; }

    std::string name() const override { return "fix_langevin"; }
    /* role via Thermostat base */
    /// @brief Apply setup and production forces on the outermost level.
    bool supports_respa() const override { return true; }
    /// @brief Writes drag + random forces; the Thermostat kind stays
    ///        energy/force-false so only this concrete overrides.
    bool provides_force() const override { return true; }
    /// @brief Langevin's role is Thermostat, but it functionally writes
    /// drag + random forces into fx/fy/fz — so it advertises
    /// `provides_force()`. This lets a pure Langevin run (no LJ / bonded
    /// evaluator) satisfy `cpu::md::MD::validate_components()`'s "something
    /// writes forces" contract.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +500)};
    }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    ATV::md::internal::LangevinRamp ramp_;
    double damp_;
    double dt_;
    std::uint32_t seed_;
    /// @brief Live thermostat setpoint [K], interpolated each step from
    /// the ramp; equals `T_start` when no ramp is active.
    double T_live_;
};

} // namespace md
} // namespace cpu
} // namespace ATV
