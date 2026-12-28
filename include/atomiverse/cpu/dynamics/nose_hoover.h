/// @file cpu/dynamics/nose_hoover.h
/// @brief CPU Nose-Hoover thermostat.
#pragma once

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <stdexcept>

#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/thermostat.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Single-chain Nose-Hoover thermostat (Martyna et al., 1992).
///
/// Updates the thermostat variable `xi_` from the kinetic-energy error and
/// rescales velocities to drive the system toward the live target temperature.
///
/// Auto-binds to `initial_integrate` and `final_integrate` at order
/// `+100` (after the velocity-Verlet half-kicks).
///
/// `tau_T` is the coupling *time constant*: `Q_ = Nf·kB·T·tau_T²` with
///`Nf = 3N − 3`, cached at `build()`. This is the classical *single-chain*
///thermostat (one scalar `xi_`), without chain length or drag. It samples the
///canonical ensemble (Martyna et al. 1992 §II); a longer chain improves
///ergodicity for stiff systems with few degrees of freedom and is what
///`cpu::md::NoseHooverNH` offers (`Config::mtchain`, `Config::drag`).
///
/// ── Temperature ramp ────────────────────────────────────────────────
///
/// `T_stop` (set via `set_T_stop()`, default `= T_start`) enables a
/// linear thermostat-setpoint ramp. With the run span `[nfirst, nlast]`
/// supplied via `set_run_span()`, the live setpoint each step is
///
///     delta    = clamp((step − nfirst) / (nlast − nfirst), 0, 1)
///     T_live   = T_start + delta·(T_stop − T_start)
///
/// exactly as `fix_nh.cpp::compute_temp_target()`. With `T_stop ==
/// T_start` (the default) the ramp is the constant `T_start` — no
/// behavioural change for existing callers. `set_T_target` is retained
/// for the segmented-run idiom (retune the setpoint between `run()`
/// calls); the ramp is the continuous alternative.
class NoseHoover : public cpu::Thermostat, public cpu::TimestepConsumer {
  public:
    /// @brief Consume the enclosing integrator's timestep [fs].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }
    void set_timestep(double timestep) override {
        if (!std::isfinite(timestep) || timestep <= 0.0)
            throw std::invalid_argument(
                "NoseHoover: timestep must be finite and positive");
        dt_ = timestep;
    }

    /// @param T_start Ramp start / target temperature [K].
    /// @param tau_T Thermostat coupling time constant [fs].
    /// @param dt      Timestep [fs].
    /// @throws std::invalid_argument unless all three are finite and > 0.
    NoseHoover(double T_start, double tau_T, double dt);

    std::string name() const override { return "nose_hoover"; }
    /* role via Thermostat base */
    /// @brief Write-set: rescales velocities by the thermostat factor.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, +100),
                ATV::make_binding(ATV::md::Phase::final_integrate, +100)};
    }
    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Retune the thermostat setpoint between `Driver::run()` calls.
    ///
    /// Updates `T_start_` (the ramp anchor) and rescales the chain mass
    /// `Q_` to the new setpoint using the global DOF count cached at
    /// `build()`. Chain coordinate `xi_` is preserved by default — a
    /// continuous ramp keeps the integrator state, where a hard reset
    /// (e.g. between independent equilibration runs) would zero it.
    /// `T_stop_` is also moved to the new value, so a `set_T_target`
    /// call cancels any previously configured continuous ramp; configure
    /// the ramp again afterwards with `set_T_stop` if needed.
    ///
    /// Invariant: must be called between `Driver::run(...)` invocations on
    /// a built driver, never during a launch. The setter does not touch
    /// `n_dof_global_`, so the post-build atom count is reused; rebuild
    /// the driver if the system size changes.
    ///
    /// @param T_target New target temperature [K].
    /// @param reset_chain If true, also resets the integrator variable
    ///        `xi_` to 0 (use only when starting a fresh equilibration).
    void set_T_target(double T_target, bool reset_chain = false);

    /// @brief Set the ramp end temperature [K].
    ///
    /// Enables a continuous linear ramp from `T_start` to `T_stop` over
    /// the run span set by `set_run_span()`. With `T_stop == T_start` (the
    /// default) there is no ramp.
    ///
    /// @param T_stop Ramp end temperature [K].
    /// @return `*this`, so the call can chain before registration.
    NoseHoover& set_T_stop(double T_stop) {
        T_stop_ = T_stop;
        return *this;
    }

    /// @brief Set the temperature-ramp run span `[nfirst, nlast]` (in MD step
    ///        indices), captured at run setup.
    ///
    /// Must be called before the driver's `run()` if a ramp
    /// (`T_stop != T_start`) is configured. With the default span
    /// (`nlast <= nfirst`) the ramp `delta` is pinned to 0, so the
    /// setpoint stays at `T_start` — a no-op.
    ///
    /// @param nfirst First MD step index of the run.
    /// @param nlast  Last MD step index of the run.
    /// @return `*this`, so the call can chain before registration.
    NoseHoover& set_run_span(std::int64_t nfirst, std::int64_t nlast) {
        nfirst_ = nfirst;
        nlast_ = nlast;
        return *this;
    }

    /// @return Live thermostat setpoint [K] — for diagnostics / observers.
    double T_target() const noexcept { return T_live_; }

  private:
    /// @brief Interpolate the live thermostat setpoint for `step`. Returns
    ///        `T_start_` when no ramp is active.
    double compute_temp_target(std::int64_t step) const;

    double T_start_; ///< Ramp start temperature [K].
    double T_stop_;  ///< Ramp end temperature [K].
    double tau_T_;   ///< Coupling time constant [fs].
    double dt_;
    double xi_ = 0;        ///< Thermostat variable (single chain).
    double Q_ = 0;         ///< Thermostat mass.
    int n_dof_global_ = 0; ///< Cached at build() — used by set_T_target.
    double boltz_ = 1.0;   ///< The run's boltz, cached at build().

    // Temperature-ramp run span.
    std::int64_t nfirst_ = 0; ///< First MD step of the run.
    std::int64_t nlast_ = 0;  ///< Last MD step of the run.
    /// @brief Live thermostat setpoint [K], interpolated each step from
    /// the ramp; equals `T_start_` when no ramp is active.
    double T_live_ = 0.0;
};

} // namespace md
} // namespace cpu
} // namespace ATV
