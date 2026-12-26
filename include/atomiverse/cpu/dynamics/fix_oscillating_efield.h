/// @file cpu/dynamics/fix_oscillating_efield.h
/// @brief CPU oscillating (AC) uniform external electric field — LAMMPS variable `fix efield`.
#pragma once
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/oscillating_efield.h"
#include "atomiverse/core/unit_system.h"

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <stdexcept>

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Apply a uniform **time-dependent** electric field to charged atoms.
///
/// Mirrors LAMMPS `fix efield` with equal-style variable components
/// (`lammps/src/fix_efield.cpp`, charge interactions):
///
///   \[
///     \mathbf{E}(t) = \mathbf{E}_0\cos\!\bigl(2\pi\, t / T + \varphi\bigr),
///     \quad t = n_{\mathrm{step}}\,\Delta t
///   \]
///
///   \[
///     \mathbf{F}_i \mathrel{+}= q_i\,\texttt{qe2f}\,\mathbf{E}(t),\qquad
///     U \mathrel{+}= -q_i\,\texttt{qe2f}\,\mathbf{E}(t)\cdot
///     \mathbf{r}_i^{\mathrm{u}}
///   \]
///
/// Field amplitudes, period, timestep, charge, force and energy follow the
/// run's unit profile; the phase \(\varphi\) is in rad. `qe2f` is the run's
/// `units.electric_field` conversion, prepared in `build()`. Unwrapped
/// coordinates use orthorhombic image flags (triclinic throws).
///
/// Instantaneous energy uses the constant-path formula with \(\mathbf{E}\)
/// frozen at the step value (LAMMPS treats variable fields as constant over
/// a timestep; pin energy via `potential` atom-style variable matching
/// \(\phi=-\mathbf{E}\cdot\mathbf{r}\)).
///
/// Setup samples the current completed step. A Verlet force evaluation
/// after drift samples the next step, including across continued runs.
/// Bound by default at `md::Phase::post_force` (LAMMPS POST_FORCE mask).
///
/// ── Not in scope (see spec `oscillating-efield-md`) ───────────────────
/// atom-style spatial fields, region keyword, dipole torque, arbitrary
/// equal-style expression engine beyond AC cosine.
class FixOscillatingEfield : public cpu::Bias, public cpu::TimestepConsumer {
  public:
    /// @brief Consume the enclosing integrator's timestep [run time].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }
    void set_timestep(double timestep) override {
        if (!std::isfinite(timestep) || timestep <= 0.0)
            throw std::invalid_argument(
                "FixOscillatingEfield: timestep must be finite and positive");
        dt = timestep;
    }

    /// @param Ex0 Amplitude of \(E_x\) [run electric field].
    /// @param Ey0 Amplitude of \(E_y\) [run electric field].
    /// @param Ez0 Amplitude of \(E_z\) [run electric field].
    /// @param period Oscillation period \(T\) [run time] (must be \(> 0\)).
    /// @param dt Timestep \(\Delta t\) [run time] (must be \(> 0\)); \(t = n\cdot\Delta t\).
    /// @param phase Phase offset \(\varphi\) [rad] (default 0).
    FixOscillatingEfield(double Ex0, double Ey0, double Ez0, double period,
                         double dt, double phase = 0.0) noexcept
        : Ex0(Ex0), Ey0(Ey0), Ez0(Ez0), period(period), dt(dt), phase(phase) {}

    /// Amplitudes [run electric field] — public members (no Config bag).
    double Ex0 = 0.0;
    double Ey0 = 0.0;
    double Ez0 = 0.0;
    /// Period \(T\) [run time].
    double period = 1.0;
    /// Timestep \(\Delta t\) [run time] used to form \(t = n\cdot\Delta t\).
    double dt = 1.0;
    /// Phase \(\varphi\) [rad].
    double phase = 0.0;

    std::string name() const override { return "fix_oscillating_efield"; }

    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    void build(const BuildContext& ctx) override {
        field_units_ = ctx.runtime.units.electric_field;
    }
    /// @brief Track schedule edits after the integrator publishes its timestep.
    /// @return Generation of the force at the completed step.
    std::uint64_t force_revision() const override {
        // Reject invalid edits before setup clears the completed-step forces.
        ATV::md::internal::validate_oscillating_field(*this);
        return amplitude_revision_.observe(Ex0, Ey0, Ez0)
               + clock_revision_.observe(period, dt, phase);
    }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Instantaneous \(E_x(n)\) [run electric field] at MD step \(n\).
    double field_x(BigInt step) const noexcept {
        return Ex0 * std::cos(omega_t(step));
    }
    /// @brief Instantaneous \(E_y(n)\) [run electric field] at MD step \(n\).
    double field_y(BigInt step) const noexcept {
        return Ey0 * std::cos(omega_t(step));
    }
    /// @brief Instantaneous \(E_z(n)\) [run electric field] at MD step \(n\).
    double field_z(BigInt step) const noexcept {
        return Ez0 * std::cos(omega_t(step));
    }

    /// @return Last field energy contribution written this launch [run energy].
    double last_energy() const noexcept { return last_u_; }

    /// @return Last instantaneous field components applied [run electric field].
    double last_Ex() const noexcept { return last_Ex_; }
    double last_Ey() const noexcept { return last_Ey_; }
    double last_Ez() const noexcept { return last_Ez_; }

  private:
    mutable ATV::internal::ForceArgumentRevision amplitude_revision_;
    mutable ATV::internal::ForceArgumentRevision clock_revision_;
    units::Conversion field_units_;
    /// \(2\pi t/T + \varphi\) with \(t = n\cdot\Delta t\).
    double omega_t(BigInt step) const noexcept {
        const double t = static_cast<double>(step) * dt;
        return 2.0 * M_PI * t / period + phase;
    }

    double last_u_ = 0.0;
    double last_Ex_ = 0.0;
    double last_Ey_ = 0.0;
    double last_Ez_ = 0.0;
};

} // namespace md
} // namespace cpu
} // namespace ATV
