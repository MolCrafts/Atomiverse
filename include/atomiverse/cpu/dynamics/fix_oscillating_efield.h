/// @file cpu/dynamics/fix_oscillating_efield.h
/// @brief CPU oscillating (AC) uniform external electric field.
#pragma once
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/oscillating_efield.h"

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <stdexcept>

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{

/// @brief Apply a uniform **time-dependent** electric field to charged atoms.
///
/// The field acts on charges only:
///
///   \[
///     \mathbf{E}(t) = \mathbf{E}_0\cos\!\bigl(2\pi\, t / T + \varphi\bigr),
///     \quad t = \sum_{j=1}^{n_{\mathrm{step}}}\Delta t_j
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
/// `units.electric_field` conversion at each force evaluation. Unwrapped
/// coordinates use orthorhombic image flags (triclinic throws).
///
/// Instantaneous energy uses the constant-path formula with \(\mathbf{E}\)
/// frozen at the step value, i.e. the potential
/// \(\phi=-\mathbf{E}\cdot\mathbf{r}\) is constant over a timestep.
///
/// The phase uses elapsed time, the sum of completed intervals. With adaptive steps,
/// read last_Ex(), last_Ey() and last_Ez() for the field actually applied.
/// Setup samples the current completed step. A Verlet force evaluation
/// after drift samples the next step, including across continued runs. Bound by
/// default at `md::Phase::post_force`.
///
/// Spatially varying fields, regions and dipole torques are not supported.
class FixOscillatingEfield : public cpu::Bias, public cpu::TimestepConsumer
{
  public:
    /// @brief Consume the enclosing integrator's timestep [run time].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    bool timestep_required() const override { return false; }

    /// @param Ex0 Amplitude of \(E_x\) [run electric field].
    /// @param Ey0 Amplitude of \(E_y\) [run electric field].
    /// @param Ez0 Amplitude of \(E_z\) [run electric field].
    /// @param period Oscillation period \(T\) [run time] (must be \(> 0\)).
    /// @param dt Initial positive interval [run time]. The integrator publishes subsequent intervals.
    /// @param phase Phase offset \(\varphi\) [rad] (default 0).
    FixOscillatingEfield(double Ex0, double Ey0, double Ez0, double period, double dt, double phase = 0.0)
        : timestep_(dt)
    {
        ATV::md::internal::validate_oscillating_timestep(dt);
        set_field(Ex0, Ey0, Ez0);
        set_waveform(period, phase);
    }

    /// @brief Replace the amplitude.
    /// @param Ex0 Amplitude of \(E_x\) [run electric field].
    /// @param Ey0 Amplitude of \(E_y\) [run electric field].
    /// @param Ez0 Amplitude of \(E_z\) [run electric field].
    void set_field(double Ex0, double Ey0, double Ez0)
    {
        ATV::md::internal::validate_oscillating_amplitude(Ex0, Ey0, Ez0);
        Ex0_ = Ex0;
        Ey0_ = Ey0;
        Ez0_ = Ez0;
    }
    [[nodiscard]] double Ex0() const noexcept { return Ex0_; } ///< Amplitude along x [run electric field].
    [[nodiscard]] double Ey0() const noexcept { return Ey0_; } ///< Amplitude along y [run electric field].
    [[nodiscard]] double Ez0() const noexcept { return Ez0_; } ///< Amplitude along z [run electric field].

    /// @brief Replace the time dependence.
    /// @param period Period \(T\) > 0 [run time].
    /// @param phase Phase \(\varphi\) [rad].
    void set_waveform(double period, double phase)
    {
        ATV::md::internal::validate_oscillating_waveform(period, phase);
        period_ = period;
        phase_ = phase;
    }
    [[nodiscard]] double period() const noexcept { return period_; } ///< Period [run time].
    [[nodiscard]] double phase() const noexcept { return phase_; }   ///< Phase [rad].

    /// @brief Replace the clock. The enclosing integrator publishes its own.
    /// @param timestep \(\Delta t\) > 0 [run time].
    void set_timestep(double timestep) override
    {
        ATV::md::internal::validate_oscillating_timestep(timestep);
        timestep_ = timestep;
    }
    [[nodiscard]] double timestep() const noexcept { return timestep_; } ///< Timestep [run time].

    std::string name() const override { return "fix_oscillating_efield"; }

    std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    /// @brief Track schedule edits after the integrator publishes its timestep.
    /// @return Generation of the force at the completed step.
    std::uint64_t force_revision() const override
    {
        return amplitude_revision_.observe(Ex0_, Ey0_, Ez0_) + clock_revision_.observe(period_, timestep_, phase_);
    }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Fixed-step projection at \(t=n\Delta t\) using the current interval. See last_Ex() for adaptive steps.
    /// @param step Number of equal intervals.
    /// @return x component [run electric field].
    double field_x(BigInt step) const noexcept { return Ex0_ * oscillation_(static_cast<double>(step) * timestep_); }
    /// @brief Fixed-step projection at \(t=n\Delta t\) using the current interval. See last_Ey() for adaptive steps.
    /// @param step Number of equal intervals.
    /// @return y component [run electric field].
    double field_y(BigInt step) const noexcept { return Ey0_ * oscillation_(static_cast<double>(step) * timestep_); }
    /// @brief Fixed-step projection at \(t=n\Delta t\) using the current interval. See last_Ez() for adaptive steps.
    /// @param step Number of equal intervals.
    /// @return z component [run electric field].
    double field_z(BigInt step) const noexcept { return Ez0_ * oscillation_(static_cast<double>(step) * timestep_); }

    /// @return Last field energy contribution written this launch [run energy].
    double last_energy() const noexcept { return last_u_; }

    /// @return Last instantaneous field components applied [run electric field].
    double last_Ex() const noexcept { return last_Ex_; }
    double last_Ey() const noexcept { return last_Ey_; }
    double last_Ez() const noexcept { return last_Ez_; }

  private:
    double Ex0_ = 0.0, Ey0_ = 0.0, Ez0_ = 0.0;
    double period_ = 1.0;
    double timestep_ = 1.0;
    double phase_ = 0.0;
    mutable ATV::internal::ForceArgumentRevision amplitude_revision_;
    mutable ATV::internal::ForceArgumentRevision clock_revision_;
    double oscillation_(double t) const noexcept { return std::cos(2.0 * M_PI * t / period_ + phase_); }

    double last_u_ = 0.0;
    double last_Ex_ = 0.0;
    double last_Ey_ = 0.0;
    double last_Ez_ = 0.0;
};

} // namespace ATV::cpu::md
