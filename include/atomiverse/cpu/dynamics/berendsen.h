/// @file cpu/dynamics/berendsen.h
/// @brief CPU Berendsen weak-coupling thermostat.
#pragma once

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/thermostat.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV::cpu::md
{

/// @brief Berendsen thermostat — weak coupling to an external bath.
///
/// Berendsen, Postma, van Gunsteren, DiNola, Haak, "Molecular dynamics with
/// coupling to an external bath", *J. Chem. Phys.* **81**, 3684 (1984), DOI
/// [10.1063/1.448118](https://doi.org/10.1063/1.448118).
///
/// Once per step every velocity is scaled by the single global factor
///
/// \f[
///   \lambda = \sqrt{1 + \frac{\Delta t}{\tau}\left(\frac{T_0}{T} - 1\right)}
/// \f]
///
/// with \f$T\f$ the instantaneous temperature from the global kinetic energy
/// over \f$N_f\f$ degrees of freedom.
///
/// This is not a canonical thermostat: Berendsen suppresses the kinetic-energy fluctuations of the
/// canonical ensemble, and not uniformly across degrees of freedom (the "flying ice cube", where
/// energy drains into translation). Use `FixCSVR` (Bussi) for sampling; use this class to follow a
/// published protocol that names Berendsen.
///
/// ## Units
///
/// \f$\tau\f$ is in run time units, as everywhere else in `cpu/dynamics`: a
/// coupling time of 0.1 ps is `tau = 0.1` in `metal` and `tau = 100.0` in `real`.
///
/// ## Bookkeeping
///
/// The Frame accumulates \f$-\sum \Delta K\f$ in `kThermostatEnergy` and publishes it in
/// `kConserved` alongside the potential and kinetic energy. Read it as the
/// thermostat's cumulative work, **not** as a conserved quantity: Berendsen
/// dynamics does not come from a Hamiltonian, so a flat sum here is a
/// diagnostic, not evidence of a good ensemble.
class Berendsen : public cpu::Thermostat, public cpu::TimestepConsumer
{
  public:
    /// @brief Consume the enclosing integrator's timestep [run time units].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    /// @brief Replace the constructor timestep.
    /// @param timestep Positive finite step [run time units].
    void set_timestep(double timestep) override
    {
        if (!std::isfinite(timestep) || timestep <= 0.0)
            throw std::invalid_argument("Berendsen: timestep must be finite and positive");
        dt_ = timestep;
    }

    /// @brief Couple the whole system to a fixed or linearly ramped bath.
    /// @param T_start Initial target [run temperature units].
    /// @param tau Coupling time [run time units].
    /// @param dt Timestep if the integrator supplies none [run time units].
    /// @param T_stop Final target [run temperature units], defaults to T_start.
    /// @throws std::invalid_argument for nonpositive or nonfinite parameters.
    Berendsen(double T_start, double tau, double dt, std::optional<double> T_stop = std::nullopt);

    [[nodiscard]] std::string name() const override { return "berendsen"; }

    /// @brief Consume the global kinetic moments immediately after reduction.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, -49)};
    }

    /// @brief Publish the diagnostic sum without exchanging heat during setup.
    void initialize_forces(const cpu::LaunchContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Set the interpolation window before running with unequal targets.
    /// @param first Completed step at the initial target.
    /// @param last Completed step at the final target, greater than first.
    void set_run_span(BigInt first, BigInt last);

    /// @brief Change the endpoint and window together. Hold the endpoint afterwards.
    /// @param T_stop Final target [run temperature units].
    /// @param nfirst Completed step at the initial target.
    /// @param nlast Completed step at the final target.
    void set_ramp(double T_stop, BigInt nfirst, BigInt nlast);

    /// @return Initial target [run temperature units].
    [[nodiscard]] double T_start() const noexcept { return T_start_; }
    /// @return Final target [run temperature units].
    [[nodiscard]] double T_stop() const noexcept { return T_stop_; }
    /// @return Coupling time [run time units].
    [[nodiscard]] double tau() const noexcept { return tau_; }
    /// @return Current timestep [run time units].
    [[nodiscard]] double dt() const noexcept { return dt_; }
    /// @return Most recent target [run temperature units].
    [[nodiscard]] double T_target() const noexcept { return T_live_; }
    /// @return Frame bath work at the last setup or step [run energy units].
    [[nodiscard]] double thermostat_energy() const noexcept { return thermostat_energy_; }

  private:
    double T_start_, T_stop_, tau_, dt_;
    std::optional<std::pair<BigInt, BigInt>> span_;
    double T_live_;
    double thermostat_energy_ = 0;
};

} // namespace ATV::cpu::md
