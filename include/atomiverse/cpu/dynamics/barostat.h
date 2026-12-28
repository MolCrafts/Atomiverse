/// @file cpu/dynamics/barostat.h
/// @brief CPU Berendsen isotropic barostat.
#pragma once

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <stdexcept>

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/barostat.h"

namespace ATV::cpu::md
{

/// @brief Berendsen isotropic pressure coupling (Berendsen et al. 1984).
///
/// At each call it computes the pressure from the final kinetic tensor and
/// force virial, before changing volume V. Positive pressure is compressive.
///
///     P = nktv2p · trace(stress + stress_kinetic) / (3 V) μ³ = clamp(1 + dt (P
///     − P_target) / (tau_P · bulk_modulus), 0.5, 2)
///
/// The safety clamp limits extreme volume changes. Positions are scaled about
/// zero. Remapping preserves velocities and the force for the next half-kick.
///
/// Bound at `end_of_step @ -45`, after `Reduce @ -50`. In multi-rank
/// runs `frame.stress` is the globally-reduced virial after Reduce,
/// so every rank computes the SAME `μ` and applies the SAME box update --
/// the box stays consistent across ranks without any extra collective.
///
/// `bulk_modulus` defaults to 10.0, in the run's pressure unit like the target
/// (real: atm, metal: bar). The earlier default of 1.0 dated from pressures in
/// eV/Å³, where it meant ~1.6 Mbar; read in bar or atm it made the dilation
/// ~10⁶ times more aggressive than intended.
///
/// Pressure sign: `P = +trace/(3V)`, positive when compressive, as in
/// `NoseHooverNH`.
class Barostat : public cpu::Barostat, public cpu::TimestepConsumer
{
  public:
    /// @brief Consume the enclosing integrator's timestep [style time].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    void set_timestep(double timestep) override
    {
        if (!std::isfinite(timestep) || timestep <= 0.0)
            throw std::invalid_argument("Barostat: timestep must be finite and positive");
        dt_ = timestep;
    }

    /// @brief Isotropic Berendsen barostat.
    /// @param P_target Target pressure [style pressure](`+trace (σ)/(3V)`,
    ///                     positive ⇔ compressive). The run's pressure unit
    ///                     (metal: bar, real: atm).
    /// @param tau_P Barostat coupling time constant [style time].
    /// @param dt           MD step size [style time].
    /// @param bulk_modulus Tunable modulus `β` [style pressure]. Larger ⇒
    ///                     smaller per-step rescale ⇒ slower relaxation.
    ///                     Default `10.0`.
    Barostat(double P_target, double tau_P, double dt, double bulk_modulus = 10.0);

    [[nodiscard]] std::string name() const override { return "barostat"; }
    /* role via Barostat base */
    /// @brief Reads `frame.stress` and `frame.stress_kinetic` (written by
    /// `KineticEnergy` at end_of_step @ -100) to derive the internal
    /// pressure for the rescaling factor `μ`.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, -45)};
    }
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Toggle pressure coupling at runtime (default: enabled).
    /// When disabled `launch()` is a no-op — useful for multi-stage
    /// protocols that mix NVT and NPT segments under one driver.
    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    /// @brief Retune the pressure setpoint between `Driver::run()` segments.
    /// @param P_target Finite target pressure [style pressure].
    void set_P_target(double P_target);
    [[nodiscard]] double P_target() const noexcept { return P_target_; }

    /// @brief Retune the modulus `β` at runtime.
    /// @param bulk_modulus Modulus > 0 [style pressure].
    void set_bulk_modulus(double bulk_modulus);
    [[nodiscard]] double bulk_modulus() const noexcept { return bulk_modulus_; }

  private:
    double P_target_, tau_P_, dt_, bulk_modulus_;
    bool enabled_ = true;
};

} // namespace ATV::cpu::md
