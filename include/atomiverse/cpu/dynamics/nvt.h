/// @file cpu/dynamics/nvt.h
/// @brief cpu::md::NVT — canonical-ensemble setup that bundles velocity-Verlet
///        integration with a selectable thermostat.
///
/// One call, `sim.set_nvt(cpu::md::NVT(dt, T, tau))`,
/// configures the canonical ensemble; no separate `set_integrator` +
/// `set_thermostat` is needed.
///
/// `NVT` is a configuration carrier, not a component: `MD::set_nvt` expands it
/// into the existing `VelocityVerlet` integrator + the chosen thermostat
/// (`NoseHoover` or `FixCSVR`), each registered with its own validated phase
/// bindings. This is deliberate — a single bundled component cannot reproduce
/// Nose-Hoover's operator splitting (its thermostat half-steps bind to BOTH
/// `initial_integrate` and `final_integrate` at order +100, interleaved with
/// the integrator at order 0; a lone component sees only the phase, not the
/// order, so it cannot drive integrator-then-thermostat within one phase).
/// Composing the proven components keeps each thermostat's physics exactly as
/// validated standalone.
///
/// @note `NVT` holds both thermostat choices under one abstraction; the
/// standalone `VelocityVerlet` / `NoseHoover` / `FixCSVR` components plus the
/// `set_integrator` + `set_thermostat` model remain available.
#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace ATV::cpu::md
{

/// @brief Canonical-ensemble (NVT) configuration: velocity-Verlet + a chosen
///        thermostat, applied via `MD::set_nvt`.
class NVT
{
  public:
    /// @brief Thermostat strategy bundled under NVT.
    enum class Thermostat
    {
        NoseHoover,
        CSVR
    };

    /// @brief Linear change of the target temperature.
    struct Ramp
    {
        double T_stop;      ///< Temperature after the ramp [K].
        std::int64_t first; ///< First MD step.
        std::int64_t last;  ///< Last MD step.
    };

    /// @brief Constant-temperature setup.
    /// @param dt Timestep [run time units].
    /// @param T Target temperature [K], also the start of a ramp.
    /// @param tau Coupling time [run time units].
    /// @param thermostat Thermostat kind.
    /// @param seed Random seed of CSVR. Nosé–Hoover draws no numbers.
    NVT(double dt, double T, double tau, Thermostat thermostat = Thermostat::CSVR, std::uint32_t seed = 0)
        : dt_(dt), T_(T), tau_(tau), thermostat_(thermostat), seed_(seed)
    {
        if (!(dt > 0.0) || !std::isfinite(dt) || !(T > 0.0) || !std::isfinite(T) || !(tau > 0.0) || !std::isfinite(tau))
            throw std::invalid_argument(
                "NVT: dt [run time units], T [K] and tau [run time units] must be finite and > 0");
    }

    /// @brief Move the target linearly from `T` to `T_stop` over the MD steps
    ///        `[first, last]` and hold it at `T_stop` afterwards.
    /// @param T_stop Final temperature > 0 [K].
    /// @param first First MD step of the ramp.
    /// @param last Last MD step of the ramp, > `first`.
    void set_ramp(double T_stop, std::int64_t first, std::int64_t last)
    {
        if (!(T_stop > 0.0) || !std::isfinite(T_stop))
            throw std::invalid_argument("NVT: T_stop must be finite and > 0 [K]");
        if (last <= first)
            throw std::invalid_argument("NVT: the ramp needs last > first");
        ramp_ = Ramp{T_stop, first, last};
    }

    [[nodiscard]] double dt() const noexcept { return dt_; }                     ///< Timestep [run time units].
    [[nodiscard]] double T() const noexcept { return T_; }                       ///< Target temperature [K].
    [[nodiscard]] double tau() const noexcept { return tau_; }                   ///< Coupling time [run time units].
    [[nodiscard]] Thermostat thermostat() const noexcept { return thermostat_; } ///< Thermostat kind.
    [[nodiscard]] std::uint32_t seed() const noexcept { return seed_; }          ///< Random seed of CSVR.
    [[nodiscard]] const std::optional<Ramp>& ramp() const noexcept { return ramp_; } ///< Temperature ramp, if any.

  private:
    double dt_;
    double T_;
    double tau_;
    Thermostat thermostat_;
    std::uint32_t seed_;
    std::optional<Ramp> ramp_;
};

} // namespace ATV::cpu::md
