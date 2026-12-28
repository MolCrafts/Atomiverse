/// @file cpu/electronic/electronic_thermostat.h
/// @brief ElectronicThermostat — settings of the Nosé–Hoover control of T_e.
#pragma once

#include <cmath>
#include <stdexcept>

namespace ATV::cpu::electronic
{

/// @brief Nosé–Hoover control of the fictitious electronic kinetic energy, for
///        plane-wave, GPW and Gaussian Car–Parrinello alike. The values are
///        checked here, so every object of this type is valid.
class ElectronicThermostat
{
  public:
    /// @brief Set the target and the coupling time.
    /// @param ekin_target_ha Target kinetic energy \(K_0\) [Hartree], > 0.
    /// @param tau_e_fs Coupling time \(\tau_e\) [fs], > 0.
    /// @throws std::invalid_argument when a value is not finite and > 0.
    explicit ElectronicThermostat(double ekin_target_ha = 1e-5, double tau_e_fs = 50.0)
        : ekin_target_ha_(ekin_target_ha), tau_e_fs_(tau_e_fs)
    {
        if (!(ekin_target_ha > 0.0) || !std::isfinite(ekin_target_ha))
            throw std::invalid_argument("ElectronicThermostat: ekin_target_ha must be finite and > 0");
        if (!(tau_e_fs > 0.0) || !std::isfinite(tau_e_fs))
            throw std::invalid_argument("ElectronicThermostat: tau_e_fs must be finite and > 0");
    }

    [[nodiscard]] double ekin_target_ha() const { return ekin_target_ha_; }
    [[nodiscard]] double tau_e_fs() const { return tau_e_fs_; }

  private:
    double ekin_target_ha_; ///< Target \(K_0\) [Hartree].
    double tau_e_fs_;       ///< Coupling time \(\tau_e\) [fs].
};

} // namespace ATV::cpu::electronic
