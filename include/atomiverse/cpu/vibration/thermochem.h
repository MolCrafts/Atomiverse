/// @file cpu/vibration/thermochem.h
/// @brief cpu::vib::Thermochem — harmonic-oscillator / rigid-rotor
///        thermochemistry.
///
/// Bound at `vib::Phase::thermochem`, after `HessianDiagonalizer` (which runs at
/// `vib::Phase::diagonalize`) has populated the normal-mode frequencies.
/// On the finalize pass it computes the electronic / translational /
/// rotational / vibrational contributions to the zero-point energy,
/// internal energy U, enthalpy H, entropy S and Gibbs free energy G, each
/// component separately, then aggregates the totals.
///
/// All thermodynamic quantities are reported in Hartree (Eh) and Eh/K. U, H and G are reported with the
/// electronic energy set to zero, so `g_thermal` is the thermal correction `G_tot - E0`.
///
/// The caller supplies the rotational symmetry number sigma (`symmetry_number`); it is not detected.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"

namespace ATV::cpu::vib
{

struct HessianResult;

/// @brief Observer component computing harmonic thermochemistry.
///
/// An observer: it derives thermodynamic quantities from the normal-mode frequencies and writes them
/// into the shared `HessianWorkspace`; it performs no I/O and writes no `cpu::Frame` field.
class Thermochem : public cpu::Observer
{
  public:
    /// @brief Bind to a driver-owned workspace.
    /// @param ws Non-owning pointer to the shared Hessian workspace (may be
    ///        null for test-only role checks).
    /// @param temperature Temperature [K] (≥ 0, default standard ambient).
    /// @param pressure Pressure in the run units (> 0, default 1 atm in bar).
    /// @param multiplicity Electronic spin multiplicity `2S+1` (≥ 1).
    /// @param symmetry_number Rotational symmetry number sigma (≥ 1, not auto-detected).
    /// @throws std::invalid_argument when a value is out of range.
    explicit Thermochem(HessianWorkspace* ws = nullptr, double temperature = 298.15, double pressure = 1.01325,
                        int multiplicity = 1, int symmetry_number = 1);

    /// @brief Evaluate ideal-gas RRHO heat capacities without changing the result.
    /// @param result Molecular spectrum with rigid motions projected out [cm^-1].
    ///        Only strictly positive modes contribute to the vibrational term.
    /// @param temperature Finite, positive temperature [K].
    /// @return Constant-volume and constant-pressure capacities (Cv, Cp) [Hartree/K per molecule].
    /// @throws std::invalid_argument for invalid temperature, mode count or nonfinite frequencies.
    [[nodiscard]] static std::pair<double, double> heat_capacities(const HessianResult& result, double temperature);

    /// @return Temperature [K].
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Pressure in the run units.
    [[nodiscard]] double pressure() const { return pressure_; }
    /// @return Spin multiplicity `2S+1`.
    [[nodiscard]] int multiplicity() const { return multiplicity_; }
    /// @return Rotational symmetry number.
    [[nodiscard]] int symmetry_number() const { return symmetry_number_; }

    [[nodiscard]] std::string name() const override { return "vib_thermochem"; }

    /// @brief Default binding: `vib::Phase::thermochem` @ 0.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::vib::Phase::thermochem, 0)};
    }

    /// @brief Compute the harmonic thermochemistry on the finalize pass.
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    HessianWorkspace* ws_; ///< Non-owning; driver-owned (may be null).
    double temperature_;
    double pressure_;
    int multiplicity_;
    int symmetry_number_;
};

} // namespace ATV::cpu::vib
