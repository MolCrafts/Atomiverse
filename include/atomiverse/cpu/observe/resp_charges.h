#pragma once

#include "atomiverse/core/quantity.h"
#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <optional>
#include <vector>

namespace ATV::cpu
{
/// @brief Single-stage RESP for independent atomic charges on one molecule.
class RESPCharges
{
  public:
    /// @brief Set the hyperbolic restraint with fixed width 0.1 e.
    /// @param qwt Nonnegative Amber restraint weight in atomic units (zero for ordinary ESP).
    /// @param ihfree Exempt hydrogen atoms from the restraint.
    explicit RESPCharges(double qwt = 0.0005, bool ihfree = true);

    /// @brief Fit supplied samples with one exact total-charge constraint.
    /// @param values Potentials in Frame units (Hartree/e if unannotated).
    /// @param grid Probe coordinates in Frame units (Å if unannotated).
    /// @param frame Atomic positions and atomic numbers in site order.
    /// @param q_tot Molecular charge in Frame charge units.
    /// @param potential_unit Optional override for the samples.
    /// @param grid_unit Optional override for the probes.
    /// @return Charges in Frame order and Frame charge units.
    /// @throws std::invalid_argument for invalid samples, geometry or species.
    /// @throws std::runtime_error for singular or unconverged restrained fits.
    [[nodiscard]] std::vector<double> fit_potential(const std::vector<double>& values,
                                                    const std::vector<std::array<double, 3>>& grid, const Frame& frame,
                                                    double q_tot, std::optional<units::Unit> potential_unit = {},
                                                    std::optional<units::Unit> grid_unit = {}) const;

  private:
    double qwt_;
    bool ihfree_;
};
} // namespace ATV::cpu
