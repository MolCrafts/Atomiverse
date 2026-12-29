#pragma once

#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/hirshfeld_ratio.h"

namespace ATV::cpu::scf
{
/// @brief Isolated many-body dispersion with range-separated self-consistent screening at fixed volumes.
class MBD
{
  public:
    /// @brief Choose the Fermi damping law (PBE defaults).
    /// @param beta Positive dimensionless range scale.
    /// @param damping Positive dimensionless steepness.
    explicit MBD(double beta = 0.83, double damping = 6.0);

    /// @return Dimensionless range scale.
    [[nodiscard]] double beta() const { return beta_; }
    /// @return Dimensionless Fermi steepness.
    [[nodiscard]] double damping() const { return damping_; }

    /// @brief Evaluate the dispersion correction without a density calculation.
    /// @param frame Unboxed local atoms with atomic numbers, positions [Å] and positive kAtomHirshfeldRatio.
    /// @return Dispersion energy [Ha].
    double calc_energy(const Frame& frame);

    /// @brief Static screened isotropic polarizabilities from the last successful evaluation.
    /// @return Values in Frame order [Bohr³], empty before the first evaluation.
    [[nodiscard]] const std::vector<double>& screened_alpha() const { return screened_alpha_; }

  private:
    double beta_;
    double damping_;
    std::vector<double> screened_alpha_;
};
} // namespace ATV::cpu::scf
