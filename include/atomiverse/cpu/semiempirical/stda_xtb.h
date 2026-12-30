/// @file cpu/semiempirical/stda_xtb.h
#pragma once

#include "atomiverse/core/unit_constants.h"
#include <vector>

namespace ATV::cpu
{
class Frame;
namespace semiempirical
{
/// @brief Vertical singlet sticks and the selected configurations in matrix order.
class StdaXtbResult
{
  public:
    /// @return Zero-based occupied MO indices, primaries first.
    [[nodiscard]] const std::vector<int>& pair_occ() const { return occ_; }
    /// @return Zero-based virtual MO indices including the occupied offset.
    [[nodiscard]] const std::vector<int>& pair_virt() const { return virt_; }
    /// @return Number of configurations selected before perturbative screening.
    [[nodiscard]] int n_primary() const { return primary_; }
    /// @return Shifted orbital differences [eV], one per selected configuration.
    [[nodiscard]] const std::vector<double>& gap_ev() const { return gap_; }
    /// @return Ascending excitation energies [eV].
    [[nodiscard]] const std::vector<double>& energy_ev() const { return energy_; }
    /// @return Dimensionless length-gauge strengths in root order, including dark states.
    [[nodiscard]] const std::vector<double>& oscillator_strength() const { return strength_; }
    /// @return Euclidean norms of the selected eigenproblem residuals [Ha].
    [[nodiscard]] const std::vector<double>& residual_ha() const { return residual_; }

  private:
    friend class StdaXtb;
    int primary_ = 0;
    std::vector<int> occ_, virt_;
    std::vector<double> gap_, energy_, strength_, residual_;
};

/// @brief Molecular sTDA-xTB at zero electronic temperature (Grimme and Bannwarth, JCP 145, 054103).
class StdaXtb
{
  public:
    /// @brief Prepare a fixed, isolated neutral closed-shell reference and selected singlet matrix.
    /// @param frame H/C/N/O atoms with atomic numbers and positions in Frame units. Unchanged.
    /// @param energy_cutoff_ev Inclusive upper bound [eV], positive.
    /// @param pt_threshold_ha Nonnegative threshold for promoting secondary configurations [Ha].
    StdaXtb(const Frame& frame, double energy_cutoff_ev, double pt_threshold_ha = 1e-4);
    /// @brief Read the energy window used for selection and diagonalization.
    /// @return Inclusive upper bound [eV].
    [[nodiscard]] double energy_cutoff_ev() const { return limit_ * units::kHartreeInEv; }
    /// @brief Read the perturbative screening setting.
    /// @return Promotion threshold for secondary configurations [Ha].
    [[nodiscard]] double pt_threshold_ha() const { return pt_threshold_ha_; }
    /// @brief Diagonalize the selected response matrix.
    /// @param n_states Number of lowest positive singlet roots.
    /// @return Vertical spectrum. Throws if fewer roots lie in the requested energy window.
    [[nodiscard]] StdaXtbResult solve(int n_states) const;

  private:
    double limit_;
    double pt_threshold_ha_;
    StdaXtbResult pairs_;
    std::vector<double> matrix_, dipole_;
};
} // namespace semiempirical
} // namespace ATV::cpu
