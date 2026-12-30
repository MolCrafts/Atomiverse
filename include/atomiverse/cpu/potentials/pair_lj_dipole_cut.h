/// @file cpu/potentials/pair_lj_dipole_cut.h
/// @brief Cutoff LJ sites with permanent point dipoles.
#pragma once

#include "atomiverse/cpu/potentials/internal/point_dipole_pair.h"

namespace ATV::cpu
{
/// @brief Evaluate LJ, charge and permanent point moments in one half-list pass.
/// The moments stay fixed in laboratory coordinates. Torque is minus the
/// derivative with respect to an active rotation about the site.
class PairLJDipoleCut final : public internal::PointDipolePair
{
  public:
    /// @brief Construct with Lorentz–Berthelot mixing and unshifted interactions.
    /// @param coeffs Symmetric LJ rows in run energy and length units.
    /// @param cut_lj Default LJ cutoff in run length units.
    /// @param cut_coul Electrostatic cutoff in run length units, default cut_lj.
    PairLJDipoleCut(std::vector<LJTypeCoeff> coeffs, double cut_lj, std::optional<double> cut_coul = std::nullopt)
        : PointDipolePair(std::move(coeffs), cut_lj, cut_coul)
    {
    }
    [[nodiscard]] std::string name() const override { return "lj/cut/dipole/cut"; }
    /// @return Whether each LJ energy is shifted to zero at its cutoff.
    [[nodiscard]] bool energy_shift() const { return shift_; }
    /// @brief Configure the LJ energy shift before building.
    /// @param on Enable subtraction of each pair's cutoff energy.
    /// @throws std::logic_error while a driver holds the built evaluator.
    void set_energy_shift(bool on)
    {
        require_configurable_();
        shift_ = on;
    }

  private:
    bool shift_ = false;
    void resolve_coefficients(int count, LJTypeTable& table, std::vector<Tangent>& /*tangents*/) const override
    {
        table.build(count, shift_);
    }
};
} // namespace ATV::cpu
