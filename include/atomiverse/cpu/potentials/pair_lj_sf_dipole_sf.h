/// @file cpu/potentials/pair_lj_sf_dipole_sf.h
/// @brief Force-shifted LJ sites with permanent point dipoles.
#pragma once

#include "atomiverse/cpu/potentials/internal/point_dipole_pair.h"
#include <map>
#include <utility>

namespace ATV::cpu
{

/// @brief Truncate each interaction with a continuous energy and force.
/// The LJ tangent uses squared separation. Multipole tangents use distance
/// at fixed orientation. Both site torques vanish at the electrostatic cutoff.
class PairLJSFDipoleSF final : public internal::PointDipolePair
{
  public:
    /// @brief Construct with Lorentz–Berthelot mixing and arithmetic cutoff mixing.
    /// @param coeffs Symmetric LJ rows in run units. A row cutoff sets both radii.
    /// @param cut_lj Default LJ cutoff [length].
    /// @param cut_coul Default multipole cutoff [length], default cut_lj.
    /// @param scale Default dimensionless multiplier of all electrostatic terms.
    PairLJSFDipoleSF(const std::vector<LJTypeCoeff>& coeffs, double cut_lj,
                     std::optional<double> cut_coul = std::nullopt, double scale = 1);
    [[nodiscard]] std::string name() const override { return "lj/sf/dipole/sf"; }
    /// @return Default electrostatic scale.
    [[nodiscard]] double scale() const { return scale_; }
    /// @brief Read the effective electrostatics for either order of a type pair.
    /// @param i First atom type.
    /// @param j Second atom type.
    /// @return Dimensionless scale and multipole cutoff [length], including arithmetic mixing.
    [[nodiscard]] std::pair<double, double> electrostatics(int i, int j) const;
    /// @brief Override electrostatics for an unordered pair before building.
    /// @param i First atom type.
    /// @param j Second atom type.
    /// @param scale Dimensionless multiplier for all three multipole terms.
    /// @param cut_coul Multipole cutoff [length], absent keeps the row or mixed cutoff.
    void set_electrostatics(int i, int j, double scale, std::optional<double> cut_coul = std::nullopt);

  private:
    void resolve_coefficients(int count, LJTypeTable& table, std::vector<Tangent>& tangents) const override;
    struct ElectrostaticRow
    {
        double scale = 1;
        std::optional<double> cutoff;
    };
    double scale_;
    std::map<std::pair<int, int>, ElectrostaticRow> rows_;
};
} // namespace ATV::cpu
