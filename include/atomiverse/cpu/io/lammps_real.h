/// @file cpu/io/lammps_real.h
/// @brief Converters from LAMMPS `units real` coefficients to `units metal`.
///
/// Real units: energy kcal/mol, length Å, angle degree (coeffs). A run
/// takes its parameters in its own LAMMPS style and converts nothing
/// (`Driver::set_units`): coefficients read in real units feed a
/// `units real` run directly. These helpers exist only for a driver that was
/// set to `units metal` (eV, Å) and must take kcal/mol inputs; angles are
/// always radians in the bonded styles.
#pragma once

#include "atomiverse/core/units.h"

namespace ATV
{
namespace cpu
{

/// @brief kcal/mol → eV.
inline constexpr double kKcalPerMolInEv =
    units::convert<units::PhysicalUnits::from_style(units::Style::real).energy(),
                   units::PhysicalUnits::from_style(units::Style::metal).energy()>(1.);

/// @brief Convert energy from kcal/mol to eV.
inline double kcal_per_mol_to_ev(double e_kcal) { return e_kcal * kKcalPerMolInEv; }

/// @brief Convert degrees to radians.
inline double degree_to_rad(double deg) { return deg * ATV::units::kDegreeInRad; }

} // namespace cpu
} // namespace ATV
