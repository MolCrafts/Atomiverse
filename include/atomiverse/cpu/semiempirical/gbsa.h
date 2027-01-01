/// @file cpu/semiempirical/gbsa.h
/// @brief Generalized Born and surface energy parameters.
#pragma once

#include <map>

namespace ATV::cpu::semiempirical
{

/// @brief Generalized Born solvent and a solvent-accessible surface for a molecule.
struct GBSA
{
    double dielectric;           ///< Relative permittivity of the solvent.
    std::map<int, double> radii; ///< Intrinsic radii by atomic number [Å].
    double surface_tension;      ///< Surface free energy per unit area [eV/Å²].
    double probe_radius = 1.4;   ///< Solvent probe radius [Å].
    double smoothing = 0.;       ///< Surface half-width [Å]. Zero uses exact spherical patches.
};

} // namespace ATV::cpu::semiempirical
