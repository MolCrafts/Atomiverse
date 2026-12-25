/// @file cpu/gpw/internal/periodic_d2.h
/// @brief Geometry-only Quickstep D2 correction.
#pragma once

#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

namespace ATV::cpu::gpw::internal {

/// @brief Sum explicit periodic images, ignoring r <= 0.001 Bohr as in CP2K.
/// @param frame Orthorhombic periodic geometry [Å].
/// @param model D2 with effective pair cutoff [Bohr], twice CP2K R_CUTOFF.
/// @return Energy, forces and virial in atomic units.
pw::internal::DispersionTerm periodic_d2(const Frame& frame,
                                         const ATV::pw::D2& model);

} // namespace ATV::cpu::gpw::internal
