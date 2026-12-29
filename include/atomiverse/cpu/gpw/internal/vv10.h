/// @file cpu/gpw/internal/vv10.h
/// @brief Original VV10 on a periodic orthorhombic mesh.
#pragma once

#include "atomiverse/cpu/gpw/internal/vdw_df.h"

namespace ATV::cpu::gpw::internal
{
/// @brief Original VV10 energy and optional variational potential [Ha].
/// @param grid Fine grid [Bohr].
/// @param rho Total valence density [electrons/Bohr³].
/// @param grad Spectral gradient of the unmasked density [electrons/Bohr⁴].
/// @param potential Include the functional derivative on the entire grid.
NonlocalVdwOnGrid vv10(const UniformGrid& grid, const std::vector<double>& rho,
                       const std::array<std::vector<double>, 3>& grad, bool potential);
} // namespace ATV::cpu::gpw::internal
