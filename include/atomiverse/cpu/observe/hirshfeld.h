#pragma once

#include "atomiverse/cpu/observe/density.h"
#include <span>
#include <vector>

namespace ATV::cpu {
class Frame;

/// @brief Noniterative Hirshfeld charges with neutral Gaussian proatoms.
///
/// Each atom contributes Z (beta/pi)^(3/2) exp(-beta r²) to the reference
/// density. Its fraction of that sum partitions the supplied molecular density.
/// No cutoff or electron-count correction is applied.
/// @param frame Complete molecule in local rows, with atomic numbers and
/// positions in Frame units (angstroms if unannotated).
/// @param grid Spin-summed nonnegative density in e/bohr³ on a half-open
/// Cartesian grid with origin and lengths in angstroms, z varying fastest.
/// @param beta Positive finite exponents in bohr⁻² indexed by atomic number
/// (index zero and absent species are unused).
/// @return Net charges in local Frame order and charge units (e if unannotated).
std::vector<double> hirshfeld_charge(const Frame& frame,
                                     const DensityGrid& grid,
                                     std::span<const double> beta);
} // namespace ATV::cpu
