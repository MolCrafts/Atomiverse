#pragma once

#include "atomiverse/cpu/observe/density.h"
#include <span>
#include <vector>

namespace ATV::cpu {
class Frame;
}

namespace ATV::cuda {
/// @brief Partition a sampled molecular density with neutral Gaussian proatoms in FP64.
/// @param frame Complete local molecule with atomic numbers and positions in
/// Frame units (angstroms if unannotated).
/// @param grid Spin-summed nonnegative density in e/bohr³, z fastest on a
/// half-open Cartesian grid with origin and lengths in angstroms.
/// @param beta Positive Gaussian exponents in bohr⁻² indexed by atomic number.
/// @return Net charges in local Frame order and charge units (e if unannotated).
std::vector<double> hirshfeld_charge(const cpu::Frame& frame,
                                     const cpu::DensityGrid& grid,
                                     std::span<const double> beta);
} // namespace ATV::cuda
