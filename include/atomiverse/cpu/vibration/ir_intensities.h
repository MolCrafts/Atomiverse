/// @file cpu/vibration/ir_intensities.h
/// @brief Harmonic electric-dipole response of molecular normal modes.
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::vib
{
/// @brief Project a Cartesian atomic polar tensor onto mass-weighted normal modes.
///
/// Both matrices are finite, row-major and use the Frame's atom-major xyz order.
/// The caller supplies orthonormal columns in the same axes as the tensor.
/// @param frame Nonempty molecule with atomic numbers for standard masses [u].
/// @param normal_modes Dimensionless mass-weighted mode columns.
/// @param mode_shape Extents {3N, p}, including p = 0.
/// @param dipole_derivatives Dipole derivative [e], nuclear coordinate by dipole axis.
/// @param derivative_shape Extents {3N, 3}.
/// @return Isotropic integrated intensities [km/mol] in input column order.
[[nodiscard]] std::vector<double> ir_intensities(const Frame& frame, std::span<const double> normal_modes,
                                                 std::array<std::size_t, 2> mode_shape,
                                                 std::span<const double> dipole_derivatives,
                                                 std::array<std::size_t, 2> derivative_shape);
} // namespace ATV::cpu::vib
