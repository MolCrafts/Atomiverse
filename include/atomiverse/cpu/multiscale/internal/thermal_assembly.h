/// @file cpu/multiscale/internal/thermal_assembly.h
/// @brief Lumped heat capacity and conduction on a small Hex8 mesh.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief All thermal nodes are free, in input order and run units.
struct ThermalAssembly
{
    std::vector<double> capacities; // Nodal heat capacities [energy/temperature].
    std::vector<double> stiffness;  // Dense row-major conduction matrix [energy/(time temperature)].
};

/// @brief Assemble an insulated solid with uniform thermal properties.
/// Orientation requires positive, resolved Bernstein coefficients of the Jacobian
/// determinant. This conservative check can reject severely twisted valid cells.
/// @param nodes Node positions [length].
/// @param cells Zero-based node indices in LinearHexahedron order.
/// @param volumetric_capacity Heat capacity per volume [energy/(length³ temperature)].
/// @param conductivity Isotropic conductivity [energy/(time length temperature)].
/// @return Lumped capacities and the conduction matrix before time integration.
/// @throws std::invalid_argument For invalid geometry, connectivity, properties or unrepresentable entries.
[[nodiscard]] ThermalAssembly thermal_assembly(std::span<const Vec3> nodes, std::span<const std::array<int, 8>> cells,
                                               double volumetric_capacity, double conductivity);

} // namespace ATV::cpu::multiscale::internal
