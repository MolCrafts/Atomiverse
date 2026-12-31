/// @file cpu/multiscale/internal/thermal_surface.h
/// @brief Rectangular contact grid on the top of an insulated brick mesh.
#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::multiscale::internal
{

struct ThermalSurface
{
    std::vector<Vec3> nodes;               ///< Reference positions [length] in Frame order.
    std::vector<std::array<int, 8>> cells; ///< Hex8 connectivity in Frame order.
    std::vector<double> x_axis, y_axis;    ///< Increasing top grid coordinates [length].
    std::vector<int> top;                  ///< Node rows on the highest z plane, x varying fastest.
    std::vector<double> temperatures;      ///< Positive absolute temperatures in Frame order.
};

/// @brief Read the insulated thermal fields and check the exterior Q1 grid.
/// @param frame Reference mesh with scalar temperature, load and held columns.
/// @return A copy of the mesh, grid and temperatures. ThermalDiffusion checks the volume mesh.
/// @throws std::invalid_argument For invalid fields, thermal boundary data or an incomplete top.
[[nodiscard]] ThermalSurface thermal_surface(const Frame& frame);

} // namespace ATV::cpu::multiscale::internal
