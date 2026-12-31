/// @file cpu/multiscale/internal/traction_mesh.h
/// @brief Dimensionless coordinates for a planar P1 traction mesh.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

struct TractionMesh
{
    std::vector<int> rows;               ///< Original node row for each local node.
    std::vector<Vec3> nodes;             ///< Local reference positions in the xy plane [1].
    std::vector<std::vector<int>> faces; ///< P1 triangles in local rows.
    std::vector<Vec3> points;            ///< Reference sites in the same plane and order [1].
    double length = 0;                   ///< Filter length in the same coordinates [1].
    // Narrow triangles also retain the 3D geometry, scaled by a power of
    // two, to locate sites without rotating an exact edge off its line.
    std::vector<Vec3> trace_nodes{}, trace_points{};
};

/// @brief Flatten one conforming, simply connected patch by a rigid motion and a uniform change of scale.
/// @param nodes Reference positions in Frame order [length].
/// @param faces Selected triangles in Frame node rows.
/// @param points Coplanar reference sites [length]. The surface trace checks coverage.
/// @param length Positive filter length [length].
/// @return The selected rows and the common dimensionless geometry.
/// @throws std::invalid_argument For invalid geometry or an invalid filter length.
[[nodiscard]] TractionMesh traction_mesh(std::span<const Vec3> nodes, std::span<const std::vector<int>> faces,
                                         std::span<const Vec3> points, double length);

} // namespace ATV::cpu::multiscale::internal
