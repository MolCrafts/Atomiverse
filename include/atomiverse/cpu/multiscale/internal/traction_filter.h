/// @file cpu/multiscale/internal/traction_filter.h
/// @brief Consistent P1 surface loads with prescribed resultant and first moments.
#pragma once

#include <vector>

#include "atomiverse/cpu/multiscale/internal/traction_mesh.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Filter site loads on a small planar patch while preserving affine fields.
/// @param mesh Validated dimensionless geometry from traction_mesh.
/// @return Signed weights [1], one contiguous row per site in local node order.
/// @throws std::invalid_argument For uncovered sites or an unresolved constrained system.
[[nodiscard]] std::vector<double> traction_weights(const TractionMesh& mesh);

} // namespace ATV::cpu::multiscale::internal
