/// @file cpu/multiscale/internal/moving_crossings.h
/// @brief Vertical projection of linear tracks onto moving triangular and bilinear faces.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Endpoint fields in matching atom and node order, in consistent run units.
struct MovingFrame
{
    std::span<const Vec3> positions, forces; // Per atom. Force is positive into the solid.
    std::span<const double> heat_rates;      // Per atom [energy/time], positive into the solid.
    std::span<const Vec3> nodes;             // Nodal positions [length].
    std::span<const double> temperatures;    // Per node.
};

/// @brief One interval in normalized step time on a single face.
struct MovingSegment
{
    std::size_t atom, owner; // Original atom and face indices.
    double s0, s1;
    bool loaded; // Nonzero force at the exact incoming crossing. False at step start.
};

/// @brief Split tracks at interior changes of projected face, in atom and time order.
/// @param faces Cyclic zero-based node indices of convex triangles and quadrilaterals.
/// @param start Initial fields. Coordinates must have magnitude at most 10000 in run units.
/// @param end Final fields with the same coordinate bound and field sizes.
/// @param prior Optional previous final face per atom, for adjacency checks across a frame boundary.
/// @return Positive-duration segments. Tangencies and frame boundaries do not count as crossings.
/// @throws std::invalid_argument For invalid fields, ill-conditioned faces or ambiguous or unresolved tracks.
[[nodiscard]] std::vector<MovingSegment> moving_crossings(std::span<const std::vector<int>> faces,
                                                          const MovingFrame& start, const MovingFrame& end,
                                                          std::span<const std::size_t> prior = {});

} // namespace ATV::cpu::multiscale::internal
