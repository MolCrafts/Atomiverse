/// @file cpu/multiscale/internal/prescribed_path.h
/// @brief Shape integrals for prescribed paths on moving Tri3 and Quad4 surfaces.
#pragma once

#include "atomiverse/cpu/multiscale/internal/moving_crossings.h"
#include "atomiverse/cpu/multiscale/internal/moving_moments.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Interpolate face coordinates and nodal positions linearly over one step.
/// @param faces Cyclic zero-based node indices, unchanged across the step.
/// @param start Initial fields, with atom positions on the physical surface [length].
/// @param end Final fields in matching row order and consistent run units.
/// @param owners Face index per atom for this entire step.
/// @param prior Optional previous face per atom. A change requires a shared edge at the start.
/// @return Full-step moments in atom order, with weights in each owner's local node order.
/// @throws std::invalid_argument For invalid fields, poor face quality or inconsistent paths.
[[nodiscard]] std::vector<MovingMoments> prescribed_path(std::span<const std::vector<int>> faces,
                                                         const MovingFrame& start, const MovingFrame& end,
                                                         std::span<const std::size_t> owners,
                                                         std::span<const std::size_t> prior = {});

} // namespace ATV::cpu::multiscale::internal
