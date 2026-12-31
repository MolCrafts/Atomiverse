/// @file cpu/multiscale/internal/moving_transfer.h
/// @brief Impulse, work and heat on moving Tri3 / Quad4 faces.
#pragma once

#include "atomiverse/cpu/multiscale/internal/moving_crossings.h"
#include "atomiverse/cpu/multiscale/internal/sliding_transfer.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Whole-step integrals, mean signed z gaps per atom and ordered intervals of ownership.
struct MovingBalance
{
    SlidingBalance balance;
    std::vector<double> gaps;
    std::vector<MovingSegment> segments;
};

/// @brief Transfer linear atom loads along straight tracks projected vertically onto moving faces.
/// @param faces Cyclic node indices, unchanged across the step.
/// @param start Initial atom and nodal fields in consistent run units.
/// @param end Final fields in the same row order. All positions and fields vary linearly.
/// @param dt Positive step duration [time].
/// @param prior Last face per atom in the previous step, if checking continuity across a frame.
/// @return Integrated loads into the solid, work [energy], thermal dual [energy × temperature],
///         gaps [length] and face intervals. Frame boundaries do not contribute to the event count.
/// @throws std::invalid_argument For invalid frames, unresolved paths or unbalanced integrals.
[[nodiscard]] MovingBalance moving_transfer(std::span<const std::vector<int>> faces, const MovingFrame& start,
                                            const MovingFrame& end, double dt, std::span<const std::size_t> prior = {});

/// @brief Transfer linear loads along a path linear in face coordinates, possibly curved in space.
/// @param faces Cyclic node indices, unchanged across the step.
/// @param start Initial fields with atoms on the surface.
/// @param end Final fields in the same order. Nodes, forces, temperatures and heat rates vary linearly.
/// @param owners One face per atom for the full step. Split steps at changes of face.
/// @param dt Positive step duration [time].
/// @param prior Optional face per atom just before this step, for edge continuity checks.
/// @return Integrated loads into the solid, work [energy] and thermal dual [energy × temperature].
///         Gap quantities and interior event counts are zero.
/// @throws std::invalid_argument For invalid frames, inconsistent paths or unbalanced integrals.
[[nodiscard]] SlidingBalance prescribed_transfer(std::span<const std::vector<int>> faces, const MovingFrame& start,
                                                 const MovingFrame& end, std::span<const std::size_t> owners, double dt,
                                                 std::span<const std::size_t> prior = {});

} // namespace ATV::cpu::multiscale::internal
