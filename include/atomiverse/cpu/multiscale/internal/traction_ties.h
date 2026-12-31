/// @file cpu/multiscale/internal/traction_ties.h
/// @brief Fixed spring attachments distributed over a planar triangle patch.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Write one signed row per attachment to the Frame's ties block.
/// The same weights interpolate nodal motion and distribute the opposite force.
/// They reproduce affine fields and can be negative near a boundary.
/// Very small triangle altitudes relative to the diameter, or a distant origin
/// that prevents resolving first moments, can cause rejection.
/// @param frame Complete nonperiodic Frame with tagged atoms and reference nodes, without ties.
/// @param faces One simply connected patch of coplanar P1 triangles in node rows.
/// @param atom Distinct selected atom tags. Unlisted atoms remain free.
/// @param point One reference site per attachment on the patch [length].
/// @param length Positive smoothing length in the same units as the mesh [length].
/// @throws std::invalid_argument For inconsistent inputs, invalid geometry or
/// unresolved weights. Failure leaves the Frame unchanged.
void add_traction_ties(Frame& frame, std::span<const std::vector<int>> faces, std::span<const TagInt> atom,
                       std::span<const Vec3> point, double length);

} // namespace ATV::cpu::multiscale::internal
