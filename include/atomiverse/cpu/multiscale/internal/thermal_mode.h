/// @file cpu/multiscale/internal/thermal_mode.h
/// @brief Thermal velocity of an equal-mass contact patch.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Remove translation, rigid rotation and symmetric strain in the best-fit plane.
/// The gap between the second and third position singular values must exceed
/// 0.1% of the second and 1e-10 times the first for the normal to be resolved.
/// @param positions Contact positions [length] of at least four equal-mass atoms.
/// @param velocities Velocities [length/time] in the same atom order.
/// @return The orthogonal velocity residual [length/time] in input order.
/// @throws std::invalid_argument For invalid data, an unresolved plane or an unresolved residual.
[[nodiscard]] std::vector<Vec3> thermal_mode(std::span<const Vec3> positions, std::span<const Vec3> velocities);

} // namespace ATV::cpu::multiscale::internal
