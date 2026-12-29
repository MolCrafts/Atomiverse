/// @file cpu/finite_element/internal/enhanced_strain.h
/// @brief Internal strain modes of the eight-node brick.
#pragma once

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu::fem::internal
{

/// Visit the eight nodal gradients and three mode gradients together.
/// Return false for a flat or inverted center or integration point.
[[nodiscard]] bool integrate_enhanced(const LinearHexahedron& element, std::span<const Vec3> position,
                                      const std::function<void(std::span<const Vec3>, double)>& visit);

/// Write the condensed 24 by 24 nodal stiffness [N/m] in row-major order.
/// Return false for invalid geometry. Numerical failures name the element row.
[[nodiscard]] bool enhanced_stiffness(const LinearHexahedron& element, const Elasticity& elasticity,
                                      std::span<const Vec3> position, std::span<double> matrix, int row);

} // namespace ATV::cpu::fem::internal
