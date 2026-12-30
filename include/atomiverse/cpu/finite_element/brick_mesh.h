/// @file cpu/finite_element/brick_mesh.h
/// @brief Structured hexahedral meshes on a Frame.
#pragma once

#include <array>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/mesh.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::fem
{

/// @brief Add a uniform axis-aligned brick mesh with shared corners and, for
///        quadratic elements, shared edge midpoints. Connectivity follows
///        Element::nodes(). Supply the unknowns, loads and constraints separately.
/// @param frame Destination without a `nodes` or `elements` block. Other data are preserved.
/// @param element LinearHexahedron (either strain) or QuadraticHexahedron.
/// @param counts Positive numbers of cells along x, y and z.
/// @param lower Minimum x, y and z [m].
/// @param upper Maximum x, y and z [m].
/// @throws std::invalid_argument for occupied blocks, unsupported elements,
///         invalid counts, nonfinite bounds or coordinates that fail to increase.
/// @throws std::overflow_error if the mesh exceeds the Frame row range.
void add_brick_mesh(Frame& frame, const Element& element, std::array<int, 3> counts, std::array<double, 3> lower,
                    std::array<double, 3> upper);

} // namespace ATV::cpu::fem
