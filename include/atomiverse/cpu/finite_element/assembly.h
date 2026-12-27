/// @file cpu/finite_element/assembly.h
/// @brief Sums over the elements of a mesh: stiffness and mass.
#pragma once

#include <functional>
#include <span>
#include <vector>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/sparse_matrix.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::fem {

/// @brief Visit every element of a mesh.
/// @param frame   The mesh (see mesh.h).
/// @param element The element the mesh is made of.
/// @param visit   Called with the element row, its node rows and their
///                positions [m].
/// @throws std::invalid_argument if the mesh has another number of nodes per
///         element, or an element names a node that does not exist.
void for_each_element(const Frame& frame, const Element& element,
                      const std::function<void(int, std::span<const int>,
                                               std::span<const Vec3>)>& visit);

/// @brief The stiffness K of a whole mesh, held unknowns included.
/// @param frame     The mesh.
/// @param element   The element it is made of.
/// @param weak_form The unknowns and the integrand.
/// @return Unknown i of node n is row `n * unknowns + i`.
/// @throws std::invalid_argument for an unusable mesh, naming the element or
///         the node.
SparseMatrix stiffness(const Frame& frame, const Element& element,
                       const WeakForm& weak_form);

/// @brief The mass of each node: the mass of an element is divided in
///        proportion to ∫ N² of its nodes. Unlike row sums, this stays
///        positive at the corners of quadratic elements. Hinton, Rock and
///        Zienkiewicz, Earthq. Eng. Struct. Dyn. 4, 245 (1976).
/// @param frame   The mesh.
/// @param element The element it is made of.
/// @param density Mass per volume [kg/m³], or per length [kg/m] on segments;
///                positive.
/// @return Mass of each node [kg].
/// @throws std::invalid_argument for an unusable mesh or density.
std::vector<double> lumped_mass(const Frame& frame, const Element& element,
                                double density);

} // namespace ATV::cpu::fem
