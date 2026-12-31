/// @file cpu/finite_element/molpy_exchange.h
/// @brief The mesh of a molpy.Frame ↔ the mesh of a cpu::Frame.
///
/// Both sides use the blocks and columns of mesh.h:
///
/// | Column | molpy dtype | from_molpy | to_molpy |
/// |---|---|---|---|
/// | `nodes.x`, `y`, `z` | f64 | read | |
/// | `nodes.X`, per unknown | f64 | read | written |
/// | `nodes.X_load`, per unknown | f64 | read | |
/// | `nodes.X_held`, per unknown | i32 | read | |
/// | `elements.nodes` | u64, shape (elements, nodes per element) | read | |
/// | `heat_flux.element_row`, `face` | i32 | with temperature if block present | |
/// | `heat_flux.flux` | f64 | with temperature if block present | |
///
/// With contact enabled, also read nodes.contact_candidate (i32) and
/// write the seven kContactResults columns (f64).
/// Supply all columns of each selected block. Omit heat_flux for no faces. Other blocks and columns are not read, so one
/// molpy.Frame can carry the columns of several weak forms.
#pragma once

#include <span>

#include "atomiverse/cpu/finite_element/mesh.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/molpy.hpp"

namespace ATV::cpu::fem
{

/// @brief Read a mesh and the columns of the given unknowns.
/// @param src      The molpy.Frame.
/// @param unknowns Unknowns to read, from `WeakForm::unknowns`.
/// @param contact Read the required contact_candidate mask when true.
/// @return A Frame with the blocks `nodes` and `elements`, plus any selected `heat_flux`.
/// @throws std::exception for a missing block or column, or one of another
///         dtype, naming it.
Frame from_molpy(const molrs::FrameRef& src, std::span<const Unknown> unknowns, bool contact = false);

/// @brief Write the value of the given unknowns back.
/// @param src      The solved Frame.
/// @param dst      The molpy.Frame it was read from.
/// @param unknowns Unknowns to write.
/// @param contact Write contact gaps and reactions when true.
/// @throws std::invalid_argument if dst has another number of nodes.
void to_molpy(const Frame& src, molrs::FrameRef& dst, std::span<const Unknown> unknowns, bool contact = false);

namespace internal
{
/// Read just the reference positions, also for a surface without a volume mesh.
void read_node_positions(const molrs::FrameRef& src, Frame& mesh);

/// Add committed integration point data to a mesh read by from_molpy.
void read_j2_history(const molrs::FrameRef& src, Frame& mesh);
} // namespace internal

} // namespace ATV::cpu::fem
