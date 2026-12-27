/// @file cpu/multiscale/molpy_exchange.h
/// @brief The solid of a molpy.Frame ↔ the solid of a cpu::Frame.
///
/// Beside the mesh of cpu/finite_element/molpy_exchange.h, for each of x, y
/// and z:
///
/// | Column | molpy dtype | solid_from_molpy | solid_to_molpy |
/// |---|---|---|---|
/// | `nodes.x` | f64 | read | written |
/// | `nodes.ux`, `ux_load`, `ux_held` | f64, f64, i32 | read | `ux` written |
/// | `nodes.vx`, `fx` | f64 | read, or 0 | written |
/// | `ties.atom` | i32 | read | |
/// | `ties.nodes` | u64, shape (ties, nodes per element) | read | |
/// | `ties.weights` | f64, the same shape | read | |
///
/// A direction without `ux` is rigid. Without a block `ties` nothing is tied.
/// Everything is in the units of the run; nothing is converted.
#pragma once

#include <array>
#include <string_view>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/molpy.hpp"

namespace ATV::cpu {

/// @brief The blocks read here, for `from_molpy_for_run` to pass over.
inline constexpr std::array<std::string_view, 3> kSolidBlocks{
    "nodes", "elements", "ties"};

/// @brief Read a solid and its ties.
/// @param src The molpy.Frame.
/// @return A Frame with the blocks `nodes`, `elements` and `ties`, no atoms.
/// @throws std::exception for a missing block or column, or one of another
///         dtype or shape, naming it.
Frame solid_from_molpy(const molrs::FrameRef& src);

/// @brief Write the motion of the solid back.
/// @param src The Frame after the run.
/// @param dst The molpy.Frame the solid was read from.
void solid_to_molpy(const Frame& src, molrs::FrameRef& dst);

} // namespace ATV::cpu
