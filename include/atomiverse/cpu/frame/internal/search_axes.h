#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace ATV::cpu::internal
{
/// Columns of the optional `fixed_axes` block: the atom tag, then one flag for each axis.
inline constexpr std::array<ColKey<int>, 4> axis_columns{{{"fixed_axes", "tag", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_x", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_y", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_z", kDynamicFieldId, ColDType::Int}}};
/// Validated 0/1 flags for local rows. A present mask cannot migrate.
std::optional<Span<const int>> fixed_atoms(const Frame& f, bool migrating);
/// Coordinates (3 * row + axis) that neither `atoms.fixed` nor `fixed_axes` freezes.
std::vector<std::size_t> free_axes(const Frame& f);
} // namespace ATV::cpu::internal
