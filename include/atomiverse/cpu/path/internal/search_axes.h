#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <cstddef>
#include <vector>

namespace ATV::cpu::path::internal
{
/// Columns of the optional `fixed_axes` block: the atom tag, then one flag for each axis.
inline constexpr std::array<ColKey<int>, 4> axis_columns{{{"fixed_axes", "tag", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_x", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_y", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_z", kDynamicFieldId, ColDType::Int}}};
/// Coordinates (3 * row + axis) that neither `atoms.fixed` nor `fixed_axes` freezes.
std::vector<std::size_t> free_axes(const Frame& f);
} // namespace ATV::cpu::path::internal
