#pragma once
#include "atomiverse/core/frame_schema.h"
#include <array>

namespace ATV::cpu::path::internal
{
inline constexpr std::array<ColKey<int>, 4> axis_columns{{{"fixed_axes", "tag", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_x", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_y", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_z", kDynamicFieldId, ColDType::Int}}};
}
