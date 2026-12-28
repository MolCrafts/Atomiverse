#pragma once
#include "atomiverse/core/frame_schema.h"
#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::path::internal
{
inline constexpr std::array<ColKey<int>, 4> fixed_axes{{{"fixed_axes", "tag", kDynamicFieldId, ColDType::Int},
                                                        {"fixed_axes", "fixed_x", kDynamicFieldId, ColDType::Int},
                                                        {"fixed_axes", "fixed_y", kDynamicFieldId, ColDType::Int},
                                                        {"fixed_axes", "fixed_z", kDynamicFieldId, ColDType::Int}}};
using Vector = std::vector<double>;
void track_mode(const Vector& values, Vector& overlap);
void modal_step(const Vector& values, const Vector& gradient, const Vector& mode, double floor, double radius,
                Vector& numerator, Vector& p);
bool saddle(double gradient, double tolerance, double curvature, double threshold, std::span<const double> spectrum);
} // namespace ATV::cpu::path::internal
