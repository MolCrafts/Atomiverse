#pragma once
#include <span>
#include <vector>

namespace ATV::cpu::path::internal
{
using Vector = std::vector<double>;
void track_mode(const Vector& values, Vector& overlap);
void modal_step(const Vector& values, const Vector& gradient, const Vector& mode, double floor, double radius,
                Vector& numerator, Vector& p);
bool saddle(double gradient, double tolerance, double curvature, double threshold, std::span<const double> spectrum);
} // namespace ATV::cpu::path::internal
