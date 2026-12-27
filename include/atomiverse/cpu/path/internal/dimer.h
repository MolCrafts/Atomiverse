#pragma once

#include "atomiverse/core/path/internal/dimer.h"

namespace ATV::cpu::path::internal {

// Cartesian arrays are interleaved (x0,y0,z0,...). The residual is a force,
// not a curvature derivative. Keep it in force units for the stopping test.
struct DimerRotation : ATV::path::internal::DimerAngles {
    DimerRotation(std::span<const double> mode, std::span<double> difference,
                  double delta);
};

void rotate_mode(std::span<double> result, std::span<const double> mode,
                 std::span<const double> perpendicular, double angle,
                 double residual);
double reflect_force(std::span<double> force, std::span<const double> mode);

} // namespace ATV::cpu::path::internal
