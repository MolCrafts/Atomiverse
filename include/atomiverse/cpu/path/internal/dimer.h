#pragma once

#include "atomiverse/core/path/internal/dimer.h"

namespace ATV::cpu::path::internal
{

// Vectors pack free coordinates in atom order, then xyz order. The stopping
// test uses the residual in force units.
struct DimerRotation : ATV::path::internal::DimerAngles
{
    DimerRotation(std::span<const double> mode, std::span<double> difference, double delta);
};

void rotate_mode(std::span<double> result, std::span<const double> mode, std::span<const double> perpendicular,
                 double angle, double residual);
double reflect_force(std::span<double> force, std::span<const double> mode);

} // namespace ATV::cpu::path::internal
