#pragma once

#include <span>

namespace ATV::cpu::path::internal {

// Cartesian arrays are interleaved (x0,y0,z0,...). The residual is a force,
// not a curvature derivative. Keep it in force units for the stopping test.
struct DimerRotation {
    double curvature;
    double residual;
    double derivative;

    DimerRotation(std::span<const double> mode, std::span<double> difference,
                  double delta);
    double trial_angle() const;
    double minimum_angle(double trial, double trial_curvature) const;
    bool at_saddle(double force, double f_tol, double rot_tol) const;
};

void rotate_mode(std::span<double> result, std::span<const double> mode,
                 std::span<const double> perpendicular, double angle,
                 double residual);
double reflect_force(std::span<double> force, std::span<const double> mode);

} // namespace ATV::cpu::path::internal
