/// @file cpu/potentials/internal/pb_grid.h
/// @brief Local laws of the molecular finite-volume grid.
#pragma once

#include <array>
#include <cmath>
#include <vector>

namespace ATV::cpu::internal
{
/// Two half edges in series, including the dielectric jump.
inline double pb_edge(double a, double b) { return a == b ? a : 2 / (1 / a + 1 / b); }

/// Integrated ionic response after dividing the cell equation by h.
inline double pb_screening(double outside, double kh, bool accessible) { return accessible ? outside * kh * kh : 0.; }

/// The exterior edge permittivity cancels the solvent permittivity in the field.
/// Distances and charges are in grid and run units respectively.
inline double pb_face(double q, double distance, double kh)
{
    return kh == 0 ? q / distance : q / distance * std::exp(-kh * distance);
}

/// One seven-point row with three positive edge fields and fixed neighbor offsets.
inline double pb_flux(const std::array<std::vector<double>, 3>& edges, const std::vector<double>& u, double diagonal,
                      int i, int row, int plane)
{
    const auto& [x, y, z] = edges;
    const double neighbors = x[i - 1] * u[i - 1] + x[i] * u[i + 1] + y[i - row] * u[i - row] + y[i] * u[i + row] +
                             z[i - plane] * u[i - plane] + z[i] * u[i + plane];
    return diagonal * u[i] - neighbors;
}

/// Cloud-in-cell weights, x fastest. The same deposited grid contracts the reaction potential.
inline std::array<double, 8> pb_weights(double x, double y, double z)
{
    return {(1 - x) * (1 - y) * (1 - z), x * (1 - y) * (1 - z), (1 - x) * y * (1 - z), x * y * (1 - z),
            (1 - x) * (1 - y) * z,       x * (1 - y) * z,       (1 - x) * y * z,       x * y * z};
}
} // namespace ATV::cpu::internal
