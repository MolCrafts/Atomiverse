/// @file cpu/potentials/internal/pb_grid.h
/// @brief Local laws of the molecular finite-volume grid.
#pragma once

#include <array>
#include <cmath>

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

/// Cloud-in-cell weights, x fastest. The same deposited grid contracts the reaction potential.
inline std::array<double, 8> pb_weights(double x, double y, double z)
{
    return {(1 - x) * (1 - y) * (1 - z), x * (1 - y) * (1 - z), (1 - x) * y * (1 - z), x * y * (1 - z),
            (1 - x) * (1 - y) * z,       x * (1 - y) * z,       (1 - x) * y * z,       x * y * z};
}
} // namespace ATV::cpu::internal
