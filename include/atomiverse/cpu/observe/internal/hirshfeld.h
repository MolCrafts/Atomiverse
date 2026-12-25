#pragma once

#include "atomiverse/core/quantity.h"
#include "atomiverse/cpu/observe/hirshfeld.h"
#include <array>

namespace ATV::cpu::internal {
// Host preparation for a grid partition. Coordinates and spacings are in bohr.
struct HirshfeldGrid {
    struct Atom {
        double x, y, z, beta, log_norm;
        int nuclear_charge;
    };
    std::vector<Atom> atoms;
    std::array<double, 3> origin, step;
    double volume;
    units::Conversion charge;

    HirshfeldGrid(const Frame& frame, const DensityGrid& grid,
                  std::span<const double> beta);
};
} // namespace ATV::cpu::internal
