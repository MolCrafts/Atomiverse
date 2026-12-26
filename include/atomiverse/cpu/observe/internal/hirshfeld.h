#pragma once

#include "atomiverse/core/quantity.h"
#include "atomiverse/cpu/observe/hirshfeld.h"

namespace ATV::cpu::internal {
// Host preparation for a grid partition. Coordinates and spacings are in bohr.
struct HirshfeldGrid {
    struct Atom {
        double x, y, z, beta, log_norm;
        int nuclear_charge;
    };
    std::vector<Atom> atoms;
    struct Geometry {
        double origin[3], step[3], volume;
        int ny, nz;
    } geometry;
    units::Conversion charge;

    HirshfeldGrid(const Frame& frame, const DensityGrid& grid,
                  std::span<const double> beta);
    static void validate_result(bool invalid_density,
                                std::span<const double> charges);
};
} // namespace ATV::cpu::internal
