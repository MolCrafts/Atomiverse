/// @file core/rhf_reflection.h
/// @brief Reflection constraints on isolated RHF nuclear forces.
#pragma once

#include <limits>

#include "atomiverse/core/unit_constants.h"

namespace ATV::scf::internal {

/// Remove roundoff in the normal force on nuclei fixed by a Cartesian
/// reflection. Positions are in Bohr, forces in eV/angstrom. Distinct
/// nuclei are guaranteed by the nuclear repulsion calculation.
template <class Position, class Charge, class Force>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void project_rhf_reflection(int n, int d, Position pos, Charge z,
                                       Force force) {
    if (!n)
        return;
    double lo = pos(0)[d], hi = lo;
    for (int i = 1; i < n; ++i) {
        const double x = pos(i)[d];
        if (x < lo)
            lo = x;
        if (x > hi)
            hi = x;
    }
    const double plane = (lo + hi) * 0.5;
    const int u = (d + 1) % 3, v = (d + 2) % 3;
    for (int i = 0; i < n; ++i) {
        const double x = pos(i)[d];
        if (x == plane)
            continue;
        bool paired = false;
        for (int j = 0; j < n; ++j) {
            const double y = pos(j)[d];
            // Check the inverse too: subtraction can swallow a small offset.
            if (x + y == 2 * plane && 2 * plane - x == y && 2 * plane - y == x
                && z(i) == z(j) && pos(i)[u] == pos(j)[u]
                && pos(i)[v] == pos(j)[v]) {
                paired = true;
                break;
            }
        }
        if (!paired)
            return;
    }
    // Geometry alone does not exclude a symmetry-broken determinant.
    // Preserve resolved normal forces even on an exact mirror plane.
    constexpr double noise = 64 * std::numeric_limits<double>::epsilon()
                             * units::kHartreePerBohrInEvPerAngstrom;
    for (int i = 0; i < n; ++i)
        if (pos(i)[d] == plane && force(i) >= -noise && force(i) <= noise)
            force(i) = 0;
}

} // namespace ATV::scf::internal
