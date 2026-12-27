/// @file core/rhf_reflection.h
/// @brief Reflection constraints on isolated RHF forces and moments.
#pragma once

#include <limits>

#include "atomiverse/core/unit_constants.h"

namespace ATV::scf::internal {

/// Test for an exact species-preserving Cartesian mirror plane.
template <class Position, class Charge>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline bool has_rhf_reflection(int n, int d, Position pos, Charge z,
                                   double& plane) {
    if (!n)
        return false;
    double lo = pos(0)[d], hi = lo;
    for (int i = 1; i < n; ++i) {
        const double x = pos(i)[d];
        if (x < lo)
            lo = x;
        if (x > hi)
            hi = x;
    }
    plane = (lo + hi) * 0.5;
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
            return false;
    }
    return true;
}

/// Odd Cartesian moments vanish about the nuclear charge centre.
/// Keep resolved signals from symmetry-broken determinants.
template <class Position, class Charge, class Dipole, class Quadrupole>
inline void project_rhf_moments(int n, Position pos, Charge z, Dipole& mu,
                                Quadrupole& q) {
    constexpr double noise = 64 * std::numeric_limits<double>::epsilon();
    constexpr int mixed[3][2] = {{1, 2}, {1, 4}, {2, 4}};
    for (int d = 0; d < 3; ++d) {
        double plane;
        if (!has_rhf_reflection(n, d, pos, z, plane))
            continue;
        if (mu[d] >= -noise && mu[d] <= noise)
            mu[d] = 0;
        for (int k : mixed[d])
            if (q[k] >= -noise && q[k] <= noise)
                q[k] = 0;
    }
}

/// Remove roundoff in the normal force on nuclei fixed by a Cartesian
/// reflection. Positions are in Bohr, forces in eV/angstrom. Distinct
/// nuclei are guaranteed by the nuclear repulsion calculation.
template <class Position, class Charge, class Force>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void project_rhf_reflection(int n, int d, Position pos, Charge z,
                                       Force force) {
    double plane;
    if (!has_rhf_reflection(n, d, pos, z, plane))
        return;
    // Geometry alone does not exclude a symmetry-broken determinant.
    // Preserve resolved normal forces even on an exact mirror plane.
    constexpr double noise = 64 * std::numeric_limits<double>::epsilon()
                             * units::kHartreePerBohrInEvPerAngstrom;
    for (int i = 0; i < n; ++i)
        if (pos(i)[d] == plane && force(i) >= -noise && force(i) <= noise)
            force(i) = 0;
}

} // namespace ATV::scf::internal
