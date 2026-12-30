/// @file src/cpu/bias/torsion_difference.h
#pragma once

#include <cmath>
#include <stdexcept>
#include <typeinfo>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "compact.h"

namespace ATV::cpu::bias::internal
{
// A subclass can override evaluate() and return an unbounded coordinate.
inline void require_dihedral(const CollectiveVariable& cv)
{
    if (typeid(cv) != typeid(DihedralCV))
        throw std::invalid_argument("Periodic bias requires a built-in DihedralCV");
}

// Both angles are principal, so at most one turn separates them. Subtract
// distances to the cut separately to retain tiny offsets across trans.
// Choose +pi at the antipode. On either smooth branch d(delta)/ds = 1.
inline double torsion_difference(double s, double center)
{
    const double d = s - center;
    if (std::abs(d) == units::pi)
    {
        // At either rounded half turn a positive residual puts the
        // displacement just past the cut. Only an exact tie defaults to +pi.
        Expansion<3> residual;
        residual.add(s);
        residual.add(-center);
        residual.add(-d);
        return residual.leading() > 0 ? -units::pi : units::pi;
    }
    if (d > units::pi)
        return (s - units::pi) - (center + units::pi);
    if (d < -units::pi)
        return (s + units::pi) - (center - units::pi);
    return d;
}
} // namespace ATV::cpu::bias::internal
