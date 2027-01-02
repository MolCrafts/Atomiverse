/// @file src/cpu/semiempirical/dftb2_validation.h
/// @brief Coordinate and derivative checks before DFTB2 evaluation.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{
inline double checked_extent(const Frame& f)
{
    if (f.nlocal() < 1)
        throw std::invalid_argument("DFTB2: empty frame");
    double extent = 0.;
    const std::array coordinates{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    for (const auto& component : coordinates)
    {
        for (int a = 0; a < f.nlocal(); ++a)
        {
            if (!std::isfinite(component[a]))
                throw std::invalid_argument("DFTB2: non-finite coordinate");
            extent = std::max<double>(extent, std::abs(component[a]));
        }
    }
    return extent;
}

inline void require_derivatives(const DFTB2& method, bool forces, bool stress, bool hubbard)
{
    if (method.external_potential() && (forces || stress))
    {
        if (!method.external_potential_gradient())
            throw std::invalid_argument("DFTB2: supply an external potential gradient [eV/Å] for forces or stress");
        if (hubbard && forces)
            throw std::invalid_argument("DFTB2: external potential forces do not support post-SCC u_eff");
    }
    if (!method.point_charges().empty() && hubbard && forces)
        throw std::invalid_argument("DFTB2: point charge forces do not support post-SCC u_eff");
    if (method.onsite_correction() && stress && !method.provides_system_stress())
        throw std::invalid_argument("DFTB2: on-site stress needs boundary=lattice at Gamma");
    if (method.range_separation() && stress)
        throw std::invalid_argument("LC-DFTB does not support stress");
    if (hubbard && stress && !method.provides_system_stress())
        throw std::runtime_error("DFTB2+U: stress needs boundary=lattice");
}
} // namespace ATV::cpu::semiempirical::internal::dftb2
