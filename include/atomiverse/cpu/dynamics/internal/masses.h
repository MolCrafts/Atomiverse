/// @file cpu/dynamics/internal/masses.h
/// @brief The mass check every integrator makes before it divides by one.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::md::internal
{

/// @brief Refuse atoms without a usable mass.
///
/// A mass that was never supplied reads as zero, and a zero mass would leave
/// the atom standing still (or its velocity NaN) without any message. The one
/// legitimate zero belongs to a site that `VirtualSites` places.
/// @param frame Frame whose owned rows are integrated.
/// @param massless_sites Zero-mass sites that a component places
///        (`ctx.runtime.md.n_massless_sites`); 0 for an integrator that
///        divides by every mass.
/// @param who Integrator name, used in the message.
/// @throws std::invalid_argument naming the first offending atom.
inline void require_masses(const Frame& frame, int massless_sites, const std::string& who)
{
    const auto mass = frame.span(kAtom_mass);
    const auto tag = frame.span(kAtom_tag);
    int zero = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (mass[i] > 0 && std::isfinite(mass[i]))
            continue;
        if (mass[i] == 0 && ++zero <= massless_sites)
            continue;
        if (mass[i] == 0 && massless_sites > 0)
        {
            throw std::invalid_argument(who +
                                        ": more atoms have zero mass than VirtualSites has "
                                        "sites (" +
                                        std::to_string(massless_sites) +
                                        "). Set site masses to zero and every other mass to a "
                                        "positive value");
        }
        throw std::invalid_argument(who + ": atom " + std::to_string(tag[i]) +
                                    (frame.block("atoms").unset("mass")
                                         ? " has no mass because the Frame has no 'mass' column"
                                         : " has mass " + std::to_string(mass[i])) +
                                    ". Supply a positive mass for every atom in the run's mass "
                                    "units, e.g. frame[\"atoms\"].insert(\"mass\", masses), or "
                                    "frame.span(kAtom_mass) in C++. Only a site registered with "
                                    "VirtualSites has zero mass, under VelocityVerlet or NVELimit");
    }
}

} // namespace ATV::cpu::md::internal
