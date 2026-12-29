/// @file cpu/dynamics/internal/virtual_sites.h
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/constraint_protocol.h"
#include "atomiverse/cpu/frame/frame.h"

#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ATV::cpu::md::internal
{

template <class Sites>
std::unordered_set<TagInt> site_tags(const Sites& sites)
{
    std::unordered_set<TagInt> targets;
    targets.reserve(sites.size());
    for (const auto& s : sites)
    {
        if (!targets.insert(s.site).second)
            throw std::invalid_argument("VirtualSites: duplicate site tag");
    }
    return targets;
}

// Drivers publish degrees of freedom before build resolves the site rows.
template <class Sites>
void tally_site_constraints(const Sites& sites, const Frame& frame, std::vector<BigInt>& by_type)
{
    if (sites.empty())
        return;
    const auto targets = site_tags(sites);
    const auto tags = std::as_const(frame).span(kAtom_tag);
    const auto types = frame.span(kAtom_type);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (targets.contains(tags[i]))
            tally_constraints(by_type, types[i], 3);
    }
}

inline void validate_site_masses(double site, double p0, double p1, double p2)
{
    if (site != 0 || !(p0 > 0 && p1 > 0 && p2 > 0))
    {
        throw std::invalid_argument("VirtualSites: set site masses to zero "
                                    "and parent masses positive");
    }
}

} // namespace ATV::cpu::md::internal
