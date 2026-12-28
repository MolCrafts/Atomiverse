/// @file respa_schedule.h
/// @brief Python `MD.set_respa(loop, levels)` arguments as an
///        `ATV::md::Respa` schedule, shared by the CPU and CUDA bindings.
#pragma once

#include <algorithm>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/respa.h"

namespace ATV::python
{

/// @param loop The `N - 1` loop factors `n1 ... n(N-1)` of N levels.
/// @param levels Term name (bond, angle, dihedral, improper, pair, kspace)
///        to its level counted from 1 (innermost).
/// @return The checked schedule.
/// @throws std::invalid_argument on an unknown term or a bad level.
inline ATV::md::Respa respa_schedule(std::vector<int> loop, const std::map<std::string, int>& levels)
{
    using T = ATV::md::RespaTerm;
    static const std::pair<const char*, T> kTerms[] = {{"bond", T::bond},         {"angle", T::angle},
                                                       {"dihedral", T::dihedral}, {"improper", T::improper},
                                                       {"pair", T::pair},         {"kspace", T::kspace}};
    ATV::md::Respa schedule(std::move(loop));
    for (const auto& [name, level] : levels)
    {
        const auto* term =
            std::find_if(std::begin(kTerms), std::end(kTerms), [&](const auto& t) { return name == t.first; });
        if (term == std::end(kTerms))
            throw std::invalid_argument("set_respa: unknown term '" + name +
                                        "' (bond, angle, dihedral, improper, pair, kspace)");
        schedule.set_level(term->second, level);
    }
    schedule.check();
    return schedule;
}

} // namespace ATV::python
