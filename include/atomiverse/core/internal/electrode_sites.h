#pragma once

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::internal {

inline void validate_charging_work(const std::vector<int>& types,
                                   const std::vector<double>& potentials) {
    if (types.size() != potentials.size())
        throw std::invalid_argument(
            "ChargingWork: electrode_types and potential_V must have equal "
            "length");
    std::set<int> seen;
    for (int type : types)
        if (!seen.insert(type).second)
            throw std::invalid_argument(
                "ChargingWork: duplicate electrode type "
                + std::to_string(type));
}

// Visit sites in tag order. Prescribed group charges take precedence over
// neutrality and occupy Schur columns in registration order.
template <class MissingTypeError = std::invalid_argument, class Group,
          class Types, class Visit>
void electrode_sites(const std::vector<Group>& groups, const Types& types,
                     const std::vector<int>& order, bool neutral,
                     std::vector<int>& prescribed, Visit visit) {
    prescribed.clear();
    std::vector<int> columns(groups.size(), -1);
    for (int g = 0; g < static_cast<int>(groups.size()); ++g)
        if (groups[g].const_charge) {
            columns[g] = static_cast<int>(prescribed.size());
            prescribed.push_back(g);
        }

    std::vector<bool> matched(groups.size());
    for (int row : order) {
        for (int g = 0; g < static_cast<int>(groups.size()); ++g) {
            if (types[row] != groups[g].type)
                continue;
            matched[g] = true;
            visit(row, g, prescribed.empty() && neutral ? 0 : columns[g]);
            break;
        }
    }
    for (std::size_t g = 0; g < groups.size(); ++g) {
        if (matched[g])
            continue;
        // First match wins. A repeated registration is an argument error.
        for (std::size_t i = 0; i < g; ++i)
            if (groups[i].type == groups[g].type)
                throw std::invalid_argument(
                    "ConstPotBO: duplicate electrode type "
                    + std::to_string(groups[g].type)
                    + ". Please register each type once.");
        throw MissingTypeError(
            "ConstPotBO: no atoms assigned to electrode type "
            + std::to_string(groups[g].type)
            + ". Check Frame type_id and register each type once.");
    }
}
} // namespace ATV::internal
