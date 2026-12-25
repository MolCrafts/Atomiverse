#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::internal {

// Visit sites in tag order. Prescribed group charges take precedence over
// neutrality and occupy Schur columns in registration order.
template <class Group, class Types, class Visit>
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
    // First match wins, so a duplicate type also leaves an empty group.
    for (std::size_t g = 0; g < groups.size(); ++g)
        if (!matched[g])
            throw std::invalid_argument(
                "ConstPotBO: duplicate or unmatched electrode type "
                + std::to_string(groups[g].type));
}
} // namespace ATV::internal
