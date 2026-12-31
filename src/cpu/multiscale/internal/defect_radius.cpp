/// @file cpu/multiscale/internal/defect_radius.cpp
#include "atomiverse/cpu/multiscale/internal/defect_radius.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
struct Support
{
    std::vector<int> faces;
    std::vector<double> curl;
};

Support initial_support(const DefectMesh& target, std::span<const DefectWeight> areas, int owner, int sign)
{
    if (areas.empty() || areas.size() > target.faces().size())
        throw std::invalid_argument("defect radius needs one nonempty area column");

    std::unordered_map<int, double> remaining;
    CompensatedSum balance;
    long double coverage = 0;
    for (const auto& [row, weight] : areas)
    {
        if (row < 0 || static_cast<std::size_t>(row) >= target.faces().size() || !(weight > 0 && weight <= 1) ||
            !remaining.emplace(row, weight).second)
            throw std::invalid_argument("defect radius needs unique target rows with positive area fractions");
        coverage += weight;
        if (row != owner)
            balance.add(sign * weight);
    }
    // Match DefectOverlay's coverage tolerance and DefectTransfer's paired
    // residuals. Subtracting the owner's rounded fraction from one loses slivers.
    if (std::abs(coverage - 1) > 1e-10L || !remaining.erase(owner))
        throw std::invalid_argument("defect radius needs unit area and a covered owner");

    Support support{{owner}, {balance.value()}};
    for (std::size_t i = 0; i < support.faces.size(); ++i)
    {
        for (int next : target.neighbors()[support.faces[i]])
        {
            if (const auto it = remaining.find(next); it != remaining.end())
            {
                support.faces.push_back(next);
                support.curl.push_back(-sign * it->second);
                remaining.erase(it);
            }
        }
    }
    if (!remaining.empty())
        throw std::invalid_argument("defect area support must be connected through edges");
    return support;
}

// Round both the subtraction and the square root outwards. Comparing in
// reaction units avoids squaring a subnormal or very large budget.
long double reaction_bound(long double gap, long double toward)
{
    if (gap <= 0)
        return 0;
    return std::nextafter(std::sqrt(std::nextafter(gap, toward)), toward);
}

struct Layer
{
    std::size_t count;
    long double lower, upper;
    bool spans_disk_kernel;
};
} // namespace

DefectRadius defect_radius(const DefectMesh& target, std::span<const DefectWeight> areas, int owner, int sign,
                           double budget)
{
    if ((sign != 1 && sign != -1) || !(budget > 0) || !std::isfinite(budget))
        throw std::invalid_argument("defect radius needs a signed unit charge and a positive finite budget");

    auto [faces, curl] = initial_support(target, areas, owner, sign);
    if (faces.size() == 1)
        return {0, 0, 1, 1, 0, 0, {}};

    // The signed owner balances all other (same-sign) loads. It fixes
    // one scale for every layer, including both open and closed solves.
    const int exponent = std::ilogb(std::abs(curl.front()));
    constexpr auto infinity = std::numeric_limits<long double>::infinity();
    const auto limit = std::ilogb(budget) - exponent >= std::numeric_limits<long double>::max_exponent
                           ? infinity
                           : std::scalbn(static_cast<long double>(budget), -exponent);

    // Each added face turns already encountered sides from cuts into
    // shared edges. No scan of the unselected mesh is needed.
    std::unordered_set<int> seen;
    std::size_t shared = 0;
    std::size_t cuts = 0;
    const auto include = [&](int f) {
        if (f < 0 || !seen.insert(f).second)
            return false;
        for (int g : target.neighbors()[f])
        {
            if (g < 0)
                continue;
            if (seen.contains(g))
            {
                ++shared;
                --cuts;
            }
            else
            {
                ++cuts;
            }
        }
        return true;
    };
    for (int f : faces)
        include(f);

    // The closed curl is a connected incidence matrix, of rank F-1.
    // The disk has 3F-E shared edges. F is bounded by INT_MAX.
    const std::size_t disk_nullity = 2 * target.faces().size() + 1 - target.edges().size();
    std::vector<Layer> layers;
    std::size_t start = 0;
    for (;;)
    {
        const std::size_t probe = layers.size();
        const bool full = faces.size() == target.faces().size();
        auto closed = whitney_patch(target, faces, curl, PatchBoundary::Closed);
        const int shift = closed.cost_exponent - 2 * exponent;
        const auto upper = std::scalbn(closed.upper, shift);
        auto lower = std::scalbn(closed.lower, shift);
        layers.push_back({faces.size(), lower, upper, shared + 1 - faces.size() == disk_nullity});
        int bounds_exponent = closed.cost_exponent;
        if (!full)
        {
            const auto open = whitney_patch(target, faces, curl, PatchBoundary::Open);
            lower = std::scalbn(open.lower, open.cost_exponent - 2 * exponent);
            if (open.cost_exponent != 0)
                bounds_exponent = open.cost_exponent;
        }

        // For the global minimum C, lower <= C <= upper. Prove both
        // U_j - C <= b² and U_(j-1) - C > b², including on plateaus.
        for (std::size_t j = 0; j <= probe; ++j)
        {
            // Zero extension embeds the closed kernel into the disk kernel.
            // Equal dimensions prove U_j = C. With at most one cut at the
            // probe, net zero curl forces zero cut flux, so L_probe = C too.
            const bool exact = layers[j].spans_disk_kernel && cuts <= 1;
            if (!exact && reaction_bound(layers[j].upper - lower, infinity) > limit)
                continue;
            if (j > 0 && reaction_bound(layers[j - 1].lower - upper, 0) <= limit)
                break;

            // Store only counts and bounds across probes. Recover an earlier
            // field from its unchanged prefix without retaining all edge lists.
            const std::size_t count = layers[j].count;
            if (j != probe)
            {
                closed = whitney_patch(target, std::span{faces}.first(count), std::span{curl}.first(count),
                                       PatchBoundary::Closed);
            }
            const int restore = 2 * exponent - bounds_exponent;
            return {j,
                    probe,
                    count,
                    layers.back().count,
                    std::scalbn(lower, restore),
                    std::scalbn(upper, restore),
                    std::move(closed),
                    bounds_exponent};
        }
        if (full)
            throw std::invalid_argument("unresolved minimum defect radius at the requested budget");

        const std::size_t end = faces.size();
        for (std::size_t i = start; i < end; ++i)
        {
            for (int next : target.neighbors()[faces[i]])
            {
                if (include(next))
                    faces.push_back(next);
            }
        }
        start = end;
        curl.resize(faces.size(), 0);
    }
}

} // namespace ATV::cpu::multiscale::internal
