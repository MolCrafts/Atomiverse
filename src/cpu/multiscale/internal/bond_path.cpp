/// @file cpu/multiscale/internal/bond_path.cpp
#include "atomiverse/cpu/multiscale/internal/bond_path.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include "quadratic_time.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

struct Group
{
    Time root;
    std::vector<BondEvent> events;
};

using Schedule = std::map<Dyadic, Group>;

Polynomial squared_distance(const BondDrift& bond)
{
    Polynomial p;
    for (int axis = 0; axis < 3; ++axis)
    {
        const Dyadic x(bond.start[axis]);
        const Dyadic dx = Dyadic(bond.end[axis]) - x;
        p.a = p.a + dx * dx;
        p.b = p.b + (x + x) * dx;
        p.c = p.c + x * x;
    }
    return p;
}

// Locate an interior root on a fixed binary grid. Its exact lower bound
// orders the schedule. Keep the rounding remainder for downstream durations.
Dyadic isolate(const Time& root, BondEvent& event)
{
    constexpr int grid_bits = 128;
    const double tick = std::ldexp(1., -grid_bits);
    if (root.compare(Dyadic(tick)) < 0 || root.compare(Dyadic(1) - Dyadic(tick)) > 0)
        throw std::invalid_argument("BondPath: crossing too close to a segment endpoint");

    Dyadic lower;
    double half_ulp = 0;
    for (int place = 1; place <= grid_bits; ++place)
    {
        const double bit = std::ldexp(1., -place);
        auto candidate = lower + Dyadic(bit);
        const int side = root.compare(candidate);
        if (side < 0)
            continue;
        lower = std::move(candidate);
        if (event.time == 0)
            half_ulp = std::ldexp(bit, -53);
        if (bit > half_ulp)
        {
            event.time += bit;
        }
        else if (bit == half_ulp)
        {
            // A nonzero tail rounds up. At an exact tie use binary64 ties to even.
            const double rounded = event.time + (side == 0 ? bit : 2 * bit);
            event.offset = (event.time - rounded) + bit;
            event.time = rounded;
        }
        else
        {
            event.offset += bit;
        }
        if (side == 0)
            break;
    }
    return lower;
}

void record(Schedule& schedule, const Polynomial& p, const Time& root, BondEvent event)
{
    const int start = root.compare(Dyadic());
    const int end = root.compare(Dyadic(1));
    if (start < 0 || end > 0)
        return;
    if ((!start && event.change < 0) || (!end && event.change > 0))
        event.change = 0;
    Dyadic key;
    if (!end)
    {
        key = Dyadic(1);
        event.time = 1;
    }
    else if (start)
    {
        key = isolate(root, event);
    }

    auto [it, inserted] = schedule.try_emplace(std::move(key), root);
    if (!inserted)
    {
        // Equal grid cells alone cannot establish simultaneity. Check the
        // equation and the derivative sign to select the same quadratic root.
        const auto& prior = it->second.root;
        const Polynomial derivative{{}, p.a + p.a, p.b};
        if (prior.evaluate(p) || prior.evaluate(derivative) != root.evaluate(derivative))
            throw std::invalid_argument("BondPath: distinct radial crossings occupy one time tick");
    }
    it->second.events.push_back(event);
}

void crossings(Schedule& schedule, const BondDrift& bond, std::size_t index, double minimum, double inner,
               double cutoff, double list)
{
    // The distance to the segment's axis-aligned box bounds its minimum.
    // Convexity puts the maximum at an endpoint. Widen for three products
    // and two sums, including an absolute floor for subnormal components.
    double lower = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double x = bond.start[axis];
        const double y = bond.end[axis];
        if (!(std::abs(x) <= 1e4 && std::abs(y) <= 1e4))
            throw std::invalid_argument("BondPath: expected finite displacements bounded by 10000 Angstrom");
        if ((x < 0) == (y < 0))
        {
            const double nearest = std::min(std::abs(x), std::abs(y));
            lower += nearest * nearest;
        }
    }
    const double start = bond.start.norm_squared();
    const double end = bond.end.norm_squared();
    const double upper = std::max(start, end);
    const double margin = 32 * std::numeric_limits<double>::epsilon() * std::max({1., upper, list * list});
    std::optional<Polynomial> distance;
    for (double radius : {minimum, inner, cutoff, list})
    {
        const double squared = radius * radius;
        if (lower > squared + margin || (radius != minimum && upper + margin < squared))
            continue;
        if (!distance)
            distance = squared_distance(bond);
        const auto& [a, b, length] = *distance;
        const auto c = length - Dyadic(radius) * Dyadic(radius);
        const int finish = (a + b + c).sign();
        const auto d = a + a;
        const auto discriminant = b * b - d * (c + c);
        if (radius == minimum)
        {
            // Only a vertex strictly between the endpoints can give a smaller distance.
            if (c.sign() <= 0 || finish <= 0 || (b.sign() < 0 && (d + b).sign() > 0 && discriminant.sign() >= 0))
                throw std::invalid_argument("BondPath: segment reaches the minimum separation");
            continue;
        }
        if ((c.sign() < 0) != (start < squared) || (finish < 0) != (end < squared))
            throw std::invalid_argument("BondPath: rounded endpoint membership disagrees with exact geometry");

        const Polynomial p{a, b, c};
        if (!a.sign())
        {
            if (!c.sign())
                record(schedule, p, {}, {index, radius, 0, 0, 0, CrossingKind::constant});
        }
        else if (!discriminant.sign())
        {
            record(schedule, p, {-b, d}, {index, radius, 0, 0, 0, CrossingKind::tangent});
        }
        else if (discriminant.sign() > 0)
        {
            for (int branch : {-1, 1})
            {
                record(schedule, p, {-b, d, discriminant, branch},
                       {index, radius, 0, 0, -branch, CrossingKind::simple});
            }
        }
    }
}

} // namespace

BondPath::BondPath(int count, std::span<const BondDrift> bonds, double minimum, double inner, double cutoff,
                   double list)
    : sites_(count), inner_(inner), cutoff_(cutoff)
{
    if (count < 2 || count > 4096 ||
        !(0 < minimum && minimum < inner && inner < cutoff && cutoff < list && list <= 1e4))
        throw std::invalid_argument("BondPath: supply 2 to 4096 sites and increasing radii in (0, 10000]");

    Schedule schedule;
    using Pair = std::pair<int, int>;
    std::set<Pair> active;
    Pair previous{-1, -1};
    for (std::size_t k = 0; k < bonds.size(); ++k)
    {
        const auto& bond = bonds[k];
        const Pair pair{bond.i, bond.j};
        if (bond.i < 0 || bond.i >= bond.j || bond.j >= count || pair < previous)
            throw std::invalid_argument("BondPath: supply sorted pairs with 0 <= i < j < site count");
        previous = pair;
        crossings(schedule, bond, k, minimum, inner, cutoff, list);
        if (bond.start.norm_squared() < cutoff * cutoff && !active.insert(pair).second)
            throw std::invalid_argument("BondPath: overlapping initial images of one pair");
    }

    events_.reserve(schedule.size());
    for (auto& [key, group] : schedule)
    {
        auto& row = group.events;
        const auto& first = row.front();
        if (!events_.empty())
        {
            const auto& prior = events_.back();
            if (!((first.time - prior.time) + (first.offset - prior.offset) > 0))
                throw std::invalid_argument("BondPath: distinct events have unresolved durations");
        }

        // The hard intervals are open at the boundary. An image may leave
        // exactly when another image of the same pair enters.
        for (int change : {-1, 1})
        {
            for (const auto& event : row)
            {
                if (event.radius == cutoff && event.change == change)
                {
                    const auto& bond = bonds[event.bond];
                    const Pair pair{bond.i, bond.j};
                    if (change < 0)
                    {
                        active.erase(pair);
                    }
                    else if (!active.insert(pair).second)
                    {
                        throw std::invalid_argument("BondPath: overlapping interaction intervals for one pair");
                    }
                }
            }
        }

        std::ranges::sort(row, {}, [](const auto& event) { return std::pair{event.radius, event.bond}; });
        events_.insert(events_.end(), row.begin(), row.end());
    }
    bonds_.assign(bonds.begin(), bonds.end());
}

} // namespace ATV::cpu::multiscale::internal
