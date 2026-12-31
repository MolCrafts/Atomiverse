#include "atomiverse/cpu/multiscale/internal/moving_crossings.h"

#include <algorithm>
#include <cmath>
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

struct Track
{
    Dyadic x, y, dx, dy;

    Track operator-(const Track& v) const { return {x - v.x, y - v.y, dx - v.dx, dy - v.dy}; }
};

Track track(const Vec3& start, const Vec3& end)
{
    const Dyadic x(start.x());
    const Dyadic y(start.y());
    return {x, y, Dyadic(end.x()) - x, Dyadic(end.y()) - y};
}

Polynomial area(const Track& u, const Track& v)
{
    return {u.dx * v.dy - u.dy * v.dx, u.x * v.dy + u.dx * v.y - u.y * v.dx - u.dy * v.x, u.x * v.y - u.y * v.x};
}

Polynomial dot(const Track& u, const Track& v) { return area(u, {-v.y, v.x, -v.dy, v.dx}); }

struct Event
{
    Time time;
    double rounded;
};

using Events = std::map<Dyadic, Event>;
constexpr int grid_bits = 120;
const double tick = std::ldexp(1., -grid_bits);

void insert_event(Events& events, const Time& time, const Polynomial& p, const Polynomial& bounds)
{
    if (time.compare(Dyadic()) <= 0 || time.compare(Dyadic(1)) >= 0 || time.evaluate(bounds) > 0)
        return;

    // Locate the event to one dyadic tick, including near cancellation.
    // The first 53 significant bits determine the lower binary64 neighbour.
    Dyadic lower;
    double rounded = 0;
    double ulp = 0;
    for (int place = 1; place <= grid_bits; ++place)
    {
        const double bit = std::ldexp(1., -place);
        auto candidate = lower + Dyadic(bit);
        const int side = time.compare(candidate);
        if (side < 0)
            continue;
        lower = std::move(candidate);
        if (rounded == 0)
            ulp = std::ldexp(bit, -52);
        if (bit >= ulp)
            rounded += bit;
        if (side == 0)
            break;
    }
    // Round the tick once, including ties to even.
    if (const int side = (lower - Dyadic(rounded) - Dyadic(ulp * 0.5)).sign(); side >= 0 && ulp > 0)
        rounded += side == 0 ? ulp * 0.5 : ulp;
    const auto [it, inserted] = events.try_emplace(lower, time, rounded);
    if (!inserted)
    {
        // A polynomial and the derivative sign identify one root exactly.
        const Polynomial derivative{{}, p.a + p.a, p.b};
        const auto& prior = it->second.time;
        if (prior.evaluate(p) != 0 || prior.evaluate(derivative) != time.evaluate(derivative))
            throw std::invalid_argument("Distinct moving crossings occupy one time tick");
    }
}

void find_events(Events& events, const Polynomial& p, const Track& first, const Track& last)
{
    const auto& [a, b, c] = p;
    // One-sided Bernstein coefficients exclude isolated interior roots.
    const int middle = (c + c + b).sign();
    const int finish = (a + b + c).sign();
    if ((c.sign() >= 0 && middle >= 0 && finish >= 0) || (c.sign() <= 0 && middle <= 0 && finish <= 0))
        return;
    // Supporting-line roots outside the finite edge have positive dot product.
    const auto bounds = dot(first, last);
    if (!a.sign())
    {
        insert_event(events, b.sign() > 0 ? Time{-c, b} : Time{c, -b}, p, bounds);
        return;
    }
    const auto discriminant = b * b - (a + a) * (c + c);
    if (discriminant.sign() < 0)
        return;
    const auto m = a.sign() > 0 ? -b : b;
    const auto d = a.sign() > 0 ? a + a : -(a + a);
    if (discriminant.sign() == 0)
    {
        insert_event(events, {m, d}, p, bounds);
    }
    else
    {
        for (int branch : {-1, 1})
            insert_event(events, {m, d, discriminant, branch}, p, bounds);
    }
}

using Edge = std::pair<int, int>;
using Side = std::pair<Edge, int>;
using Face = std::vector<Side>;
using Paths = std::map<Edge, Polynomial>;

std::vector<Face> mesh(std::span<const std::vector<int>> faces, std::span<const Track> nodes)
{
    std::set<Side> occupied;
    std::vector<Face> result;
    for (const auto& face : faces)
    {
        if (face.size() != 3 && face.size() != 4)
            throw std::invalid_argument("Moving faces need three or four cyclic indices");
        std::vector<Track> edges;
        Dyadic length2;
        for (std::size_t k = 0; k < face.size(); ++k)
        {
            const int i = face[k];
            const int j = face[(k + 1) % face.size()];
            if (i < 0 || j < 0 || static_cast<std::size_t>(i) >= nodes.size() ||
                static_cast<std::size_t>(j) >= nodes.size())
                throw std::invalid_argument("Moving face node index out of range");
            edges.push_back(nodes[j] - nodes[i]);
            const auto [a, b, c] = dot(edges.back(), edges.back());
            length2 = std::max(std::max(length2, c), a + b + c);
        }

        // Each signed corner Jacobian is quadratic in step time. Check
        // its interior minimum as well as both endpoints against 1e-10 L^2.
        const int direction = area(edges.back(), edges.front()).c.sign();
        auto& row = result.emplace_back();
        for (std::size_t k = 0; k < face.size(); ++k)
        {
            const auto corner = area(edges[(k + face.size() - 1) % face.size()], edges[k]);
            auto [a, b, c] = direction > 0 ? corner : -corner;
            c = c - Dyadic(1e-10) * length2;
            if (c.sign() <= 0 || (a + b + c).sign() <= 0 ||
                (b.sign() < 0 && (a + a + b).sign() > 0 && ((a + a) * (c + c) - b * b).sign() <= 0))
                throw std::invalid_argument("Singular, folded or ill-conditioned moving face");
            const int i = face[k];
            const int j = face[(k + 1) % face.size()];
            const Side side{std::minmax(i, j), i < j ? direction : -direction};
            if (!occupied.insert(side).second)
                throw std::invalid_argument("Repeated face, overlapping neighbours or nonmanifold edge");
            row.push_back(side);
        }
    }
    return result;
}

bool contains(Edge edge, int i) { return edge.first == i || edge.second == i; }

struct Hit
{
    std::size_t owner;
    std::optional<Edge> support; // Interior, edge (i,j) or vertex (i,i).
};

Hit locate(std::span<const Face> faces, const Paths& paths, const Time& time)
{
    std::optional<Hit> result;
    for (std::size_t i = 0; i < faces.size(); ++i)
    {
        std::optional<Edge> support;
        bool inside = true;
        for (const auto& [edge, direction] : faces[i])
        {
            const int side = direction * time.evaluate(paths.at(edge));
            if (side < 0)
            {
                inside = false;
                break;
            }
            if (!side)
            {
                if (!support)
                {
                    support = edge;
                }
                else
                {
                    const int vertex = contains(edge, support->first) ? support->first : support->second;
                    support = Edge{vertex, vertex};
                }
            }
        }
        if (inside)
        {
            if (!result)
            {
                result = Hit{i, support};
            }
            else if (!support || support != result->support)
            {
                throw std::invalid_argument("Nonunique projection onto moving faces");
            }
        }
    }
    if (!result)
        throw std::invalid_argument("Track leaves the projected moving mesh");
    return *result;
}

bool adjacent(const Face& a, const Face& b, const std::optional<Edge>& support)
{
    if (support)
    {
        for (const auto& [edge, sign] : a)
        {
            if (contains(edge, support->first) && contains(edge, support->second) &&
                std::ranges::find(b, Side{edge, -sign}) != b.end())
                return true;
        }
    }
    return false;
}

bool loaded(const Time& time, const Vec3& start, const Vec3& end)
{
    for (int d = 0; d < 3; ++d)
    {
        const Dyadic initial(start[d]);
        if (time.evaluate({{}, Dyadic(end[d]) - initial, initial}))
            return true;
    }
    return false;
}

void check_frame(const MovingFrame& frame, std::size_t atoms, std::size_t nodes)
{
    if (!atoms || !nodes || frame.positions.size() != atoms || frame.forces.size() != atoms ||
        frame.heat_rates.size() != atoms || frame.nodes.size() != nodes || frame.temperatures.size() != nodes)
        throw std::invalid_argument("Moving projection requires matching, nonempty atom and node fields");
    for (auto values : {frame.positions, frame.nodes})
    {
        for (const auto& value : values)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (!(std::abs(value[d]) <= 1e4))
                    throw std::invalid_argument("Moving coordinates must be finite and at most 10000 in magnitude");
            }
        }
    }
    for (const auto& force : frame.forces)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(force[d]))
                throw std::invalid_argument("Moving projection requires finite forces");
        }
    }
    for (auto values : {frame.heat_rates, frame.temperatures})
    {
        for (double value : values)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("Moving projection requires finite heat rates and temperatures");
        }
    }
}

} // namespace

std::vector<MovingSegment> moving_crossings(std::span<const std::vector<int>> faces, const MovingFrame& start,
                                            const MovingFrame& end, std::span<const std::size_t> prior)
{
    const auto atoms = start.positions.size();
    const auto count = start.nodes.size();
    check_frame(start, atoms, count);
    check_frame(end, atoms, count);
    if (faces.empty() || (!prior.empty() && prior.size() != atoms))
        throw std::invalid_argument("Expected moving faces and an optional previous face per atom");
    std::vector<Track> nodes;
    nodes.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        nodes.push_back(track(start.nodes[i], end.nodes[i]));
    const auto rows = mesh(faces, nodes);
    std::vector<MovingSegment> segments;
    for (std::size_t i = 0; i < atoms; ++i)
    {
        Paths paths;
        Events events;
        const auto point = track(start.positions[i], end.positions[i]);
        for (const auto& row : rows)
        {
            for (const auto& [edge, direction] : row)
            {
                if (paths.contains(edge))
                    continue;
                const auto first = point - nodes[edge.first];
                const auto last = point - nodes[edge.second];
                const auto p = area(nodes[edge.second] - nodes[edge.first], first);
                paths.emplace(edge, p);
                find_events(events, p, first, last);
            }
        }
        events.emplace(Dyadic(1), Event{Time{Dyadic(1)}, 1});
        Time left{};
        auto hit = locate(rows, paths, left);
        std::size_t previous = prior.empty() ? hit.owner : prior[i];
        if (previous >= rows.size())
            throw std::invalid_argument("Previous moving face is out of range");
        Dyadic low;
        double s0 = 0;
        for (const auto& [high, event] : events)
        {
            if (high - low < Dyadic(2 * tick) || !(s0 < event.rounded))
                throw std::invalid_argument("Moving crossings or endpoints are unresolved");
            // Sample strictly between the two exact roots, even when the
            // lower bound is one tick below its root.
            const auto mid = (low + high + Dyadic(tick)) * Dyadic(0.5);
            const auto owner = locate(rows, paths, Time{mid}).owner;
            if (s0 > 0 && previous == owner)
            {
                segments.back().s1 = event.rounded;
            }
            else
            {
                if ((s0 > 0 || !prior.empty()) && previous != owner &&
                    !adjacent(rows[previous], rows[owner], hit.support))
                    throw std::invalid_argument("Change of moving face without a common edge");
                segments.push_back(
                    {i, owner, s0, event.rounded, s0 > 0 && loaded(left, start.forces[i], end.forces[i])});
            }
            left = event.time;
            hit = locate(rows, paths, left);
            previous = owner;
            low = high;
            s0 = event.rounded;
        }
    }
    return segments;
}

} // namespace ATV::cpu::multiscale::internal
