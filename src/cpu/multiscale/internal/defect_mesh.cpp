/// @file cpu/multiscale/internal/defect_mesh.cpp
#include "atomiverse/cpu/multiscale/internal/defect_mesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{
namespace
{
using Point = std::array<double, 2>;
using Edge = std::array<int, 2>;
using Face = std::array<int, 3>;

// Subtract before normalizing. Neither the distance from the origin nor the
// square of a dimensional length should set the resolution of a triangle.
struct Delta
{
    long double x, y;
    [[nodiscard]] long double scale() const { return std::max(std::abs(x), std::abs(y)); }
    [[nodiscard]] long double square() const { return x * x + y * y; }
    [[nodiscard]] long double cross(Delta b) const { return x * b.y - y * b.x; }
    Delta operator/(long double s) const { return {x / s, y / s}; }
};

Delta offset(const Point& p, const Point& origin)
{
    return {static_cast<long double>(p[0]) - origin[0], static_cast<long double>(p[1]) - origin[1]};
}

void check_triangle(const Point& a, const Point& b, const Point& c)
{
    const Delta ab = offset(b, a);
    const Delta ac = offset(c, a);
    const long double scale = std::max(ab.scale(), ac.scale());
    if (!(scale > 0) || !std::isfinite(scale))
        throw std::invalid_argument("supply distinct defect vertices at a finite separation");
    const Delta u = ab / scale;
    const Delta v = ac / scale;
    // Nine times the squared radius about the centroid. Require positive
    // signed area exceeding 1e-10 times the squared radius for every face.
    const long double r2 = std::max({Delta{u.x + v.x, u.y + v.y}.square(), Delta{2 * u.x - v.x, 2 * u.y - v.y}.square(),
                                     Delta{2 * v.x - u.x, 2 * v.y - u.y}.square()});
    if (!(9 * u.cross(v) > 2e-10L * r2))
        throw std::invalid_argument("supply resolved counterclockwise defect triangles");
}

Delta direction(const Point& a, const Point& b)
{
    const Delta d = offset(b, a);
    return d / d.scale();
}

// Treat unresolved angles as contact. Coordinate intervals can still
// separate collinear sides of a straight, subdivided boundary.
constexpr long double kAngle = 32 * std::numeric_limits<double>::epsilon();

bool same_side(const Point& a, const Point& b, const Point& c, const Point& d)
{
    const Delta axis = direction(a, b);
    const long double s = axis.cross(direction(a, c));
    const long double t = axis.cross(direction(a, d));
    return (s > kAngle && t > kAngle) || (s < -kAngle && t < -kAngle);
}

void check_boundary(std::span<const Point> ring)
{
    // Interior edges cancel. Since all face orientations are positive, the
    // winding number of a simple boundary counts exactly one layer inside.
    const auto n = ring.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        const Point& a = ring[i];
        const Point& b = ring[(i + 1) % n];
        const Delta back = direction(b, a);
        const Delta next = direction(b, ring[(i + 2) % n]);
        if (back.x * next.x + back.y * next.y > 0 && std::abs(back.cross(next)) <= kAngle)
            throw std::invalid_argument("defect boundary doubles back");
        for (std::size_t j = i + 2; j < n; ++j)
        {
            if (i == 0 && j == n - 1)
                continue;
            const Point& c = ring[j];
            const Point& d = ring[(j + 1) % n];
            const auto apart = [&](int k) {
                return std::max(a[k], b[k]) < std::min(c[k], d[k]) || std::max(c[k], d[k]) < std::min(a[k], b[k]);
            };
            if (!apart(0) && !apart(1) && !same_side(a, b, c, d) && !same_side(c, d, a, b))
                throw std::invalid_argument("defect boundary crosses or touches itself");
        }
    }
}

void check_connected(std::span<const Face> neighbors)
{
    std::vector<bool> seen(neighbors.size());
    std::vector<int> queue{0};
    seen[0] = true;
    for (std::size_t i = 0; i < queue.size(); ++i)
    {
        for (int f : neighbors[queue[i]])
        {
            if (f >= 0 && !seen[f])
            {
                seen[f] = true;
                queue.push_back(f);
            }
        }
    }
    if (queue.size() != neighbors.size())
        throw std::invalid_argument("supply edge-connected defect faces");
}

struct Vertex
{
    int start = -1;
    int count = 0;
    int next = -1;
};

void check_links(std::span<const Vertex> vertices, std::span<const Face> faces, std::span<const Face> neighbors)
{
    // Start at the outgoing boundary side, or anywhere on an interior
    // cycle. Crossing the incoming side must visit the entire vertex fan.
    for (std::size_t i = 0; i < vertices.size(); ++i)
    {
        const Vertex& v = vertices[i];
        if (v.start < 0)
            throw std::invalid_argument("reference each defect vertex in a face");
        int f = v.start;
        int visited = 0;
        do
        {
            const Face& face = faces[f];
            const int row = static_cast<int>(i);
            const int incoming = face[0] == row ? 2 : (face[1] == row ? 0 : 1);
            f = neighbors[f][incoming];
            ++visited;
        } while (f >= 0 && f != v.start);
        if (visited != v.count || (f < 0) != (v.next >= 0))
            throw std::invalid_argument("supply one connected fan around each defect vertex");
    }
}

struct Side
{
    int face = -1;
    int local = -1;
};
} // namespace

DefectMesh::DefectMesh(std::span<const Point> points, std::span<const Face> faces)
{
    constexpr std::size_t limit = std::numeric_limits<int>::max();
    if (points.empty() || faces.empty() || points.size() > limit || faces.size() > limit ||
        points.size() + faces.size() - 1 > limit)
        throw std::invalid_argument("supply a nonempty defect disk with indexable nodes, faces and edges");
    std::set<Point> unique;
    for (const auto& p : points)
    {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !unique.insert(p).second)
            throw std::invalid_argument("supply finite distinct defect coordinates");
    }

    std::vector<Vertex> vertices(points.size());
    std::map<Edge, std::array<Side, 2>> incidence;
    for (std::size_t f = 0; f < faces.size(); ++f)
    {
        const Face& face = faces[f];
        for (int v : face)
        {
            if (v < 0 || static_cast<std::size_t>(v) >= points.size())
                throw std::invalid_argument("supply defect node rows in range");
            vertices[v].start = static_cast<int>(f);
            ++vertices[v].count;
        }
        check_triangle(points[face[0]], points[face[1]], points[face[2]]);
        for (int k = 0; k < 3; ++k)
        {
            const int a = face[k];
            const int b = face[(k + 1) % 3];
            auto& slots = incidence[{std::min(a, b), std::max(a, b)}];
            Side& side = slots[a < b ? 0 : 1];
            if (side.face >= 0)
                throw std::invalid_argument("defect faces share an edge in the same direction");
            side = {static_cast<int>(f), k};
        }
    }
    if (incidence.size() != points.size() + faces.size() - 1)
        throw std::invalid_argument("supply a defect disk with Euler characteristic one");

    face_edges_.resize(faces.size());
    neighbors_.resize(faces.size());
    edges_.reserve(incidence.size());
    int start = -1;
    std::size_t boundary = 0;
    for (const auto& [edge, slots] : incidence)
    {
        for (int d = 0; d < 2; ++d)
        {
            const Side side = slots[d];
            if (side.face < 0)
                continue;
            face_edges_[side.face][side.local] = static_cast<int>(edges_.size());
            neighbors_[side.face][side.local] = slots[1 - d].face;
            if (slots[1 - d].face < 0)
            {
                start = edge[d];
                auto& vertex = vertices[start];
                if (vertex.next >= 0)
                    throw std::invalid_argument("defect boundary branches at a vertex");
                vertex.start = side.face;
                vertex.next = edge[1 - d];
                ++boundary;
            }
        }
        edges_.push_back(edge);
    }
    check_connected(neighbors_);
    check_links(vertices, faces, neighbors_);
    std::vector<Point> ring;
    int row = start;
    while (row >= 0 && ring.size() < boundary)
    {
        ring.push_back(points[row]);
        row = vertices[row].next;
        if (row == start)
            break;
    }
    if (boundary < 3 || row != start || ring.size() != boundary)
        throw std::invalid_argument("supply one closed exterior defect boundary");
    check_boundary(ring);
    points_.assign(points.begin(), points.end());
    faces_.assign(faces.begin(), faces.end());
    scratch_.resize(edges_.size());
}

void DefectMesh::evaluate(std::span<const double> phase, std::span<DefectSlip> edges, std::span<int> charge)
{
    if (phase.size() != points_.size() || edges.size() != edges_.size() || charge.size() != faces_.size())
        throw std::invalid_argument("supply one phase per node, slip per edge and charge per face");
    for (double u : phase)
    {
        if (!(std::abs(u) < 0x1p29))
            throw std::invalid_argument("supply finite defect phases with magnitude below 2^29 periods");
    }

    for (std::size_t e = 0; e < edges_.size(); ++e)
    {
        const auto [a, b] = edges_[e];
        // Subtract small fractions separately so that independent whole
        // periods cannot round a small elastic difference away.
        const double i = std::round(phase[a]);
        const double j = std::round(phase[b]);
        const double delta = (phase[b] - j) - (phase[a] - i);
        const double jump = std::round(delta);
        const double elastic = delta - jump;
        if (std::abs(elastic) >= 0.5 - 1e-7)
            throw std::invalid_argument("ambiguous half-period defect slip");
        scratch_[e] = {static_cast<std::int64_t>((j - i) + jump), elastic};
    }

    // Each slip is at most 2^30. The three-term sum fits in int64_t and
    // equals the negative elastic circulation, an integer of magnitude < 1.5.
    for (std::size_t f = 0; f < faces_.size(); ++f)
    {
        const Face& face = faces_[f];
        std::int64_t curl = 0;
        for (int k = 0; k < 3; ++k)
        {
            const auto slip = scratch_[face_edges_[f][k]].slip;
            curl += face[k] < face[(k + 1) % 3] ? slip : -slip;
        }
        charge[f] = static_cast<int>(-curl);
    }
    std::ranges::copy(scratch_, edges.begin());
}

} // namespace ATV::cpu::multiscale::internal
