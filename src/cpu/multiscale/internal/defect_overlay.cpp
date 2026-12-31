/// @file cpu/multiscale/internal/defect_overlay.cpp
#include "atomiverse/cpu/multiscale/internal/defect_overlay.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::multiscale::internal
{
namespace
{
using Point = std::array<long double, 2>;
using Face = std::array<int, 3>;
using Triangle = std::array<Point, 3>;
using Bary = std::array<long double, 3>;
constexpr long double kCoverage = 1e-10L;

// The nonzero pattern determines which faces belong to a local lift.
double coefficient(long double value)
{
    if (!(std::abs(value) <= std::numeric_limits<double>::max()) || (value != 0 && static_cast<double>(value) == 0))
        throw std::invalid_argument("unrepresentable defect transfer weight");
    return static_cast<double>(value);
}

// Scale both meshes by the same power of two before taking products. Keep
// the original origins: differences are formed locally at each side.
std::vector<Point> scaled(const DefectMesh& mesh, int exponent)
{
    std::vector<Point> points;
    points.reserve(mesh.points().size());
    for (const auto& [x, y] : mesh.points())
    {
        points.push_back(
            {std::ldexp(static_cast<long double>(x), -exponent), std::ldexp(static_cast<long double>(y), -exponent)});
    }
    return points;
}

// Near cancellation, expand each of the signed doubled
// oriented areas into six products of the original binary coordinates.
// Retain each product's residual and use error-free sums to keep the
// nonoverlapping terms in increasing order of magnitude.
template <std::size_t N>
long double expanded_area(const Point& a, const Point& b, const std::array<Point, N>& s)
{
    std::array<long double, N * 6 * 2> terms{};
    int n = 0;
    const auto add = [&](long double x) {
        int m = 0;
        for (int i = 0; i < n; ++i)
        {
            const long double y = terms[i];
            const long double sum = x + y;
            const long double part = sum - x;
            const long double tail = (x - (sum - part)) + (y - part);
            if (tail != 0)
                terms[m++] = tail;
            x = sum;
        }
        if (x != 0)
            terms[m++] = x;
        n = m;
    };
    const auto product = [&](long double x, long double y) {
        const long double high = x * y;
        add(std::fma(x, y, -high));
        add(high);
    };
    const auto cross = [&](const Point& p, const Point& q) {
        product(p[0], q[1]);
        product(-p[1], q[0]);
    };
    for (const auto& p : s)
    {
        cross(a, b);
        cross(b, p);
        cross(p, a);
    }
    long double result = 0;
    for (int i = 0; i < n; ++i)
        result += terms[i];
    return result;
}

long double side(const Point& a, const Point& b, const Point& p)
{
    const long double u = (b[0] - a[0]) * (p[1] - a[1]);
    const long double v = (b[1] - a[1]) * (p[0] - a[0]);
    if (u == 0 || v == 0 || p == b)
        return u - v;
    // Clipping needs the magnitude as well as the sign of each subarea.
    // Refine if roundoff could consume 1e-13 of an intersection parameter.
    constexpr long double bound = 8 * std::numeric_limits<long double>::epsilon() / 1e-13L;
    if (std::abs(u - v) <= bound * (std::abs(u) + std::abs(v)))
        return expanded_area(a, b, std::array<Point, 1>{p});
    return u - v;
}

std::vector<Point> boundary(const DefectMesh& mesh, std::span<const Point> points)
{
    std::vector<int> next(points.size(), -1);
    int start = -1;
    for (std::size_t f = 0; f < mesh.faces().size(); ++f)
    {
        for (int k = 0; k < 3; ++k)
        {
            if (mesh.neighbors()[f][k] < 0)
            {
                const int i = mesh.faces()[f][k];
                next[i] = mesh.faces()[f][(k + 1) % 3];
                if (start < 0 || points[i] < points[start])
                    start = i;
            }
        }
    }
    std::vector<Point> ring{points[start]};
    for (int i = next[start]; i != start; i = next[i])
        ring.push_back(points[i]);
    ring.push_back(points[start]);
    return ring;
}

// Walk both oriented boundaries from their common lexicographic minimum.
// An unmatched vertex may split the other side but cannot turn or reverse it.
void check_boundary(const std::vector<Point>& a, const std::vector<Point>& b)
{
    Point p = a.front();
    std::size_t i = 1;
    std::size_t j = 1;
    if (p != b.front())
        throw std::invalid_argument("supply defect meshes with the same oriented boundary");
    while (i < a.size() && j < b.size())
    {
        if (a[i] == b[j])
        {
            p = a[i++];
            ++j;
            continue;
        }
        const int axis = std::abs(a[i][0] - p[0]) > std::abs(a[i][1] - p[1]) ? 0 : 1;
        const long double x = a[i][axis] - p[axis];
        const long double y = b[j][axis] - p[axis];
        if (side(p, a[i], b[j]) != 0 || x * y <= 0)
            break;
        p = std::abs(x) < std::abs(y) ? a[i++] : b[j++];
    }
    if (i != a.size() || j != b.size())
        throw std::invalid_argument("supply defect meshes with the same oriented boundary");
}

struct Box
{
    Point lo, hi;

    void extend(const Point& p)
    {
        for (int k = 0; k < 2; ++k)
        {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    }

    [[nodiscard]] bool intersects(const Box& b) const
    {
        return lo[0] <= b.hi[0] && b.lo[0] <= hi[0] && lo[1] <= b.hi[1] && b.lo[1] <= hi[1];
    }
};

struct Cell
{
    int row;
    Box bounds, subtree;
};

// The median stores the box of its entire subtree. All three target
// queries share this index on source faces.
void partition(std::span<Cell> cells)
{
    if (cells.empty())
        return;
    Box box = cells[0].bounds;
    for (const auto& cell : cells)
    {
        box.extend(cell.bounds.lo);
        box.extend(cell.bounds.hi);
    }
    const int axis = box.hi[0] - box.lo[0] > box.hi[1] - box.lo[1] ? 0 : 1;
    const auto center = [axis](const Cell& c) { return c.bounds.lo[axis] + c.bounds.hi[axis]; };
    const auto mid = cells.size() / 2;
    std::ranges::nth_element(cells, cells.subspan(mid).begin(), {}, center);
    cells[mid].subtree = box;
    partition(cells.first(mid));
    partition(cells.subspan(mid + 1));
}

template <class Visit>
void query(std::span<const Cell> cells, const Box& box, const Visit& visit)
{
    const auto mid = cells.size() / 2;
    if (cells.empty() || !cells[mid].subtree.intersects(box))
        return;
    if (cells[mid].bounds.intersects(box))
        visit(cells[mid].row);
    query(cells.first(mid), box, visit);
    query(cells.subspan(mid + 1), box, visit);
}

Triangle triangle(std::span<const Point> points, const Face& f) { return {points[f[0]], points[f[1]], points[f[2]]}; }

Box bounds(const Triangle& t)
{
    Box box{t[0], t[0]};
    box.extend(t[1]);
    box.extend(t[2]);
    return box;
}

long double area(const Triangle& t)
{
    const long double det = side(t[0], t[1], t[2]);
    if (!(det > 0) || !std::isfinite(det))
        throw std::invalid_argument("supply defect triangles with resolved areas");
    return det;
}

Bary subareas(const Triangle& t, const Point& p)
{
    return {side(t[1], t[2], p), side(t[2], t[0], p), side(t[0], t[1], p)};
}

Face key(Face face)
{
    std::ranges::sort(face);
    return face;
}

bool contains_centroid(const Triangle& t, const Triangle& s)
{
    // Test three times the local centroid displacement. Forming the
    // absolute centroid first would lose small offsets after a translation.
    for (int k = 0; k < 3; ++k)
    {
        const Point& a = t[k];
        const Point& b = t[(k + 1) % 3];
        long double sum = 0;
        long double magnitude = 0;
        for (const auto& p : s)
        {
            const long double u = (b[0] - a[0]) * (p[1] - a[1]);
            const long double v = (b[1] - a[1]) * (p[0] - a[0]);
            sum += u - v;
            magnitude += std::abs(u) + std::abs(v);
        }
        const long double bound = 16 * std::numeric_limits<long double>::epsilon() * magnitude;
        if (sum < -bound || (std::abs(sum) <= bound && expanded_area(a, b, s) < 0))
            return false;
    }
    return true;
}

struct Segment
{
    long double begin, end;
    int face;
    Bary weights;
};

void clip_edge(const DefectMesh& mesh, int f, const Triangle& t, const Point& p, const Point& q,
               std::vector<Segment>& parts)
{
    // A supporting line touching only a vertex has no tangential interval.
    // Two independent side intersections can otherwise round to opposite
    // sides of that same vertex and leave a spurious positive interval.
    const Bary offsets{side(p, q, t[0]), side(p, q, t[1]), side(p, q, t[2])};
    if ((std::ranges::min(offsets) >= 0 || std::ranges::max(offsets) <= 0) && std::ranges::count(offsets, 0) < 2)
        return;
    const Bary a = subareas(t, p);
    const Bary b = subareas(t, q);
    Segment part{0, 1, f, {}};
    int enter = -1;
    int leave = -1;
    for (int k = 0; k < 3; ++k)
    {
        if (a[k] == 0 && b[k] == 0)
        {
            // The common tangential trace belongs to just one incident face.
            const int other = mesh.neighbors()[f][(k + 1) % 3];
            if (other >= 0 && other < f)
                return;
        }
        else if (a[k] <= 0 && b[k] <= 0)
        {
            return;
        }
        else
        {
            // The supporting line must meet the finite side opposite k.
            const long double x = offsets[(k + 1) % 3];
            const long double y = offsets[(k + 2) % 3];
            if ((x > 0 && y > 0) || (x < 0 && y < 0))
                continue;
            if (a[k] < 0)
                enter = k;
            if (b[k] < 0)
                leave = k;
        }
    }
    if (enter >= 0)
        part.begin = a[enter] / (a[enter] - b[enter]);
    if (leave >= 0)
        part.end = a[leave] / (a[leave] - b[leave]);

    // For integration, never subtract global cut parameters: two distinct
    // crossings may both round to the same number. With two cuts, the
    // numerator of their difference is det(t) times the signed subarea
    // of the common vertex against pq. Divide out det(t) analytically.
    long double factor{};
    if (enter >= 0 && leave >= 0)
    {
        factor = std::abs(offsets[3 - enter - leave]) / (b[enter] - a[enter]) / (a[leave] - b[leave]);
    }
    else if (enter >= 0)
    {
        factor = b[enter] / (b[enter] - a[enter]) / area(t);
    }
    else
    {
        factor = part.end / area(t);
    }
    for (int i = 0; i < 3; ++i)
        part.weights[i] = factor * offsets[(i + 2) % 3];
    parts.push_back(part);
}

std::vector<DefectWeight> integrate(const DefectMesh& mesh, std::vector<Segment>& parts)
{
    std::ranges::sort(parts, {}, [](const Segment& part) { return std::pair{part.begin, part.end}; });
    std::map<int, long double> weights;
    long double end = 0;
    for (const auto& part : parts)
    {
        if (!(std::abs(part.begin - end) <= 1e-12L))
            throw std::invalid_argument("defect edge has a gap or repeated interval");
        end = part.end;
        const auto& face = mesh.faces()[part.face];
        // Along p + u(q-p), lambda_i d(lambda_j) - lambda_j d(lambda_i)
        // is constant in u: the signed area opposite vertex k divided by det.
        for (int i = 0; i < 3; ++i)
        {
            const long double value = part.weights[i];
            weights[mesh.face_edges()[part.face][i]] += face[i] < face[(i + 1) % 3] ? value : -value;
        }
    }
    if (!(std::abs(end - 1) <= 1e-12L))
        throw std::invalid_argument("supply a fully covered defect edge");
    std::vector<DefectWeight> row;
    for (const auto& [index, value] : weights)
    {
        if (value != 0)
            row.push_back({index, coefficient(value)});
    }
    return row;
}

// Clip the smaller triangle in its own barycentric frame. Only local
// convex combinations enter the polygon, even for strongly graded meshes.
long double overlap(const Triangle& s, const Triangle& t)
{
    const long double source = area(s);
    const long double target = area(t);
    const Triangle& subject = source <= target ? s : t;
    const Triangle& clip = source <= target ? t : s;
    std::array<Bary, 6> poly{};
    std::array<Bary, 6> clipped{};
    for (int i = 0; i < 3; ++i)
        poly[i][i] = 1;
    int n = 3;
    for (int k = 0; k < 3; ++k)
    {
        Bary signs;
        for (int j = 0; j < 3; ++j)
            signs[j] = side(clip[k], clip[(k + 1) % 3], subject[j]);
        if (std::ranges::max(signs) <= 0)
            return 0;
        if (std::ranges::min(signs) >= 0)
            continue;
        const auto distance = [&](const Bary& w) { return w[0] * signs[0] + w[1] * signs[1] + w[2] * signs[2]; };
        int m = 0;
        const auto append = [&]() -> Bary& {
            if (m >= n + 1)
                throw std::invalid_argument("unresolved convex defect intersection");
            return clipped[m++];
        };
        for (int i = 0; i < n; ++i)
        {
            const auto& a = poly[i];
            const auto& b = poly[(i + 1) % n];
            const long double x = distance(a);
            const long double y = distance(b);
            if (x >= 0)
                append() = a;
            if ((x < 0 && y > 0) || (x > 0 && y < 0))
            {
                Bary& cut = append();
                for (int j = 0; j < 3; ++j)
                    cut[j] = (a[j] * y - b[j] * x) / (y - x);
            }
        }
        if (m < 3)
            return 0;
        poly = clipped;
        n = m;
    }
    // Drop the largest coordinate at the anchor so that a tiny corner
    // does not depend on subtracting two nearly unit coordinates.
    const int drop = static_cast<int>(std::ranges::max_element(poly[0]) - poly[0].begin());
    const auto project = [drop](const Bary& p) { return Point{p[(drop + 1) % 3], p[(drop + 2) % 3]}; };
    long double fraction = 0;
    for (int i = 1; i + 1 < n; ++i)
        fraction += side(project(poly[0]), project(poly[i]), project(poly[i + 1]));
    if (!(fraction >= 0) || !std::isfinite(fraction))
        throw std::invalid_argument("unresolved defect triangle intersection");
    return fraction * (std::min(source, target) / source);
}
} // namespace

DefectOverlay::DefectOverlay(const DefectMesh& source, const DefectMesh& target)
    : nodes_(target.points().size()), edges_(target.edges().size()), faces_(source.faces().size()),
      owners_(source.faces().size(), -1)
{
    long double scale = 0;
    for (const auto* mesh : {&source, &target})
    {
        for (const auto& p : mesh->points())
        {
            for (double x : p)
                scale = std::max(scale, std::abs(static_cast<long double>(x)));
        }
    }
    int exponent = 0;
    std::frexp(scale, &exponent);
    const auto a = scaled(source, exponent);
    const auto b = scaled(target, exponent);
    check_boundary(boundary(source, a), boundary(target, b));

    std::vector<Triangle> triangles;
    std::vector<Cell> cells;
    for (std::size_t i = 0; i < source.faces().size(); ++i)
    {
        triangles.push_back(triangle(a, source.faces()[i]));
        cells.push_back({static_cast<int>(i), bounds(triangles.back()), {}});
    }
    partition(cells);

    for (std::size_t i = 0; i < b.size(); ++i)
    {
        int chosen = -1;
        query(cells, {b[i], b[i]}, [&](int f) {
            const auto w = subareas(triangles[f], b[i]);
            if (std::ranges::min(w) < 0 || (chosen >= 0 && key(source.faces()[chosen]) < key(source.faces()[f])))
                return;
            chosen = f;
            auto& row = nodes_[i];
            row.clear();
            for (int k = 0; k < 3; ++k)
            {
                if (w[k] > 0)
                    row.push_back({source.faces()[f][k], coefficient(w[k] / area(triangles[f]))});
            }
            std::ranges::sort(row, {}, &DefectWeight::row);
        });
        if (chosen < 0)
            throw std::invalid_argument("target defect node lies outside source mesh");
    }

    std::vector<Segment> parts;
    for (std::size_t i = 0; i < edges_.size(); ++i)
    {
        const auto [u, v] = target.edges()[i];
        parts.clear();
        Box box{b[u], b[u]};
        box.extend(b[v]);
        query(cells, box, [&](int f) { clip_edge(source, f, triangles[f], b[u], b[v], parts); });
        edges_[i] = integrate(source, parts);
    }

    for (std::size_t i = 0; i < target.faces().size(); ++i)
    {
        const Triangle t = triangle(b, target.faces()[i]);
        long double covered = 0;
        query(cells, bounds(t), [&](int f) {
            const double w = coefficient(overlap(triangles[f], t));
            if (w == 0)
                return;
            covered += w * area(triangles[f]);
            faces_[f].push_back({static_cast<int>(i), w});
            int& owner = owners_[f];
            if (contains_centroid(t, triangles[f]) &&
                (owner < 0 || key(target.faces()[i]) < key(target.faces()[owner])))
                owner = static_cast<int>(i);
        });
        if (!(std::abs(covered / area(t) - 1) <= kCoverage))
            throw std::invalid_argument("incomplete target defect face coverage");
    }
    for (std::size_t f = 0; f < faces_.size(); ++f)
    {
        long double sum = 0;
        for (const auto& entry : faces_[f])
            sum += entry.weight;
        if (owners_[f] < 0 || !(std::abs(sum - 1) <= kCoverage))
            throw std::invalid_argument("incomplete source defect face coverage");
    }
}

} // namespace ATV::cpu::multiscale::internal
