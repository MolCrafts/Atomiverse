/// @file cpu/multiscale/internal/traction_mesh.cpp
#include "atomiverse/cpu/multiscale/internal/traction_mesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::multiscale::internal
{
namespace
{
// Distances are in patch diameters, as for point location on the flattened patch.
constexpr double kTolerance = 1e-12;

double flatten(TractionMesh& mesh)
{
    // Use a diameter and the farthest vertex from its line. The first face
    // alone may be much smaller than the patch, or nearly collinear.
    Vec3 origin;
    Vec3 axis;
    double diameter = 0;
    for (std::size_t i = 0; i < mesh.nodes.size(); ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            const Vec3 d = mesh.nodes[i] - mesh.nodes[j];
            const double distance = std::hypot(d.x(), d.y(), d.z());
            if (distance > diameter)
            {
                diameter = distance;
                origin = mesh.nodes[j];
                axis = d;
            }
        }
    }
    if (!(diameter > 0) || !std::isfinite(diameter))
        throw std::invalid_argument("supply a traction mesh with a finite positive diameter");
    mesh.length /= diameter;
    if (!(mesh.length > 0) || !std::isfinite(mesh.length))
        throw std::invalid_argument("supply a finite positive relative traction length");

    const Vec3 x = (axis / diameter).normalized();
    Vec3 normal = Vec3::zeros();
    for (const auto& p : mesh.nodes)
    {
        const Vec3 candidate = x.cross((p - origin) / diameter);
        if (candidate.norm_squared() > normal.norm_squared())
            normal = candidate;
    }
    if (!(normal.norm() > kTolerance))
        throw std::invalid_argument("supply noncollinear traction nodes");
    const Vec3 y = normal.cross(x).normalized();
    normal = x.cross(y);
    for (auto* positions : {&mesh.nodes, &mesh.points})
    {
        for (auto& p : *positions)
        {
            const Vec3 d = (p - origin) / diameter;
            const double u = x.dot(d);
            const double v = y.dot(d);
            if (!std::isfinite(u) || !std::isfinite(v) || !(std::abs(normal.dot(d)) <= kTolerance))
                throw std::invalid_argument("supply finite coplanar traction nodes and sites");
            p = {u, v, 0};
        }
    }
    return diameter;
}

bool same_side(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d)
{
    const Vec3 edge = b - a;
    const double s = edge.cross(c - a).z();
    const double t = edge.cross(d - a).z();
    const double slack = kTolerance * edge.norm();
    return std::min(s, t) > slack || std::max(s, t) < -slack;
}

void check_boundary(std::span<const Vec3> ring)
{
    const auto n = ring.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        const Vec3& a = ring[i];
        const Vec3& b = ring[(i + 1) % n];
        const Vec3 back = a - b;
        const Vec3 next = ring[(i + 2) % n] - b;
        if (back.dot(next) > 0 && std::abs(back.cross(next).z()) <= kTolerance * std::max(back.norm(), next.norm()))
            throw std::invalid_argument("traction boundary doubles back");
        for (std::size_t j = i + 2; j < n; ++j)
        {
            if (i == 0 && j == n - 1)
                continue;
            const Vec3& c = ring[j];
            const Vec3& d = ring[(j + 1) % n];
            // Disjoint coordinate intervals also separate collinear segments.
            const auto apart = [&](int k) {
                return std::max(a[k], b[k]) + kTolerance < std::min(c[k], d[k]) ||
                       std::max(c[k], d[k]) + kTolerance < std::min(a[k], b[k]);
            };
            if (!apart(0) && !apart(1) && !same_side(a, b, c, d) && !same_side(c, d, a, b))
                throw std::invalid_argument("traction boundary crosses or touches itself");
        }
    }
}

double check_patch(const TractionMesh& mesh)
{
    double altitude = 1;
    // Count each face counterclockwise. Opposite interior edges cancel, so
    // the winding number of the boundary counts triangles covering each
    // region. A single simple loop then gives one layer inside and none outside.
    std::map<std::pair<int, int>, int> edges;
    for (const auto& face : mesh.faces)
    {
        const Vec3 u = mesh.nodes[face[1]] - mesh.nodes[face[0]];
        const Vec3 v = mesh.nodes[face[2]] - mesh.nodes[face[0]];
        const double area = u.cross(v).z();
        // Flattening introduces absolute errors in units of the diameter.
        // P1 weights amplify these by the inverse altitude, even on a tiny
        // well-shaped triangle. Reserve 32 ulps for the change of coordinates.
        constexpr double minimum_height = 32 * std::numeric_limits<double>::epsilon() / 1e-10;
        const double longest = std::max({u.norm(), v.norm(), (u - v).norm()});
        if (!(std::abs(area) > minimum_height * longest))
            throw std::invalid_argument("supply well resolved traction triangles");
        altitude = std::min(altitude, std::abs(area) / longest);
        for (int k = 0; k < 3; ++k)
        {
            const int a = face[k];
            const int b = face[(k + 1) % 3];
            const int direction = (area > 0) == (a < b) ? 1 : -1;
            auto [it, added] = edges.emplace(std::minmax(a, b), direction);
            if (!added)
            {
                if (it->second != -direction)
                    throw std::invalid_argument("traction triangles overlap or share a nonmanifold edge");
                it->second = 0;
            }
        }
    }
    std::map<int, int> next;
    for (const auto& [edge, direction] : edges)
    {
        if (!direction)
            continue;
        auto [a, b] = edge;
        if (direction < 0)
            std::swap(a, b);
        if (!next.emplace(a, b).second)
            throw std::invalid_argument("traction boundary branches at a vertex");
    }
    if (next.empty())
        throw std::invalid_argument("supply a traction patch with an exterior boundary");
    const int start = next.begin()->first;
    int current = start;
    std::vector<Vec3> ring;
    do
    {
        const auto it = next.find(current);
        if (it == next.end())
            throw std::invalid_argument("supply a closed traction boundary");
        ring.push_back(mesh.nodes[current]);
        current = it->second;
        next.erase(it);
    } while (current != start);
    if (!next.empty())
        throw std::invalid_argument("supply a single traction patch without holes");
    check_boundary(ring);
    return altitude;
}
} // namespace

TractionMesh traction_mesh(std::span<const Vec3> nodes, std::span<const std::vector<int>> faces,
                           std::span<const Vec3> points, double length)
{
    if (faces.empty() || points.empty() || points.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("supply traction triangles and a nonempty list of indexable sites");
    std::map<int, int> local;
    for (const auto& face : faces)
    {
        if (face.size() != 3)
            throw std::invalid_argument("supply three rows per traction triangle");
        for (int n : face)
        {
            if (n < 0 || static_cast<std::size_t>(n) >= nodes.size())
                throw std::invalid_argument("supply traction node rows in range");
            local.try_emplace(n);
        }
    }
    if (local.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("too many traction nodes for local indexing");
    TractionMesh mesh;
    for (auto& [row, index] : local)
    {
        index = static_cast<int>(mesh.rows.size());
        mesh.rows.push_back(row);
        mesh.nodes.push_back(nodes[row]);
    }
    mesh.faces.assign(faces.begin(), faces.end());
    for (auto& face : mesh.faces)
    {
        for (int& n : face)
            n = local.at(n);
    }
    mesh.points.assign(points.begin(), points.end());
    mesh.length = length;
    const double diameter = flatten(mesh);
    // Edge location has a tighter tolerance than the filtered moments.
    // When flattening could consume that margin, locate in the original
    // plane. Binary scaling preserves representable collinear coordinates.
    if (check_patch(mesh) <= 32 * std::numeric_limits<double>::epsilon() / kTolerance)
    {
        const int exponent = -std::ilogb(diameter) - 1;
        const auto scaled = [&](Vec3 p) {
            for (int d = 0; d < 3; ++d)
            {
                p[d] = std::scalbn(p[d], exponent);
                if (!std::isfinite(p[d]))
                    throw std::invalid_argument("unresolved traction coordinates");
            }
            return p;
        };
        for (int row : mesh.rows)
            mesh.trace_nodes.push_back(scaled(nodes[row]));
        for (const auto& p : points)
            mesh.trace_points.push_back(scaled(p));
    }
    return mesh;
}
} // namespace ATV::cpu::multiscale::internal
