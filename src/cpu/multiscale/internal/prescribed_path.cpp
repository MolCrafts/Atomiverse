#include "atomiverse/cpu/multiscale/internal/prescribed_path.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

#include "surface_trace.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

using cpu::internal::surface_trace;
using cpu::internal::SurfaceFace;
using cpu::internal::SurfaceRow;
using Weights = std::array<long double, 4>;

void check_frame(const MovingFrame& frame, std::size_t atoms, std::size_t nodes)
{
    if (!atoms || !nodes || atoms > std::numeric_limits<int>::max() || frame.positions.size() != atoms ||
        frame.forces.size() != atoms || frame.heat_rates.size() != atoms || frame.nodes.size() != nodes ||
        frame.temperatures.size() != nodes)
        throw std::invalid_argument("Prescribed paths require matching, nonempty atom and node fields");
    for (auto values : {frame.positions, frame.forces, frame.nodes})
    {
        for (const auto& value : values)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (!std::isfinite(value[d]))
                    throw std::invalid_argument("Prescribed paths require finite coordinates and forces");
            }
        }
    }
    for (auto values : {frame.heat_rates, frame.temperatures})
    {
        for (double value : values)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("Prescribed paths require finite heat rates and temperatures");
        }
    }
}

// Project all corner areas on the initial center normal. Consecutive cyclic
// edges have the same cross product as the outgoing and backward corner edges.
long double check_quality(std::span<const int> face, std::span<const Vec3> start, std::span<const Vec3> end)
{
    std::array<Vec3, 4> first;
    std::array<Vec3, 4> last;
    double scale = 0;
    for (std::size_t i = 0; i < face.size(); ++i)
    {
        const int a = face[i];
        const int b = face[(i + 1) % face.size()];
        first[i] = start[b] - start[a];
        last[i] = end[b] - end[a];
        for (int d = 0; d < 3; ++d)
            scale = std::max({scale, std::abs(first[i][d]), std::abs(last[i][d])});
    }
    if (!(scale > 0 && std::isfinite(scale)))
        throw std::invalid_argument("Invalid prescribed face extent");
    double longest_squared = 0;
    for (std::size_t i = 0; i < face.size(); ++i)
    {
        first[i] = first[i] / scale;
        last[i] = last[i] / scale;
        longest_squared = std::max({longest_squared, first[i].norm_squared(), last[i].norm_squared()});
    }
    Vec3 normal = Vec3::zeros();
    for (std::size_t i = 0; i < face.size(); ++i)
        normal = normal + first[i].cross(first[(i + 1) % face.size()]);
    const double length = normal.norm();
    if (!(length > 0))
        throw std::invalid_argument("Singular initial prescribed face");
    normal = normal / length;
    double minimum = longest_squared;
    const auto check = [&](const Vec3& u, const Vec3& v) {
        const auto area = normal.dot(u.cross(v));
        if (!(area > 1e-10 * longest_squared))
            throw std::invalid_argument("Prescribed face loses projected area during the step");
        minimum = std::min(minimum, area);
    };
    for (std::size_t i = 0; i < face.size(); ++i)
    {
        const auto j = (i + 1) % face.size();
        check(first[i], first[j]);
        check(last[i], last[j]);
        // The projected area is quadratic. Recompute the cross product at
        // its interior minimum to avoid cancellation near a collapse.
        const auto du = last[i] - first[i];
        const auto dv = last[j] - first[j];
        const auto a = normal.dot(du.cross(dv));
        const auto b = normal.dot(du.cross(first[j]) + first[i].cross(dv));
        if (b < 0 && 2 * a + b > 0)
        {
            const auto s = -b / (2 * a);
            check(first[i] + du * s, first[j] + dv * s);
        }
    }
    // The smallest projected area divided by the longest edge bounds the corner altitudes below.
    return static_cast<long double>(scale) * minimum / std::sqrt(longest_squared);
}

bool on_shared_edge(std::span<const int> a, std::span<const int> b, const SurfaceRow& row)
{
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const auto edge = std::minmax(a[i], a[(i + 1) % a.size()]);
        if (!std::ranges::all_of(row, [&](const auto& w) { return w.first == edge.first || w.first == edge.second; }))
            continue;
        for (std::size_t j = 0; j < b.size(); ++j)
        {
            if (edge == std::minmax(b[j], b[(j + 1) % b.size()]))
                return true;
        }
    }
    return false;
}

Weights local_weights(std::span<const int> face, const SurfaceRow& row)
{
    Weights w{};
    for (const auto& [node, value] : row)
    {
        const auto it = std::ranges::find(face, node);
        if (it == face.end())
            throw std::invalid_argument("Point outside its prescribed face");
        w[it - face.begin()] = value;
    }
    return w;
}

double sample_coordinate(long double x)
{
    if (!(std::abs(x) <= std::numeric_limits<double>::max()))
        throw std::invalid_argument("Nonfinite prescribed surface sample");
    return static_cast<double>(x);
}

void check_samples(std::span<const std::vector<int>> faces, const MovingFrame& start, const MovingFrame& end,
                   std::span<const std::size_t> owners, std::span<const MovingMoments> moments, int origin,
                   std::span<const std::size_t> atoms)
{
    std::vector<Vec3> nodes(start.nodes.size());
    std::vector<Vec3> points(atoms.size());
    std::vector<Weights> weights(atoms.size());
    const auto offset = std::sqrt(0.15L);
    for (const auto s : {0.5L - offset, 0.5L, 0.5L + offset})
    {
        // Remove the common translation before rounding the interpolated
        // positions, so the inverse map can still resolve small local steps.
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
            {
                const long double a = static_cast<long double>(start.nodes[i][d]) - start.nodes[origin][d];
                const long double b = static_cast<long double>(end.nodes[i][d]) - end.nodes[origin][d];
                nodes[i][d] = sample_coordinate(std::lerp(a, b, s));
            }
        }
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            const auto& face = faces[owners[atoms[i]]];
            const auto& m = moments[atoms[i]];
            long double sum = 0;
            long double derivative = 0;
            std::array<long double, 3> point{};
            for (std::size_t j = 0; j < face.size(); ++j)
            {
                const auto h = std::lerp(m.begin[j], m.end[j], s) + s * (s - 1) * m.quadratic[j];
                weights[i][j] = h;
                sum += h;
                derivative += m.end[j] - m.begin[j] + (2 * s - 1) * m.quadratic[j];
                for (int d = 0; d < 3; ++d)
                    point[d] += h * nodes[face[j]][d];
            }
            if (!(std::abs(sum - 1) <= SurfaceFace::kTolerance && std::abs(derivative) <= SurfaceFace::kTolerance))
                throw std::invalid_argument("Inconsistent prescribed shape functions");
            for (int d = 0; d < 3; ++d)
                points[i][d] = sample_coordinate(point[d]);
        }
        auto rows = surface_trace(nodes, faces, points);
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            const auto& face = faces[owners[atoms[i]]];
            // Compare the union of global supports, including roundoff on shared edges.
            for (std::size_t j = 0; j < face.size(); ++j)
                rows[i][face[j]] -= static_cast<double>(weights[i][j]);
            for (const auto& [node, error] : rows[i])
            {
                if (!(std::abs(error) <= SurfaceFace::kTolerance))
                    throw std::invalid_argument("Inconsistent surface weights along prescribed path");
            }
        }
    }
}

} // namespace

std::vector<MovingMoments> prescribed_path(std::span<const std::vector<int>> faces, const MovingFrame& start,
                                           const MovingFrame& end, std::span<const std::size_t> owners,
                                           std::span<const std::size_t> prior)
{
    check_frame(start, owners.size(), start.nodes.size());
    check_frame(end, owners.size(), start.nodes.size());
    if (faces.empty() || (!prior.empty() && prior.size() != owners.size()))
        throw std::invalid_argument("Expected prescribed faces and an optional previous face per atom");
    for (auto indices : {owners, prior})
    {
        for (auto index : indices)
        {
            if (index >= faces.size())
                throw std::invalid_argument("Prescribed face index out of range");
        }
    }

    // The endpoint traces validate every face and node index before local access.
    const auto left = surface_trace(start.nodes, faces, start.positions);
    const auto right = surface_trace(end.nodes, faces, end.positions);
    int common = std::numeric_limits<int>::max();
    for (auto owner : owners)
        common = std::min(common, std::ranges::min(faces[owner]));
    std::vector<int> origins;
    origins.reserve(faces.size());
    for (const auto& face : faces)
    {
        const auto altitude = check_quality(face, start.nodes, end.nodes);
        // Reserve four rounding errors for interpolating the mesh and the point.
        // Use a local origin when a distant face would lose that resolution.
        // Each batch still checks the full surface, including unoccupied faces.
        const int local = std::ranges::min(face);
        long double distance = 0;
        for (auto nodes : {start.nodes, end.nodes})
        {
            for (int d = 0; d < 3; ++d)
                distance = std::max(distance, std::abs(static_cast<long double>(nodes[local][d]) - nodes[common][d]));
        }
        const auto roundoff = 4 * std::numeric_limits<double>::epsilon() * distance;
        origins.push_back(roundoff > SurfaceFace::kTolerance * altitude ? local : common);
    }
    std::map<int, std::vector<std::size_t>> batches;
    std::vector<MovingMoments> result;
    result.reserve(owners.size());
    for (std::size_t i = 0; i < owners.size(); ++i)
    {
        const auto& face = faces[owners[i]];
        if (!prior.empty() && prior[i] != owners[i] && !on_shared_edge(faces[prior[i]], face, left[i]))
            throw std::invalid_argument("Prescribed face change requires a point on a shared edge");
        const auto a = local_weights(face, left[i]);
        const auto b = local_weights(face, right[i]);
        // The moment kernel also checks partition of unity and the Q1 product identity.
        result.push_back(polynomial_moments({a.data(), face.size()}, {b.data(), face.size()}));
        batches[origins[owners[i]]].push_back(i);
    }
    for (const auto& [origin, atoms] : batches)
        check_samples(faces, start, end, owners, result, origin, atoms);
    return result;
}

} // namespace ATV::cpu::multiscale::internal
