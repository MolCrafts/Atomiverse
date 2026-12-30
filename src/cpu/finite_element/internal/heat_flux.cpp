#include "atomiverse/cpu/finite_element/internal/heat_flux.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/finite_element/assembly.h"

namespace ATV::cpu::fem::internal
{
namespace
{

using Corners = std::array<int, 4>;

struct BoundaryLoad
{
    Corners corners;
    int row;
    double power = 0;
};

double affine_area(const Face& face, std::span<const Vec3> reference, std::span<const Vec3> position, bool triangle)
{
    // Any three corners span the triangle or half the parallelogram, even
    // when the table orders the corners by rows instead of around the rim.
    const int a = face[0].node;
    const int b = face[1].node;
    const int c = face[2].node;
    const Vec3 edge = position[b] - position[a];
    const Vec3 other = position[c] - position[a];
    const double area = edge.cross(other).norm() * (triangle ? 0.5 : 1.0);
    if (!(area > 0) || !std::isfinite(area))
        throw std::invalid_argument("heat_flux needs a finite face of positive area");

    // Extend the affine map through the first three corners to every
    // remaining node using its reference barycentric coordinates.
    const Vec3 u = reference[b] - reference[a];
    const Vec3 v = reference[c] - reference[a];
    const Vec3 normal = u.cross(v);
    const Vec3 dual_u = v.cross(normal) / normal.norm_squared();
    const Vec3 dual_v = normal.cross(u) / normal.norm_squared();
    // Measure distortion on the local edges, independent of the origin.
    Vec3 tolerance;
    for (int d = 0; d < 3; ++d)
        tolerance[d] = 64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(edge[d]), std::abs(other[d]));
    for (std::size_t i = 3; i < face.size(); ++i)
    {
        const int node = face[i].node;
        const Vec3 offset = reference[node] - reference[a];
        const Vec3 expected = edge * offset.dot(dual_u) + other * offset.dot(dual_v);
        const Vec3 error = position[node] - position[a] - expected;
        for (int d = 0; d < 3; ++d)
        {
            if (std::isfinite(error[d]) && std::abs(error[d]) <= tolerance[d])
                continue;
            // A midpoint can fall halfway between two doubles. Accept either
            // nearest value, using the spacing on the side toward the prediction.
            if ((triangle || i > 3) && std::isfinite(error[d]))
            {
                const double x = position[node][d];
                const double toward = std::copysign(std::numeric_limits<double>::max(), -error[d]);
                const double spacing = std::abs(std::nextafter(x, toward) - x);
                if (std::abs(error[d]) <= 0.5 * spacing)
                    continue;
            }
            throw std::invalid_argument(
                "heat_flux needs affine triangles or parallelograms with midside nodes at edge midpoints");
        }
    }
    return area;
}

} // namespace

void add_heat_flux(const Frame& frame, const Element& element, std::span<double> load)
{
    const bool triangle = dynamic_cast<const LinearTetrahedron*>(&element) != nullptr ||
                          dynamic_cast<const QuadraticTetrahedron*>(&element) != nullptr;
    if (!triangle && !dynamic_cast<const LinearHexahedron*>(&element) &&
        !dynamic_cast<const QuadraticHexahedron*>(&element))
        throw std::invalid_argument("heat_flux requires tetrahedra or hexahedra");

    const auto elements = frame.span(kHeatElement);
    const auto faces = frame.span(kHeatFace);
    const auto flux = frame.span(kHeatFlux);
    const int count = frame.block(kHeatFlux.block).rows();
    if (count == 0 || elements.cols() != 1 || faces.cols() != 1 || flux.cols() != 1)
        throw std::invalid_argument("supply one heat_flux.element_row, face and flux per row or omit heat_flux");
    const auto cells = frame.span(kElementNodes);
    if (cells.cols() != static_cast<int>(element.nodes().size()) ||
        load.size() != static_cast<std::size_t>(frame.block("nodes").rows()))
        throw std::invalid_argument("heat_flux needs matching element connectivity and one load per node");
    for (const auto& key : kNodePosition)
    {
        if (frame.span(key).cols() != 1)
            throw std::invalid_argument("heat_flux needs scalar node coordinates");
    }

    // On a conforming mesh corner IDs alone identify a face. Index only
    // requested faces, using O(F) space and one O(E log(F+1)) mesh walk.
    const auto key = [&](int e, const Face& face) {
        Corners corners{cells(e, face[0].node), cells(e, face[1].node), cells(e, face[2].node),
                        triangle ? -1 : cells(e, face[3].node)};
        std::ranges::sort(corners);
        return corners;
    };
    const auto table = element.faces();
    const int cell_count = frame.block("elements").rows();
    std::vector<BoundaryLoad> requested;
    requested.reserve(count);
    for (int i = 0; i < count; ++i)
    {
        if (elements[i] < 0 || elements[i] >= cell_count)
            throw std::invalid_argument("heat_flux.element_row must be a zero-based element row");
        if (faces[i] < 0 || faces[i] >= static_cast<int>(table.size()))
            throw std::invalid_argument("heat_flux.face must index element.faces() starting at zero");
        if (!std::isfinite(flux[i]))
            throw std::invalid_argument("heat_flux.flux must be finite");
        requested.push_back({key(elements[i], table[faces[i]]), i});
    }
    std::ranges::sort(requested, {}, &BoundaryLoad::corners);
    if (std::ranges::adjacent_find(requested, {}, &BoundaryLoad::corners) != requested.end())
        throw std::invalid_argument("remove duplicate faces from heat_flux");

    for_each_element(frame, element, [&](int e, std::span<const int>, std::span<const Vec3> position) {
        for (int f = 0; f < static_cast<int>(table.size()); ++f)
        {
            const auto corners = key(e, table[f]);
            const auto it = std::ranges::lower_bound(requested, corners, {}, &BoundaryLoad::corners);
            if (it == requested.end() || it->corners != corners)
                continue;
            // The requested element and face are guaranteed to be visited.
            // Any other match for these corners makes the face interior.
            if (e != elements[it->row] || f != faces[it->row])
                throw std::invalid_argument("heat_flux requires exterior faces with exactly one incident element");
            it->power = flux[it->row] * affine_area(table[f], element.nodes(), position, triangle);
            if (!std::isfinite(it->power))
                throw std::invalid_argument("heat_flux needs finite power on each face");
        }
    });

    // Integrate in local order, including zero and negative quadratic shares.
    for (const auto& item : requested)
    {
        for (const auto& [node, share] : table[faces[item.row]])
            load[cells(elements[item.row], node)] += item.power * share;
    }
}

} // namespace ATV::cpu::fem::internal
