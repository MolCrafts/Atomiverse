/// @file cpu/multiscale/internal/thermal_surface.cpp
#include "atomiverse/cpu/multiscale/internal/thermal_surface.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

template <typename T>
auto column(const Frame& frame, const ColKey<T>& key, int width = 1)
{
    try
    {
        const auto values = frame.span(key);
        if (values.cols() != width || frame.block(key.block).unset(key.key))
        {
            throw std::invalid_argument(std::string("supply ") + std::to_string(width) + " values per row of " +
                                        key.block + "." + key.key);
        }
        return values;
    }
    catch (const column_error&)
    {
        throw std::invalid_argument(std::string("supply the thermal mesh column ") + key.block + "." + key.key);
    }
}

void index_top(ThermalSurface& mesh)
{
    const double z = std::ranges::max_element(mesh.nodes, {}, [](const Vec3& p) { return p.z(); })->z();
    for (std::size_t i = 0; i < mesh.nodes.size(); ++i)
    {
        if (mesh.nodes[i].z() == z)
            mesh.top.push_back(static_cast<int>(i));
    }
    std::ranges::sort(mesh.top, {}, [&](int n) { return std::pair{mesh.nodes[n].y(), mesh.nodes[n].x()}; });
    for (int n : mesh.top)
    {
        const auto& p = mesh.nodes[n];
        if (mesh.y_axis.empty() || p.y() != mesh.y_axis.back())
            mesh.y_axis.push_back(p.y());
        if (mesh.y_axis.size() == 1)
            mesh.x_axis.push_back(p.x());
    }
    for (const auto* axis : {&mesh.x_axis, &mesh.y_axis})
    {
        if (axis->size() < 2)
            throw std::invalid_argument("supply a rectangular top with at least two points per axis");
        for (std::size_t i = 1; i < axis->size(); ++i)
        {
            if (!((*axis)[i] > (*axis)[i - 1]) || !std::isfinite((*axis)[i] - (*axis)[i - 1]))
                throw std::invalid_argument("supply distinct top coordinates with finite spacings");
        }
    }
    const auto nx = mesh.x_axis.size();
    if (mesh.top.size() % nx || mesh.top.size() / nx != mesh.y_axis.size())
        throw std::invalid_argument("supply a complete rectangular top");
    for (std::size_t i = 0; i < mesh.top.size(); ++i)
    {
        const auto& p = mesh.nodes[mesh.top[i]];
        if (p.x() != mesh.x_axis[i % nx] || p.y() != mesh.y_axis[i / nx])
            throw std::invalid_argument("supply exactly one top node at each grid point");
    }
}

void check_faces(const ThermalSurface& mesh)
{
    const auto nx = mesh.x_axis.size();
    std::vector<std::size_t> slot(mesh.nodes.size(), mesh.top.size());
    for (std::size_t i = 0; i < mesh.top.size(); ++i)
        slot[mesh.top[i]] = i;
    std::vector<bool> covered((nx - 1) * (mesh.y_axis.size() - 1));
    const fem::LinearHexahedron hex;
    const auto reference = hex.nodes();
    for (const auto& cell : mesh.cells)
    {
        const auto index = [&](int a) { return slot[cell[a]]; };
        std::array<int, 4> corners{};
        std::size_t count = 0;
        for (int a = 0; a < 8; ++a)
        {
            if (index(a) != mesh.top.size())
            {
                if (count == corners.size())
                    throw std::invalid_argument("too many top nodes in a thermal brick");
                corners[count++] = a;
            }
        }
        if (count == 0)
            continue;
        if (count != corners.size())
            throw std::invalid_argument("supply a full top face for each brick touching the grid");
        std::ranges::sort(corners, {}, index);
        const auto [a, b, c, d] = corners;
        const auto i = index(a);
        if (i % nx == nx - 1 || index(b) != i + 1 || index(c) != i + nx || index(d) != i + nx + 1)
            throw std::invalid_argument("top face must occupy one grid cell");

        // A +x,+y pair must map to two cube edges with the fourth corner
        // across their diagonal. Their cross product points out of the cube.
        const Vec3& p = reference[a];
        const Vec3 u = reference[b] - p;
        const Vec3 v = reference[c] - p;
        if (u.norm_squared() != 1 || v.norm_squared() != 1 || (p + u + v - reference[d]).norm_squared() != 0 ||
            u.cross(v).dot(p - Vec3{0.5, 0.5, 0.5}) <= 0)
            throw std::invalid_argument("supply an outward Hex8 face at the top");
        const auto face = i / nx * (nx - 1) + i % nx;
        if (covered[face])
            throw std::invalid_argument("top grid face belongs to multiple thermal bricks");
        covered[face] = true;
    }
    if (std::ranges::find(covered, false) != covered.end())
        throw std::invalid_argument("missing thermal brick under a top grid face");
}

} // namespace

ThermalSurface thermal_surface(const Frame& frame)
{
    if (frame.blocks.contains(fem::kHeatFlux.block))
        throw std::invalid_argument("omit heat_flux for an insulated mesh");
    const auto& t = fem::Conduction::kUnknowns[0];
    const auto temperature = column(frame, t.value);
    const auto load = column(frame, t.load);
    const auto held = column(frame, t.held);
    const auto x = column(frame, fem::kNodePosition[0]);
    const auto y = column(frame, fem::kNodePosition[1]);
    const auto z = column(frame, fem::kNodePosition[2]);
    const auto cells = column(frame, fem::kElementNodes, 8);
    const int nodes = frame.block("nodes").rows();
    const int elements = frame.block("elements").rows();
    if (nodes < 8 || elements < 1)
        throw std::invalid_argument("supply a nonempty thermal Hex8 mesh");

    ThermalSurface mesh;
    mesh.nodes.reserve(nodes);
    mesh.temperatures.reserve(nodes);
    for (int n = 0; n < nodes; ++n)
    {
        if (!std::isfinite(x[n]) || !std::isfinite(y[n]) || !std::isfinite(z[n]))
            throw std::invalid_argument("supply finite thermal node coordinates");
        if (!(temperature[n] > 0) || !std::isfinite(temperature[n]) || load[n] != 0 || held[n] != 0)
        {
            throw std::invalid_argument(
                "supply positive finite temperatures with zero loads and no thermal constraints");
        }
        mesh.nodes.emplace_back(x[n], y[n], z[n]);
        mesh.temperatures.push_back(temperature[n]);
    }
    mesh.cells.resize(elements);
    for (int e = 0; e < elements; ++e)
    {
        auto& cell = mesh.cells[e];
        for (int a = 0; a < 8; ++a)
        {
            const int row = cells(e, a);
            if (row < 0 || row >= nodes || std::find(cell.begin(), cell.begin() + a, row) != cell.begin() + a)
                throw std::invalid_argument("supply eight distinct thermal node rows per brick");
            cell[a] = row;
        }
    }
    index_top(mesh);
    check_faces(mesh);
    return mesh;
}

} // namespace ATV::cpu::multiscale::internal
