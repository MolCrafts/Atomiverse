#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include "../mesh_helpers.h"
#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/finite_element/internal/heat_flux.h"

namespace
{
using namespace ATV::cpu;
using namespace ATV::cpu::fem;
using ATV::cpu::fem::internal::add_heat_flux;

void prescribe(Frame& mesh, int count = 1)
{
    auto& block = mesh.blocks.try_emplace("heat_flux", count).first->second;
    block.insert("element_row", {.dtype = kHeatElement.dtype});
    block.insert("face", {.dtype = kHeatFace.dtype});
    block.insert("flux", {.dtype = kHeatFlux.dtype});
}

TEST(HeatFlux, AddHeatFluxIntegratesEveryTiltedFace)
{
    // Fourier slab, sides 2, 3, 2 m. Exact shape function averages follow
    // from <lambda_i^2> = 1/6, <lambda_i lambda_j> = 1/12 on triangles,
    // and <xi^2> = 1/3 on [-1,1] for the serendipity edge function.
    const LinearTetrahedron tet4;
    const QuadraticTetrahedron tet10;
    const LinearHexahedron hex8;
    const QuadraticHexahedron hex20;
    // For the oblique tetrahedral face the area vector is (3,2,3).
    const std::array<double, 4> triangles{std::sqrt(22.0), 3, 2, 3};
    constexpr std::array<double, 6> rectangles{6, 6, 4, 4, 6, 6};
    struct Solid
    {
        const Element* element;
        std::span<const double> areas;
        int corners;
        double corner_flux;
    };
    // For q = 12 W/m² each loaded midside receives 4 A watts.
    const std::array<Solid, 4> solids{
        {{&tet4, triangles, 4, 4}, {&tet10, triangles, 4, 0}, {&hex8, rectangles, 8, 3}, {&hex20, rectangles, 8, -1}}};
    for (const auto& [element, areas, corners, corner_flux] : solids)
    {
        const int size = static_cast<int>(element->nodes().size());
        Frame mesh;
        auto& nodes = mesh.blocks.try_emplace("nodes", size).first->second;
        auto& cells = mesh.blocks.try_emplace("elements", 1).first->second;
        cells.insert("nodes", {.dtype = kElementNodes.dtype, .cols = size});
        for (const auto& axis : kNodePosition)
            nodes.insert(axis.key, {.dtype = axis.dtype});
        for (int n = 0; n < size; ++n)
        {
            const auto& r = element->nodes()[n];
            const auto p = (ATV::Vec3{2, 2, 1} * (2 * r.x()) + ATV::Vec3{-2, 1, 2} * (3 * r.y()) +
                            ATV::Vec3{1, -2, 2} * (2 * r.z())) /
                           3;
            mesh.span(kElementNodes)(0, n) = n;
            for (int d = 0; d < 3; ++d)
                mesh.span(kNodePosition[d])[n] = p[d];
        }
        prescribe(mesh);
        mesh.span(kHeatFlux)[0] = 12;
        for (int f = 0; f < static_cast<int>(areas.size()); ++f)
        {
            mesh.span(kHeatFace)[0] = f;
            std::vector<double> load(size);
            add_heat_flux(mesh, *element, load);
            const double area = areas[f];
            EXPECT_NEAR(std::accumulate(load.begin(), load.end(), 0.0), 12 * area, 1e-12);
            for (int n = 0; n < size; ++n)
            {
                const auto& r = element->nodes()[n];
                const std::array<double, 4> barycentric{1 - r.x() - r.y() - r.z(), r.x(), r.y(), r.z()};
                const bool on = corners == 4 ? barycentric[f] == 0 : r[f / 2] == f % 2;
                const double density = n < corners ? corner_flux : 4;
                const double watts = on ? density * area : 0;
                EXPECT_NEAR(load[n], watts, std::abs(watts) * 1e-12);
            }
        }
    }
}

TEST(HeatFlux, AddHeatFluxSuperposesSignedPowerOnSharedNodes)
{
    Frame mesh;
    const LinearHexahedron hex;
    add_brick_mesh(mesh, hex, {1, 1, 1}, {0, 0, 0}, {2, 3, 2});
    prescribe(mesh, 2);
    mesh.span(kHeatFace)[0] = 1;
    mesh.span(kHeatFace)[1] = 5;
    mesh.span(kHeatFlux)[0] = 12;
    mesh.span(kHeatFlux)[1] = -4;
    std::vector<double> load(8, 1);
    add_heat_flux(mesh, hex, load);
    // Two 6 m² faces contribute +18 and -6 W per corner on top of 1 W.
    for (int n = 0; n < 8; ++n)
    {
        EXPECT_EQ(load[n],
                  1 + (mesh.span(kNodePosition[0])[n] == 2 ? 18 : 0) - (mesh.span(kNodePosition[2])[n] == 2 ? 6 : 0));
    }
}

TEST(HeatFlux, AddHeatFluxRejectsInteriorAndDuplicateFacesEvenAtZeroFlux)
{
    const QuadraticTetrahedron tet;
    auto mesh = fem_test::cube(tet, {}, 1);
    std::vector<double> load(mesh.block("nodes").rows());
    prescribe(mesh);
    // Face 2 of the first Kuhn simplex includes the body diagonal.
    mesh.span(kHeatFace)[0] = 2;
    EXPECT_THROW(add_heat_flux(mesh, tet, load), std::invalid_argument);
    mesh.span(kHeatFace)[0] = 0;
    mesh.block("heat_flux").set_rows(2);
    EXPECT_THROW(add_heat_flux(mesh, tet, load), std::invalid_argument);
}

TEST(HeatFlux, AddHeatFluxRejectsInvalidRecordsAndConnectivity)
{
    const LinearTetrahedron tet;
    auto mesh = fem_test::cube(tet, {}, 1);
    prescribe(mesh);
    std::vector<double> load(8);
    EXPECT_THROW(add_heat_flux(mesh, LinearTriangle{}, load), std::invalid_argument);
    for (const int e : {-1, 6})
    {
        mesh.span(kHeatElement)[0] = e;
        EXPECT_THROW(add_heat_flux(mesh, tet, load), std::invalid_argument);
    }
    mesh.span(kHeatElement)[0] = 0;
    for (const int f : {-1, 4})
    {
        mesh.span(kHeatFace)[0] = f;
        EXPECT_THROW(add_heat_flux(mesh, tet, load), std::invalid_argument);
    }
    mesh.span(kHeatFace)[0] = 0;
    mesh.span(kHeatFlux)[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(add_heat_flux(mesh, tet, load), std::invalid_argument);
    mesh.span(kHeatFlux)[0] = 1;
    mesh.span(kElementNodes)(0, 1) = 8;
    EXPECT_THROW(add_heat_flux(mesh, tet, load), std::invalid_argument);
}

TEST(HeatFlux, AddHeatFluxDetectsTransverseDistortionAfterTranslation)
{
    Frame mesh;
    const LinearHexahedron hex;
    constexpr double x = 0x1p40;
    add_brick_mesh(mesh, hex, {1, 1, 1}, {x, 0, 0}, {x + 1, 1, 1});
    prescribe(mesh);
    mesh.span(kHeatFace)[0] = 1;
    mesh.span(kHeatFlux)[0] = 4;
    std::array<double, 8> load{};
    add_heat_flux(mesh, hex, load);
    // A unit square at x + 1 receives 4 W, independent of the translation.
    EXPECT_EQ(std::accumulate(load.begin(), load.end(), 0.0), 4);
    const int corner = hex.faces()[1][3].node;
    mesh.span(kNodePosition[1])[mesh.span(kElementNodes)(0, corner)] += 0.01;
    EXPECT_THROW(add_heat_flux(mesh, hex, load), std::invalid_argument);
}

TEST(HeatFlux, AddHeatFluxRejectsNonaffineAndDegenerateFaces)
{
    Frame mesh;
    const QuadraticHexahedron hex;
    add_brick_mesh(mesh, hex, {1, 1, 1}, {0, 0, 0}, {2, 3, 2});
    prescribe(mesh);
    std::vector<double> load(20);
    const auto cells = mesh.span(kElementNodes);
    // Local face 0 lies in x = 0. Move a corner or the middle of an edge.
    for (int node : {4, 11})
    {
        mesh.span(kNodePosition[0])[cells(0, node)] = 0.01;
        EXPECT_THROW(add_heat_flux(mesh, hex, load), std::invalid_argument);
        mesh.span(kNodePosition[0])[cells(0, node)] = 0;
    }
    mesh.span(kNodePosition[1])[cells(0, 3)] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(add_heat_flux(mesh, hex, load), std::invalid_argument);
    mesh.span(kNodePosition[1])[cells(0, 3)] = 0;
    EXPECT_THROW(add_heat_flux(mesh, hex, load), std::invalid_argument);
}

} // namespace
