#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "../mesh_helpers.h"
#include "atomiverse/cpu/finite_element/assembly.h"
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

// Rotate the 2 x 3 x 2 m slab with an orthonormal basis.
ATV::Vec3 tilted(const ATV::Vec3& r)
{
    return (ATV::Vec3{2, 2, 1} * (2 * r.x()) + ATV::Vec3{-2, 1, 2} * (3 * r.y()) + ATV::Vec3{1, -2, 2} * (2 * r.z())) /
           3;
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
            const auto p = tilted(element->nodes()[n]);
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

void check_fourier_slab(Frame& mesh, const Element& element, int count)
{
    // Fourier's law gives T = 300 + q s / 4 K on a tilted 2 x 3 x 2 m slab.
    // Apply K to this exact field, without solving. Free rows must equal
    // the prescribed face loads and the sink must remove 6 q watts.
    const int size = mesh.block("nodes").rows();
    std::vector<double> s(size);
    for (int i = 0; i < size; ++i)
    {
        const ATV::Vec3 r{mesh.span(kNodePosition[0])[i], mesh.span(kNodePosition[1])[i],
                          mesh.span(kNodePosition[2])[i]};
        s[i] = 2 * r.x();
        const auto p = tilted(r);
        for (int d = 0; d < 3; ++d)
            mesh.span(kNodePosition[d])[i] = p[d];
    }

    const auto cells = mesh.span(kElementNodes);
    const auto faces = element.faces();
    prescribe(mesh, count);
    int row = 0;
    for (int e = 0; e < mesh.block("elements").rows(); ++e)
    {
        for (int f = 0; f < static_cast<int>(faces.size()); ++f)
        {
            if (std::ranges::all_of(faces[f], [&](FaceNode node) { return s[cells(e, node.node)] == 2; }))
            {
                ASSERT_LT(row, count);
                mesh.span(kHeatElement)[row] = e;
                mesh.span(kHeatFace)[row++] = f;
            }
        }
    }
    ASSERT_EQ(row, count);

    const auto k = stiffness(mesh, element, Conduction(4));
    for (const double q : {12., -12.})
    {
        for (int i = 0; i < count; ++i)
            mesh.span(kHeatFlux)[i] = q;
        std::vector<double> load(size);
        add_heat_flux(mesh, element, load);
        EXPECT_NEAR(std::accumulate(load.begin(), load.end(), 0.), 6 * q, 1e-12);

        linalg::RealVector temperature = xt::zeros<double>({size});
        for (int i = 0; i < size; ++i)
            temperature(i) = 300 + q * s[i] / 4;
        const auto power = k.multiply(temperature);
        double sink = 0;
        for (int i = 0; i < size; ++i)
        {
            if (s[i] == 0)
            {
                sink -= power(i);
            }
            else
            {
                EXPECT_NEAR(load[i], power(i), 1e-10);
            }
        }
        EXPECT_NEAR(sink, 6 * q, 1e-10);
    }
}

TEST(HeatFlux, AddHeatFluxBalancesFourierSlab)
{
    const LinearTetrahedron tet4;
    const QuadraticTetrahedron tet10;
    const LinearHexahedron hex8;
    const QuadraticHexahedron hex20;
    for (const int n : {1, 4})
    {
        for (const auto* element : std::array<const Element*, 2>{&tet4, &tet10})
        {
            auto mesh = fem_test::cube(*element, {}, n);
            check_fourier_slab(mesh, *element, 2 * n * n);
        }
        const int across = std::min(n, 2);
        for (const auto* element : std::array<const Element*, 2>{&hex8, &hex20})
        {
            Frame mesh;
            add_brick_mesh(mesh, *element, {n, across, across}, {0, 0, 0}, {1, 1, 1});
            check_fourier_slab(mesh, *element, across * across);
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

TEST(HeatFlux, AddHeatFluxAcceptsRoundedMidpointOnRefinedBrick)
{
    Frame mesh;
    const QuadraticHexahedron hex;
    constexpr double h = 1. / 300;
    add_brick_mesh(mesh, hex, {1, 300, 1}, {0, 0, 0}, {h, 1, h});
    prescribe(mesh);
    mesh.span(kHeatElement)[0] = 150;
    mesh.span(kHeatFace)[0] = 1;
    mesh.span(kHeatFlux)[0] = 4;
    std::vector<double> load(mesh.block("nodes").rows());
    // Uniform inward flux on one square supplies q h² watts.
    add_heat_flux(mesh, hex, load);
    EXPECT_NEAR(std::accumulate(load.begin(), load.end(), 0.), 4 * h * h, 1e-12 * 4 * h * h);

    // The exact midpoint of the stored endpoints lies between two doubles.
    // The other nearest value is valid, but one more step moves off the edge midpoint.
    auto& y = mesh.span(kNodePosition[1])[mesh.span(kElementNodes)(150, 9)];
    y = std::nextafter(y, 0.);
    add_heat_flux(mesh, hex, load);
    y = std::nextafter(y, 0.);
    EXPECT_THROW(add_heat_flux(mesh, hex, load), std::invalid_argument);
}

TEST(HeatFlux, AddHeatFluxDetectsDistortionAfterTranslation)
{
    const LinearHexahedron hex;
    // Move the mesh across or along the direction of the distortion.
    for (const auto& [x, y, shift] :
         {std::array{0., 0., 1. / 128}, std::array{0x1p40, 0., 0.01}, std::array{0., 0x1p40, 1. / 128}})
    {
        Frame mesh;
        add_brick_mesh(mesh, hex, {1, 1, 1}, {x, y, 0}, {x + 1, y + 1, 1});
        prescribe(mesh);
        mesh.span(kHeatFace)[0] = 1;
        mesh.span(kHeatFlux)[0] = 4;
        std::array<double, 8> load{};
        add_heat_flux(mesh, hex, load);
        EXPECT_EQ(std::accumulate(load.begin(), load.end(), 0.), 4);
        // A shift of 1/128 m is exact even at y = 2^40. The resulting
        // trapezoid would receive 4 (1 + 1/256) W.
        const int corner = hex.faces()[1][3].node;
        mesh.span(kNodePosition[1])[mesh.span(kElementNodes)(0, corner)] += shift;
        EXPECT_THROW(add_heat_flux(mesh, hex, load), std::invalid_argument);
    }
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
