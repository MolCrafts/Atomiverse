/// @file tests/cpu/multiscale/internal/test_thermal_surface.cpp
/// @brief Face incidence and row maps on a two-layer brick slab.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/multiscale/internal/thermal_surface.h"

namespace
{
using ATV::cpu::Frame;
using ATV::cpu::multiscale::internal::thermal_surface;
namespace fem = ATV::cpu::fem;
constexpr auto kTemperature = fem::Conduction::kUnknowns[0];
constexpr auto kCells = fem::kElementNodes;
constexpr auto kX = fem::kNodePosition[0], kY = fem::kNodePosition[1], kZ = fem::kNodePosition[2];

Frame slab()
{
    Frame frame;
    fem::add_brick_mesh(frame, fem::LinearHexahedron{}, {2, 2, 2}, {-2, -3, -2}, {4, 1, 0});
    auto& nodes = frame.block("nodes");
    nodes.insert(kTemperature.value.key, {.dtype = kTemperature.value.dtype});
    nodes.insert(kTemperature.load.key, {.dtype = kTemperature.load.dtype});
    nodes.insert(kTemperature.held.key, {.dtype = kTemperature.held.dtype});
    const auto temperature = frame.span(kTemperature.value);
    for (int n = 0; n < nodes.rows(); ++n)
        temperature[n] = 200 + n;
    return frame;
}

TEST(ThermalSurface, ThermalSurfaceIndexesTopAcrossMechanicallyFixedAndFreeRows)
{
    auto frame = slab();
    const auto fixed = fem::Elasticity::kUnknowns[2].held;
    frame.block("nodes").insert(fixed.key, {.dtype = fixed.dtype});
    frame.span(fixed)[14] = 1;
    frame.span(kTemperature.value)[14] = 500;
    const auto mesh = thermal_surface(frame);
    // The mesh numbers (i,j,k) as 9i + 3j + k. At the top k=2, x varies fastest in the transfer.
    EXPECT_EQ(mesh.top, (std::vector<int>{2, 11, 20, 5, 14, 23, 8, 17, 26}));
    EXPECT_EQ(mesh.x_axis, (std::vector<double>{-2, 1, 4}));
    EXPECT_EQ(mesh.y_axis, (std::vector<double>{-3, -1, 1}));
    ASSERT_EQ(mesh.temperatures.size(), 27U);
    ASSERT_EQ(mesh.nodes.size(), 27U);
    ASSERT_EQ(mesh.cells.size(), 8U);
    EXPECT_EQ(mesh.cells[1], (std::array<int, 8>{1, 10, 13, 4, 2, 11, 14, 5}));
    for (int n = 0; n < 27; ++n)
    {
        EXPECT_EQ(mesh.temperatures[n], n == 14 ? 500 : 200 + n);
        EXPECT_EQ(mesh.nodes[n].x(), -2 + 3 * (n / 9));
        EXPECT_EQ(mesh.nodes[n].y(), -3 + 2 * (n / 3 % 3));
        EXPECT_EQ(mesh.nodes[n].z(), -2 + n % 3);
    }
}

TEST(ThermalSurface, ThermalSurfaceFollowsNonuniformAxesThroughRowAndLocalAxisPermutations)
{
    const auto source = slab();
    auto frame = source;
    const auto row = [](int n) { return (7 * n + 2) % 27; };
    for (int n = 0; n < 27; ++n)
    {
        frame.span(kX)[row(n)] = n / 9 == 1 ? 0 : source.span(kX)[n];
        frame.span(kY)[row(n)] = n / 3 % 3 == 1 ? 0 : source.span(kY)[n];
        frame.span(kZ)[row(n)] = source.span(kZ)[n] - 10;
        frame.span(kTemperature.value)[row(n)] = source.span(kTemperature.value)[n];
    }
    // Rotate the reference x,y,z axes onto y,z,x. The +y face is now on top.
    constexpr std::array rotation{0, 3, 7, 4, 1, 2, 6, 5};
    for (int e = 0; e < 8; ++e)
    {
        for (int a = 0; a < 8; ++a)
            frame.span(kCells)(7 - e, a) = row(source.span(kCells)(e, rotation[a]));
    }
    const auto mesh = thermal_surface(frame);
    EXPECT_EQ(mesh.x_axis, (std::vector<double>{-2, 0, 4}));
    EXPECT_EQ(mesh.y_axis, (std::vector<double>{-3, 0, 1}));
    EXPECT_EQ(mesh.top, (std::vector<int>{16, 25, 7, 10, 19, 1, 4, 13, 22}));
    for (int n = 0; n < 27; ++n)
        EXPECT_EQ(mesh.temperatures[row(n)], 200 + n);
    for (int e = 0; e < 8; ++e)
    {
        for (int a = 0; a < 8; ++a)
            EXPECT_EQ(mesh.cells[e][a], frame.span(kCells)(e, a));
    }
}

TEST(ThermalSurface, ThermalSurfaceRejectsMissingUnsetOrMalformedColumns)
{
    EXPECT_THROW((void)thermal_surface(Frame{}), std::invalid_argument);
    const auto check = [](const auto& key) {
        SCOPED_TRACE(key.key);
        auto frame = slab();
        auto& block = frame.block(key.block);
        block.mark_unset(key.key);
        EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
        EXPECT_TRUE(block.unset(key.key));
        block.erase(key.key);
        EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
        block.insert(key.key, {.dtype = key.dtype, .cols = 2});
        EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
        block.erase(key.key);
        block.insert(key.key,
                     {.dtype = ATV::ColDType::Tag, .cols = std::string_view(key.block) == kCells.block ? 8 : 1});
        EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    };
    for (const auto& key : {kX, kY, kZ, kTemperature.value, kTemperature.load})
        check(key);
    check(kTemperature.held);
    check(kCells);
}

TEST(ThermalSurface, ThermalSurfaceRejectsInvalidTemperaturesAndExternalHeatDataOnAnyLayer)
{
    for (double t : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        auto frame = slab();
        frame.span(kTemperature.value)[13] = t;
        EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    }
    auto frame = slab();
    frame.span(kTemperature.load)[0] = -1e-30;
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame.span(kTemperature.load)[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame.span(kTemperature.load)[0] = 0;
    frame.span(kTemperature.held)[26] = -1;
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame.span(kTemperature.held)[26] = 0;
    frame.blocks.try_emplace(fem::kHeatFlux.block, 1);
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
}

TEST(ThermalSurface, ThermalSurfaceRejectsMissingRepeatedOrNonfiniteGridCoordinates)
{
    auto frame = slab();
    frame.span(kZ)[13] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame = slab();
    frame.span(kZ)[14] = -1e-14;
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame = slab();
    frame.span(kX)[14] = frame.span(kX)[5];
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame = slab();
    frame.span(kX)[11] = frame.span(kX)[2];
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame = slab();
    for (int n = 0; n < 27; ++n)
        frame.span(kX)[n] = n < 9 ? -std::numeric_limits<double>::max() : n < 18 ? 1e308 : 1.5e308;
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
}

TEST(ThermalSurface, ThermalSurfaceRejectsHolesAndSharedFacesEvenWithAllTopNodesPresent)
{
    auto frame = slab();
    frame.block("elements").set_rows(7);
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame = slab();
    // A second brick shares the upper face of brick 1, with a different bottom.
    for (int a = 4; a < 8; ++a)
        frame.span(kCells)(0, a) = frame.span(kCells)(1, a);
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame = slab();
    frame.span(kCells)(1, 5) = 20;
    frame.span(kCells)(1, 6) = 23;
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
}

TEST(ThermalSurface, ThermalSurfaceRejectsBrokenConnectivityAndFalseOrReversedTopFaces)
{
    for (int row : {-1, 27, 1})
    {
        auto frame = slab();
        frame.span(kCells)(0, 0) = row;
        EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    }
    for (const auto& [a, b] : {std::pair{0, 4}, std::pair{4, 5}, std::pair{5, 7}})
    {
        auto frame = slab();
        const auto cells = frame.span(kCells);
        std::swap(cells(1, a), cells(1, b));
        EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    }
    auto frame = slab();
    frame.span(kZ)[2] = frame.span(kZ)[5] = frame.span(kZ)[8] = -0.5;
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
    frame = slab();
    frame.span(kZ)[1] = 0;
    frame.span(kX)[1] = -5;
    EXPECT_THROW((void)thermal_surface(frame), std::invalid_argument);
}

} // namespace
