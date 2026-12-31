/// @file tests/cpu/multiscale/internal/test_thermal_assembly.cpp
/// @brief Analytical tensor-product and native mesh checks of Hex8 heat assembly.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/multiscale/internal/thermal_assembly.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::thermal_assembly;
namespace fem = ATV::cpu::fem;
using Cell = std::array<int, 8>;
constexpr std::array<Cell, 1> kCube{{{0, 1, 2, 3, 4, 5, 6, 7}}};

TEST(ThermalAssembly, ThermalAssemblyMatchesEveryTensorProductEntryInAnInsulatedSlab)
{
    // Eight bricks of size (2a, 2a, a). Units are eV, angstrom, fs and K.
    constexpr double a = 3.61;
    constexpr double kb = 8.617333262e-5;
    constexpr double cv = 12 * kb / (a * a * a);
    constexpr double k = 0.00025;
    std::array<Vec3, 27> nodes{};
    std::array<Cell, 8> cells{};
    for (int i = 0; i < 27; ++i)
    {
        const int layer = i / 9;
        nodes[i] = {2 * a * (i % 3), 2 * a * (i / 3 % 3), a * (layer - 2)};
    }
    for (int e = 0; e < 8; ++e)
    {
        const int i = e % 2 + 3 * (e / 2 % 2) + 9 * (e / 4);
        cells[e] = {i, i + 1, i + 4, i + 3, i + 9, i + 10, i + 13, i + 12};
    }
    const auto heat = thermal_assembly(nodes, cells, cv, k);
    const auto ps = thermal_assembly(nodes, cells, cv, 1000 * k);
    ASSERT_EQ(heat.capacities.size(), 27U);
    ASSERT_EQ(heat.stiffness.size(), 27U * 27);
    EXPECT_EQ(ps.capacities, heat.capacities);
    ASSERT_EQ(ps.stiffness.size(), heat.stiffness.size());
    const auto& c = heat.capacities;
    EXPECT_NEAR(std::accumulate(c.begin(), c.end(), 0.0), 384 * kb, 1e-16);
    EXPECT_NEAR(std::accumulate(c.begin() + 18, c.end(), 0.0), 96 * kb, 1e-16);

    // Exact integrals of the three linear hats on two unit intervals.
    // For interval length h, mass scales by h and stiffness by 1/h.
    constexpr int count = 3;
    using Matrix = std::array<std::array<int, count>, count>;
    constexpr Matrix m{{{2, 1, 0}, {1, 4, 1}, {0, 1, 2}}}; // Six times consistent mass.
    constexpr Matrix s{{{1, -1, 0}, {-1, 2, -1}, {0, -1, 1}}};
    constexpr std::array d{1, 2, 1};
    for (int i = 0; i < 27; ++i)
    {
        const int x = i % 3;
        const int y = i / 3 % 3;
        const int z = i / 9;
        EXPECT_NEAR(c[i], 6 * kb * d[x] * d[y] * d[z], 1e-17);
        double sum = 0;
        for (int j = 0; j < 27; ++j)
        {
            const int u = j % 3;
            const int v = j / 3 % 3;
            const int w = j / 9;
            const double expected =
                k * a / 36 *
                (s[x][u] * m[y][v] * m[z][w] + m[x][u] * s[y][v] * m[z][w] + 4 * m[x][u] * m[y][v] * s[z][w]);
            const double value = heat.stiffness[i * 27 + j];
            EXPECT_NEAR(value, expected, 1e-17);
            EXPECT_DOUBLE_EQ(value, heat.stiffness[j * 27 + i]);
            EXPECT_NEAR(value, 0.001 * ps.stiffness[i * 27 + j], 1e-17);
            sum += value;
        }
        EXPECT_NEAR(sum, 0, 1e-17);
    }
}

TEST(ThermalAssembly, ThermalAssemblyMatchesNativeAssemblyOnTwoWarpedBricks)
{
    const fem::LinearHexahedron hex;
    ATV::cpu::Frame frame;
    fem::add_brick_mesh(frame, hex, {2, 1, 1}, {0, 0, 0}, {2, 1, 1});
    const auto ids = frame.span(fem::kElementNodes);
    frame.span(fem::kNodePosition[0])[ids(0, 6)] += 0.25;
    std::array<Vec3, 12> nodes{};
    std::array<Cell, 2> cells{};
    for (int i = 0; i < 12; ++i)
    {
        for (int d = 0; d < 3; ++d)
            nodes[i][d] = frame.span(fem::kNodePosition[d])[i];
    }
    for (int e = 0; e < 2; ++e)
    {
        for (int j = 0; j < 8; ++j)
            cells[e][j] = ids(e, j);
    }

    const auto volume = fem::lumped_mass(frame, hex, 1);
    const auto matrix = fem::stiffness(frame, hex, fem::Conduction(2));
    const auto heat = thermal_assembly(nodes, cells, 3, 2);
    ASSERT_EQ(heat.capacities.size(), volume.size());
    ASSERT_EQ(heat.stiffness.size(), 12U * 12);
    for (int i = 0; i < 12; ++i)
    {
        EXPECT_NEAR(heat.capacities[i], 3 * volume[i], 1e-15);
        std::array<double, 12> row{};
        matrix.for_row(i, [&](int j, double value) { row[j] = value; });
        for (int j = 0; j < 12; ++j)
            EXPECT_NEAR(heat.stiffness[12 * i + j], row[j], 2e-15);
    }
}

TEST(ThermalAssembly, ThermalAssemblyPreservesNodeOrderingFarFromTheOrigin)
{
    const fem::LinearHexahedron hex;
    std::vector<Vec3> origin(hex.nodes().begin(), hex.nodes().end());
    origin[6].z() += 0.25;
    const auto base = thermal_assembly(origin, kCube, 2, 1);
    constexpr std::array<Cell, 1> cells{{{3, 0, 7, 4, 1, 6, 2, 5}}};
    std::array<Vec3, 8> nodes{};
    for (int i = 0; i < 8; ++i)
        nodes[cells[0][i]] = origin[i] + Vec3{0x1p48, -0x1p47, 0x1p49};
    const auto shifted = thermal_assembly(nodes, cells, 2, 1);
    for (int i = 0; i < 8; ++i)
    {
        EXPECT_EQ(shifted.capacities[cells[0][i]], base.capacities[i]);
        for (int j = 0; j < 8; ++j)
            EXPECT_EQ(shifted.stiffness[8 * cells[0][i] + cells[0][j]], base.stiffness[8 * i + j]);
    }
}

TEST(ThermalAssembly, ThermalAssemblyRejectsMissingRepeatedAndInvalidConnectivity)
{
    const fem::LinearHexahedron hex;
    const auto nodes = hex.nodes();
    EXPECT_THROW((void)thermal_assembly({}, kCube, 1, 1), std::invalid_argument);
    EXPECT_THROW((void)thermal_assembly(nodes, {}, 1, 1), std::invalid_argument);
    std::vector<Vec3> unused(nodes.begin(), nodes.end());
    unused.emplace_back(2, 2, 2);
    EXPECT_THROW((void)thermal_assembly(unused, kCube, 1, 1), std::invalid_argument);
    for (int bad : {-1, 8, 1})
    {
        auto cells = kCube;
        cells[0][0] = bad;
        EXPECT_THROW((void)thermal_assembly(nodes, cells, 1, 1), std::invalid_argument);
    }
    // The second orientation is a valid rotation of the same physical brick.
    const std::array<Cell, 2> repeated{{kCube[0], {1, 2, 3, 0, 5, 6, 7, 4}}};
    EXPECT_THROW((void)thermal_assembly(nodes, repeated, 1, 1), std::invalid_argument);
}

TEST(ThermalAssembly, ThermalAssemblyRejectsInvertedCollapsedAndNonfiniteBricks)
{
    const fem::LinearHexahedron hex;
    const std::array<Cell, 1> inverted{{{4, 5, 6, 7, 0, 1, 2, 3}}};
    EXPECT_THROW((void)thermal_assembly(hex.nodes(), inverted, 1, 1), std::invalid_argument);
    auto crossed = kCube;
    std::swap(crossed[0][2], crossed[0][3]);
    EXPECT_THROW((void)thermal_assembly(hex.nodes(), crossed, 1, 1), std::invalid_argument);
    std::vector<Vec3> nodes(hex.nodes().begin(), hex.nodes().end());
    for (double z : {0.0, -0.01, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        nodes[6].z() = z;
        EXPECT_THROW((void)thermal_assembly(nodes, kCube, 1, 1), std::invalid_argument);
    }
}

TEST(ThermalAssembly, ThermalAssemblyRejectsInteriorFoldMissedByQuadrature)
{
    // det J = (1 - 4u)² - u²/4 is positive at the corners and both quadrature
    // rules, but equals -1/64 at u = 1/4. Rotate through all reference axes.
    const std::array<Vec3, 8> folded{
        {{0, 0, 0}, {1, 0, 0}, {1, -3, .5}, {0, 1, 0}, {0, 0, 1}, {1, .5, -3}, {1, -2.5, -2.5}, {0, 1, 1}}};
    for (const Cell& order : {kCube[0], Cell{0, 3, 7, 4, 1, 2, 6, 5}, Cell{0, 4, 5, 1, 3, 7, 6, 2}})
        EXPECT_THROW((void)thermal_assembly(folded, std::array<Cell, 1>{order}, 1, 1), std::invalid_argument);
}

TEST(ThermalAssembly, ThermalAssemblyRejectsUnderresolvedCapacityAndQuadratureWeights)
{
    const fem::LinearHexahedron hex;
    // Each capacity rounds up from 5/8 of the smallest subnormal to a whole unit.
    const double cv = 5 * std::numeric_limits<double>::denorm_min();
    EXPECT_THROW((void)thermal_assembly(hex.nodes(), kCube, cv, 0x1p-537), std::invalid_argument);
    // The final diagonal would be normal but the intermediate weight rounds up by a third.
    std::array<Vec3, 8> small{};
    for (int i = 0; i < 8; ++i)
        small[i] = hex.nodes()[i] * 0x1p-95;
    EXPECT_THROW((void)thermal_assembly(small, kCube, 0x1p285, 1.5 * 0x1p-787), std::invalid_argument);
}

TEST(ThermalAssembly, ThermalAssemblyRejectsNonphysicalOrUnrepresentableCoefficients)
{
    const fem::LinearHexahedron hex;
    for (double bad : {-1.0, 0.0, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW((void)thermal_assembly(hex.nodes(), kCube, bad, 1), std::invalid_argument);
        EXPECT_THROW((void)thermal_assembly(hex.nodes(), kCube, 1, bad), std::invalid_argument);
    }
    // One subnormal unit per integration weight can leave a diagonal without balancing fluxes.
    constexpr double tiny = 8 * std::numeric_limits<double>::denorm_min();
    EXPECT_THROW((void)thermal_assembly(hex.nodes(), kCube, 1, tiny), std::invalid_argument);
    std::array<Vec3, 8> large{};
    for (int i = 0; i < 8; ++i)
        large[i] = hex.nodes()[i] * 4;
    constexpr double max = std::numeric_limits<double>::max();
    EXPECT_THROW((void)thermal_assembly(large, kCube, max, 1), std::invalid_argument);
    EXPECT_THROW((void)thermal_assembly(large, kCube, 1, max), std::invalid_argument);
}

TEST(ThermalAssembly, ThermalAssemblyRejectsOverflowAtASharedNode)
{
    // Each brick contributes 3/4 of the capacity coefficient and 17/27 of the conductivity
    // to a shared diagonal. Both contributions fit individually.
    std::array<Vec3, 12> nodes{};
    for (int i = 0; i < 12; ++i)
    {
        const int layer = i / 6;
        nodes[i] = {2.0 * (i % 3), 2.0 * (i / 3 % 2), 1.5 * layer};
    }
    constexpr std::array<Cell, 2> cells{{{0, 1, 4, 3, 6, 7, 10, 9}, {1, 2, 5, 4, 7, 8, 11, 10}}};
    constexpr double max = std::numeric_limits<double>::max();
    EXPECT_THROW((void)thermal_assembly(nodes, cells, max, 1), std::invalid_argument);
    EXPECT_THROW((void)thermal_assembly(nodes, cells, 1, max), std::invalid_argument);
}

} // namespace
