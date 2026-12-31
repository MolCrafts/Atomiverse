/// @file tests/cpu/multiscale/internal/test_thermal_diffusion.cpp
/// @brief Insulated transient conduction on two linear bricks in each direction.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/thermal_diffusion.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::ThermalDiffusion;

constexpr double a = 3.61, kb = 8.617333262e-5, cv = 12 * kb / (a * a * a), conductivity = 0.00025;
struct Mesh
{
    std::array<Vec3, 27> nodes;
    std::array<std::array<int, 8>, 8> cells{};

    Mesh()
    {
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
    }
};

TEST(ThermalDiffusion, AdvanceMatchesAllTensorModesAtTwoDurations)
{
    const Mesh mesh;
    // The 1D stiffness and consistent mass share these modes in the lumped metric.
    // Their eigenvalues on elements of length h are 2i/h² and b[i], respectively.
    constexpr int u[3][3] = {{1, 1, 1}, {1, 0, -1}, {1, -1, 1}};
    constexpr std::array b{1., 2. / 3, 1. / 3};
    for (double dt : {1., 2.})
    {
        const ThermalDiffusion solid(mesh.nodes, mesh.cells, cv, conductivity, dt);
        const ThermalDiffusion ps(mesh.nodes, mesh.cells, cv, 1000 * conductivity, dt / 1000);
        for (int mode = 0; mode < 27; ++mode)
        {
            const int i = mode % 3;
            const int j = mode / 3 % 3;
            const int k = mode / 9;
            const double decay =
                conductivity * a / (12 * kb) * (0.5 * i * b[j] * b[k] + 0.5 * j * b[i] * b[k] + 2 * k * b[i] * b[j]);
            std::array<double, 27> field;
            for (int row = 0; row < 27; ++row)
            {
                const int layer = row / 9;
                field[row] = 300 + 40 * u[i][row % 3] * u[j][row / 3 % 3] * u[k][layer];
            }
            const auto after = solid.advance(field);
            const auto converted = ps.advance(field);
            ASSERT_EQ(after.size(), field.size());
            ASSERT_EQ(converted.size(), field.size());
            for (int row = 0; row < 27; ++row)
            {
                const double expected = 300 + (field[row] - 300) / (1 + dt * decay);
                EXPECT_NEAR(after[row], expected, 1e-9);
                EXPECT_NEAR(converted[row], expected, 1e-9);
            }
            EXPECT_NEAR(solid.energy(after), solid.energy(field), 1e-9);
        }
    }
}

TEST(ThermalDiffusion, AdvanceKeepsConstantFieldsAndConductsThroughAllLayers)
{
    const Mesh mesh;
    const ThermalDiffusion solid(mesh.nodes, mesh.cells, cv, conductivity, 1);
    std::vector<double> field(27, 300.);
    EXPECT_NEAR(solid.energy(field), 9.927167917824, 1e-13);
    EXPECT_EQ(solid.advance(field), field);
    for (int i = 18; i < 27; ++i)
        field[i] = 400;
    const auto after = solid.advance(field);
    constexpr std::array expected{312.355123651551, 319.433343130685, 348.778190087080};
    ASSERT_EQ(after.size(), field.size());
    for (int i = 0; i < 27; ++i)
        EXPECT_NEAR(after[i], expected[i / 9], 1e-9);
}

TEST(ThermalDiffusion, AdvanceRejectsNonpositiveOutputAndPreservesValidUndershootsOnRetry)
{
    const Mesh mesh;
    for (double dt : {1., 2.})
    {
        const ThermalDiffusion solid(mesh.nodes, mesh.cells, cv, conductivity, dt);
        std::vector<double> field(27, 1.);
        field[19] += 100;
        const auto saved = field;
        EXPECT_THROW((void)solid.advance(field), std::invalid_argument);
        EXPECT_EQ(field, saved);
        for (double& t : field)
            t += 299;
        const auto after = solid.advance(field);
        ASSERT_EQ(after.size(), field.size());
        EXPECT_NEAR(after[18], dt == 1 ? 296.048662838040 : 297.559609822528, 1e-9);
        EXPECT_NEAR(solid.energy(after), solid.energy(field), 1e-9);
    }
}

TEST(ThermalDiffusion, ConstructorRejectsInvalidDurationsAndUnresolvedStorage)
{
    const Mesh mesh;
    for (double dt : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(), 1e30})
        EXPECT_THROW((void)ThermalDiffusion(mesh.nodes, mesh.cells, cv, conductivity, dt), std::invalid_argument);
}

TEST(ThermalDiffusion, ConstructorChecksEachInsulatedComponentAndAcceptsAShorterStep)
{
    constexpr std::array<std::array<int, 8>, 2> cells{{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}};
    std::array<Vec3, 16> nodes;
    std::array<double, 16> field;
    for (double height : {1., 0x1p-16})
    {
        // The first brick is either a small cube or a thin slab. Only that
        // component has an initial temperature gradient in y.
        const double width = height == 1 ? 1e-6 : 1;
        for (int i = 0; i < 8; ++i)
        {
            const double x = (i % 4 == 1 || i % 4 == 2) ? 1 : 0;
            const int y = (i % 4) / 2;
            const int z = i / 4;
            nodes[i] = {x * width * height, y * width, z * width};
            nodes[i + 8] = {2 + x, 2. + y, 2. + z};
            field[i] = 300 + 100 * y;
            field[i + 8] = 300;
        }
        EXPECT_THROW((void)ThermalDiffusion(nodes, cells, 1, 1, 1), std::invalid_argument);
        const double dt = width * width * height * height;
        const ThermalDiffusion solid(nodes, cells, 1, 1, dt);
        const auto after = solid.advance(field);
        ASSERT_EQ(after.size(), field.size());
        for (int i = 0; i < 8; ++i)
        {
            EXPECT_NEAR(after[i], 350 + (field[i] - 350) / (1 + 4 * dt / (width * width)), 1e-9);
            EXPECT_EQ(after[i + 8], 300);
        }
    }
}

TEST(ThermalDiffusion, EnergyRejectsInvalidFieldsAndOverflow)
{
    const Mesh mesh;
    const ThermalDiffusion solid(mesh.nodes, mesh.cells, 1, conductivity, 1);
    std::vector<double> field(27, 300.);
    for (double t : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::max()})
    {
        field.back() = t;
        EXPECT_THROW((void)solid.energy(field), std::invalid_argument);
        EXPECT_THROW((void)solid.advance(field), std::invalid_argument);
    }
    field.pop_back();
    EXPECT_THROW((void)solid.energy(field), std::invalid_argument);
    EXPECT_THROW((void)solid.advance(field), std::invalid_argument);
}
} // namespace
