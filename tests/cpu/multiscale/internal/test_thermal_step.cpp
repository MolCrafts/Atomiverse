/// @file tests/cpu/multiscale/internal/test_thermal_step.cpp
/// @brief Two heat capacities in contact with an insulated three-layer slab.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/multiscale/internal/thermal_step.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::thermal_step;
using ATV::cpu::multiscale::internal::ThermalDiffusion;

constexpr double a = 3.61, kb = 8.617333262e-5, kappa = .00025, cv = 12 * kb / (a * a * a);
constexpr double atomic_capacity = 31.5 * kb, surface_capacity = 96 * kb;
const double mass = 63.546 * ATV::units::UnitSystem::electronic().kinetic_energy.scale();
constexpr std::array weights{.0625, .125, .0625, .125, .25, .125, .0625, .125, .0625};

struct Slab
{
    std::array<Vec3, 27> nodes;
    std::array<std::array<int, 8>, 8> cells{};
    std::array<int, 9> top{};
    std::array<Vec3, 24> positions, velocities;

    explicit Slab(bool shuffle = false)
    {
        // The mesh varies fastest in z, while the surface weights vary fastest in x.
        const auto row = [shuffle](int x, int y, int z) {
            const int i = 9 * x + 3 * y + z;
            return shuffle ? (5 * i + 7) % 27 : i;
        };
        for (int x = 0; x < 3; ++x)
        {
            for (int y = 0; y < 3; ++y)
            {
                top[x + 3 * y] = row(x, y, 2);
                for (int z = 0; z < 3; ++z)
                {
                    nodes[row(x, y, z)] = {2 * a * x, 2 * a * y, a * (z - 2)};
                    if (x < 2 && y < 2 && z < 2)
                    {
                        cells[4 * x + 2 * y + z] = {
                            row(x, y, z),     row(x + 1, y, z),     row(x + 1, y + 1, z),     row(x, y + 1, z),
                            row(x, y, z + 1), row(x + 1, y, z + 1), row(x + 1, y + 1, z + 1), row(x, y + 1, z + 1)};
                    }
                }
            }
        }

        // A checkerboard has zero mean and first moments. Its 24 equal
        // speeds give 320 K for the 3*24 - 9 = 63 thermal degrees of freedom.
        const double speed = std::sqrt(320 * atomic_capacity / (12 * mass));
        for (int i = 0; i < 24; ++i)
        {
            const int x = i % 6;
            const int y = i / 6;
            positions[i] = {a * x / 2, a * y / 2, a};
            velocities[i] = {0, 0, (x + y) % 2 ? speed : -speed};
        }
    }
};

TEST(ThermalStep, ThermalStepMatchesTwoCapacitiesAndLayerModesOnConsecutiveSteps)
{
    const Slab s;
    for (double dt : {1., 2.})
    {
        for (double start : {300., 400.})
        {
            const ThermalDiffusion solid(s.nodes, s.cells, cv, kappa, dt);
            std::vector<double> field(27, start);
            std::vector<Vec3> v(s.velocities.begin(), s.velocities.end());
            const double g = dt * .00096;
            const double rate = 1 / atomic_capacity + 1 / surface_capacity;
            double atom = 320;
            double mean = start;
            double linear = 0;
            double alternating = 0;
            for (int step = 0; step < 2; ++step)
            {
                const auto out = thermal_step(solid, s.top, s.positions, v, field, weights, g, mass, kb);
                const auto& contact = out.contact;
                ASSERT_EQ(contact.temperatures.size(), field.size());
                ASSERT_EQ(out.temperatures.size(), field.size());
                ASSERT_EQ(contact.velocities.size(), v.size());

                // With weights proportional to capacity the top stays uniform.
                const double top = mean + linear + alternating;
                const double heat = (top - atom) * -std::expm1(-g * rate) / rate;
                const double rise = -heat / surface_capacity;
                EXPECT_NEAR(contact.initial_temperature, atom, 1e-9);
                atom += heat / atomic_capacity;
                EXPECT_NEAR(contact.heat, heat, 1e-12);
                EXPECT_NEAR(contact.final_temperature, atom, 1e-9);
                EXPECT_GT(contact.entropy, 0);
                for (std::size_t i = 0; i < v.size(); ++i)
                    EXPECT_NEAR((contact.velocities[i] - s.velocities[i] * std::sqrt(atom / 320)).norm(), 0, 1e-14);

                // Bottom-to-top modes (1,1,1), (-1,0,1), (1,-1,1) have
                // decay rates 0, 2 alpha, 4 alpha for the two uniform elements.
                const double alpha = kappa * a / (12 * kb);
                mean += rise / 4;
                linear = (linear + rise / 2) / (1 + 2 * dt * alpha);
                alternating = (alternating + rise / 4) / (1 + 4 * dt * alpha);
                const std::array layers{mean - linear + alternating, mean - alternating, mean + linear + alternating};
                double exchange = contact.heat;
                double diffusion = 0;
                for (int i = 0; i < 27; ++i)
                {
                    const int z = i % 3;
                    if (z == 2)
                    {
                        EXPECT_NEAR(contact.temperatures[i], top + rise, 1e-9);
                    }
                    else
                    {
                        EXPECT_EQ(contact.temperatures[i], field[i]);
                    }
                    EXPECT_NEAR(out.temperatures[i], layers[z], 1e-9);
                    constexpr std::array d{1, 2, 1};
                    const double capacity = 6 * kb * d[i / 9] * d[(i / 3) % 3] * d[z];
                    exchange += capacity * (contact.temperatures[i] - field[i]);
                    diffusion += capacity * (out.temperatures[i] - contact.temperatures[i]);
                }
                EXPECT_NEAR(exchange, 0, 1e-10);
                EXPECT_NEAR(diffusion, 0, 1e-9);
                field = out.temperatures;
                v = contact.velocities;
            }
        }
    }
}

TEST(ThermalStep, ThermalStepDiffusesWithContactSwitchedOff)
{
    const Slab s;
    const ThermalDiffusion solid(s.nodes, s.cells, cv, kappa, 1);
    std::vector<double> t(27, 300.);
    for (int row : s.top)
        t[row] = 400;
    const auto out = thermal_step(solid, s.top, s.positions, s.velocities, t, weights, 0, mass, kb);
    EXPECT_EQ(out.contact.temperatures, t);
    EXPECT_EQ(out.contact.heat, 0);
    // The top-only excess excites the three layer modes in ratios 1:2:1.
    constexpr std::array layers{312.355123651551, 319.433343130685, 348.778190087080};
    ASSERT_EQ(out.temperatures.size(), t.size());
    for (int i = 0; i < 27; ++i)
        EXPECT_NEAR(out.temperatures[i], layers[i % 3], 1e-9);
}

TEST(ThermalStep, ThermalStepMapsOneActiveWeightAfterReorderingAndRetriesFailedDiffusion)
{
    Slab s(true);
    const ThermalDiffusion solid(s.nodes, s.cells, cv, kappa, 1);
    std::array<double, 9> edge{};
    edge[1] = 1;
    const auto velocities = s.velocities;
    std::vector<double> t(27, 1.);
    t[s.top[1]] += 100;
    const auto initial = t;
    const auto run = [&] { return thermal_step(solid, s.top, s.positions, s.velocities, t, edge, .00096, mass, kb); };
    // The atoms heat the already hot edge. The adjacent corner goes below zero during diffusion.
    EXPECT_THROW((void)run(), std::invalid_argument);
    EXPECT_EQ(t, initial);
    for (std::size_t i = 0; i < velocities.size(); ++i)
        EXPECT_EQ((s.velocities[i] - velocities[i]).norm(), 0);

    for (auto& value : t)
        value += 299;
    const auto out = run();
    const double rate = 1 / atomic_capacity + 1 / (12 * kb);
    const double heat = (400 - 320) * -std::expm1(-.00096 * rate) / rate;
    EXPECT_NEAR(out.contact.heat, heat, 1e-12);
    ASSERT_EQ(out.contact.temperatures.size(), t.size());
    ASSERT_EQ(out.temperatures.size(), t.size());
    for (int i = 0; i < 27; ++i)
    {
        if (i == s.top[1])
        {
            EXPECT_NEAR(out.contact.temperatures[i], 400 - heat / (12 * kb), 1e-9);
        }
        else
        {
            EXPECT_EQ(out.contact.temperatures[i], t[i]);
        }
    }
    EXPECT_LT(out.temperatures[s.top[0]], 300);
}

TEST(ThermalStep, ThermalStepUsesIntegratedConductanceOnceInEitherClock)
{
    const Slab s;
    const auto fs = ATV::units::UnitSystem::electronic();
    const auto ps = ATV::units::from_style(ATV::units::Style::metal);
    const ThermalDiffusion slow(s.nodes, s.cells, cv, kappa, 2);
    const ThermalDiffusion fast(s.nodes, s.cells, cv, 1000 * kappa, .002);
    const std::vector<double> t(27, 400);
    auto v = s.velocities;
    for (auto& speed : v)
        speed = speed * 1000;
    const auto one =
        thermal_step(slow, s.top, s.positions, s.velocities, t, weights, .00192, mass, fs.boltzmann_constant());
    const auto two = thermal_step(fast, s.top, s.positions, v, t, weights, .00192, 63.546 * ps.kinetic_energy.scale(),
                                  ps.boltzmann_constant());
    EXPECT_NEAR(one.contact.heat, two.contact.heat, 1e-12);
    ASSERT_EQ(one.temperatures.size(), t.size());
    ASSERT_EQ(two.temperatures.size(), t.size());
    for (std::size_t i = 0; i < t.size(); ++i)
        EXPECT_NEAR(one.temperatures[i], two.temperatures[i], 1e-9);
}

TEST(ThermalStep, ThermalStepRejectsBadRowsAndMismatchedFieldsEvenWhenInsulated)
{
    const Slab s;
    const ThermalDiffusion solid(s.nodes, s.cells, cv, kappa, 1);
    const std::vector<double> t(27, 300);
    const auto run = [&](std::span<const int> rows, std::span<const double> field, std::span<const double> fractions) {
        return thermal_step(solid, rows, s.positions, s.velocities, field, fractions, 0, mass, kb);
    };
    for (int bad : {-1, 27, s.top.front()})
    {
        auto rows = s.top;
        rows.back() = bad;
        EXPECT_THROW((void)run(rows, t, weights), std::invalid_argument);
    }
    EXPECT_THROW((void)run({}, t, {}), std::invalid_argument);
    EXPECT_THROW((void)run(s.top, t, std::span(weights).first(8)), std::invalid_argument);
    EXPECT_THROW((void)run(s.top, std::span(t).first(26), weights), std::invalid_argument);
    auto invalid = t;
    invalid[0] = 0;
    EXPECT_THROW((void)run(s.top, invalid, weights), std::invalid_argument);
}
} // namespace
