/// @file tests/cpu/multiscale/internal/test_thermal_contact.cpp
/// @brief Analytic exchange on four equal-mass atoms with a single bilinear fluctuation.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/multiscale/internal/thermal_contact.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::thermal_contact;
using Patch = std::array<Vec3, 4>;

const Patch corners{{{-1, -1, 0}, {-1, 1, 0}, {1, -1, 0}, {1, 1, 0}}};
const std::array one{1.}, capacity{3.};

Patch velocities(double amplitude)
{
    Patch v;
    for (std::size_t i = 0; i < v.size(); ++i)
    {
        const double x = corners[i].x();
        const double y = corners[i].y();
        v[i] = {1 + x - y, 2 + 2 * x + y, -1 + x + y + amplitude * x * y};
    }
    return v;
}

TEST(ThermalContact, ThermalContactRescalesOnlyTheFluctuationAndBalancesKineticHeat)
{
    // M = 3, kB = 2, C0 = (12 - 9) kB/2 = 3. Four fluctuations of
    // magnitude 2 carry energy 24, hence T0 = 8. Both capacities are equal.
    const auto v = velocities(2);
    for (double temperature : {2., 20.})
    {
        const auto out = thermal_contact(corners, v, capacity, std::array{temperature}, one, 1.5, 3, 2);
        const double delta = (temperature - 8) * -std::expm1(-1.) / 2;
        EXPECT_NEAR(out.initial_temperature, 8, 1e-13);
        EXPECT_NEAR(out.final_temperature, 8 + delta, 1e-13);
        ASSERT_EQ(out.temperatures.size(), 1U);
        EXPECT_NEAR(out.temperatures[0], temperature - delta, 1e-13);
        EXPECT_NEAR(out.heat, 3 * delta, 1e-12);
        EXPECT_GT(out.entropy, 0);
        EXPECT_NEAR(out.entropy, 3 * (std::log1p(delta / 8) + std::log1p(-delta / temperature)), 1e-13);

        const auto expected = velocities(2 * std::sqrt(1 + delta / 8));
        ASSERT_EQ(out.velocities.size(), v.size());
        Vec3 momentum = Vec3::zeros();
        Vec3 angular = Vec3::zeros();
        double heat = 0;
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            const auto next = out.velocities[i];
            EXPECT_NEAR((next - expected[i]).norm(), 0, 1e-13);
            const auto impulse = (next - v[i]) * 3;
            momentum = momentum + impulse;
            angular = angular + corners[i].cross(impulse);
            heat += 1.5 * (next.norm_squared() - v[i].norm_squared());
        }
        EXPECT_NEAR(heat, out.heat, 1e-12);
        EXPECT_NEAR(momentum.norm(), 0, 1e-12);
        EXPECT_NEAR(angular.norm(), 0, 1e-12);
    }
}

TEST(ThermalContact, ThermalContactIncludesNodalEntropyAtZeroAtomicHeat)
{
    const std::array c{3., 3.};
    const std::array t{4., 12.};
    const std::array w{0.5, 0.5};
    const auto out = thermal_contact(corners, velocities(2), c, t, w, 6, 3, 2);
    EXPECT_NEAR(out.heat, 0, 1e-13);
    const double contrast = 4 * std::exp(-1.);
    EXPECT_NEAR(out.temperatures[0], 8 - contrast, 1e-12);
    EXPECT_NEAR(out.temperatures[1], 8 + contrast, 1e-12);
    EXPECT_NEAR(out.entropy, 3 * std::log((64 - contrast * contrast) / 48), 1e-13);
}

TEST(ThermalContact, ThermalContactPreservesAllInputsForInsulatedContact)
{
    const auto v = velocities(2);
    const auto out = thermal_contact(corners, v, capacity, std::array{51.}, one, 0, 3, 2);
    EXPECT_EQ(out.heat, 0);
    EXPECT_EQ(out.entropy, 0);
    EXPECT_EQ(out.temperatures[0], 51);
    EXPECT_EQ(out.final_temperature, out.initial_temperature);
    for (std::size_t i = 0; i < v.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(out.velocities[i][d], v[i][d]);
    }
}

TEST(ThermalContact, ThermalContactUsesTheRunClockForKineticEnergy)
{
    const auto fs = ATV::units::UnitSystem::electronic();
    const auto ps = ATV::units::from_style(ATV::units::Style::metal);
    const double mass = 63.546;
    const double kb = fs.boltzmann_constant();
    const std::array c{1.5 * kb};
    const std::array t{780.};
    const auto v = velocities(2);
    const double scale = std::sqrt(320 * c[0] / (8 * mass * fs.kinetic_energy.scale()));
    Patch slow;
    Patch fast;
    for (std::size_t i = 0; i < v.size(); ++i)
    {
        slow[i] = v[i] * scale;
        fast[i] = slow[i] * 1000;
    }
    const auto a = thermal_contact(corners, slow, c, t, one, c[0] / 2, mass * fs.kinetic_energy.scale(), kb);
    const auto b =
        thermal_contact(corners, fast, c, t, one, c[0] / 2, mass * ps.kinetic_energy.scale(), ps.boltzmann_constant());
    const double delta = 230 * -std::expm1(-1.);
    for (const auto* out : {&a, &b})
    {
        EXPECT_NEAR(out->initial_temperature, 320, 1e-10);
        EXPECT_NEAR(out->final_temperature, 320 + delta, 1e-10);
        EXPECT_NEAR(out->heat, c[0] * delta, 1e-13);
    }
    for (std::size_t i = 0; i < v.size(); ++i)
        EXPECT_NEAR((a.velocities[i] - b.velocities[i] / 1000).norm(), 0, 1e-14);
}

TEST(ThermalContact, ThermalContactChecksTheStoredResidualAfterStrongCooling)
{
    // The initial combined energy is 24 + 1. Equilibration gives T' = 25/(3 + 1e40).
    // With drift present this tiny fluctuation would disappear on writeback,
    // despite a correct total kinetic energy change to working precision.
    const std::array sink{1e40};
    const std::array cold{1e-40};
    EXPECT_THROW((void)thermal_contact(corners, velocities(2), sink, cold, one, 1e50, 3, 2), std::invalid_argument);

    // Without drift, that same fluctuation remains representable.
    const Patch pure{{{0, 0, 2}, {0, 0, -2}, {0, 0, -2}, {0, 0, 2}}};
    const auto out = thermal_contact(corners, pure, sink, cold, one, 1e50, 3, 2);
    EXPECT_NEAR(out.final_temperature / 2.5e-39, 1, 1e-12);
    for (std::size_t i = 0; i < pure.size(); ++i)
        EXPECT_NEAR(out.velocities[i].z() / (pure[i].z() * std::sqrt(2.5e-39 / 8)), 1, 1e-12);
}

TEST(ThermalContact, ThermalContactRejectsUnresolvedModesAndInvalidUnitsEvenWhenInsulated)
{
    const auto v = velocities(2);
    const std::array t{20.};
    for (double bad : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW((void)thermal_contact(corners, v, capacity, t, one, 0, bad, 2), std::invalid_argument);
        EXPECT_THROW((void)thermal_contact(corners, v, capacity, t, one, 0, 3, bad), std::invalid_argument);
    }
    EXPECT_THROW((void)thermal_contact(corners, velocities(0), capacity, t, one, 0, 3, 2), std::invalid_argument);
    EXPECT_THROW((void)thermal_contact(corners, v, capacity, {}, one, 0, 3, 2), std::invalid_argument);
    EXPECT_THROW((void)thermal_contact(corners, v, capacity, t, one, 0, 1e308, 2), std::invalid_argument);
}
} // namespace
