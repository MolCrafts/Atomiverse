/// @file tests/cpu/multiscale/internal/test_bath_verlet.cpp
/// @brief Analytic stages of the BAOAB split for one free site.
#include <gtest/gtest.h>

#include <limits>
#include <numbers>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/internal/bath_verlet.h"
#include "extended_precision.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::BathVerlet;
constexpr double largest = std::numeric_limits<double>::max();
constexpr double smallest = std::numeric_limits<double>::denorm_min();

void expect_vector(const Vec3& actual, const Vec3& expected)
{
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(actual[i], expected[i]);
}

TEST(BathVerlet, ConstructorRejectsInvalidParameters)
{
    for (const double bad : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(BathVerlet(bad, 1, 0, 0), std::invalid_argument);
        EXPECT_THROW(BathVerlet(1, bad, 0, 0), std::invalid_argument);
        EXPECT_THROW(BathVerlet(1, 1, bad, 0), std::invalid_argument);
        EXPECT_THROW(BathVerlet(1, 1, 0, bad), std::invalid_argument);
    }
    EXPECT_THROW(BathVerlet(0, 1, 0, 0), std::invalid_argument);
    EXPECT_THROW(BathVerlet(1, 0, 0, 0), std::invalid_argument);
}

TEST(BathVerlet, ConstructorRejectsUnrepresentableCoefficients)
{
    EXPECT_THROW(BathVerlet(smallest, smallest, 0, 0), std::invalid_argument);
    EXPECT_THROW(BathVerlet(1, smallest, 0, 0), std::invalid_argument);
    EXPECT_THROW(BathVerlet(0x1p-600, 0x1p600, 0, 0), std::invalid_argument);
    EXPECT_THROW(BathVerlet(4 * smallest, 2 * smallest, largest, largest), std::invalid_argument);
    EXPECT_THROW(BathVerlet(1, 0x1p1000, 0x1p-1000, 0x1p-1000), std::invalid_argument);
}

TEST(BathVerlet, DriftSplitsTheKickAndCountsOnlyTheBathExchange)
{
    // Half kick = F/8. The exact OU map has decay 1/2 and noise amplitude 3/2.
    const BathVerlet step(0.5, 2, 2 * std::numbers::ln2, 6);
    const auto r = step.drift({1, 2, 3}, {1, -2, 3}, {8, 8, -8}, {2, -1, -1});
    expect_vector(r.before, {2, -1, 2});
    expect_vector(r.midpoint, {1.5, 1.75, 3.5});
    expect_vector(r.after, {4, -2, -0.5});
    expect_vector(r.endpoint, {2.5, 1.25, 3.375});
    expect_vector(r.impulse, {4, -2, -5});
    EXPECT_DOUBLE_EQ(r.heat, 11.25); // K goes from 9 to 20.25.
}

TEST(BathVerlet, DriftUsesOneFullDriftWithoutFriction)
{
    // At 2^53 each half increment of one rounds away. The full increment of two is exact.
    const BathVerlet step(1, 2, 0, largest);
    const auto r = step.drift({0x1p53, 0, 1}, {1, 1, -1}, {4, -8, 12}, {largest, -largest, 1});
    expect_vector(r.before, {2, -1, 2});
    expect_vector(r.midpoint, {0x1p53, -0.5, 2});
    expect_vector(r.after, r.before);
    EXPECT_EQ(r.endpoint.x(), 0x1p53 + 2);
    EXPECT_EQ(r.endpoint.y(), -1);
    EXPECT_EQ(r.endpoint.z(), 3);
    expect_vector(r.impulse, Vec3::zeros());
    EXPECT_EQ(r.heat, 0);
}

TEST(BathVerlet, DriftRemovesEnergyByDragAtZeroTemperature)
{
    // Halving velocity removes three quarters of the initial energy of 42.
    const BathVerlet step(1, 4, std::numbers::ln2, 0);
    const auto r = step.drift(Vec3::zeros(), {2, -4, 1}, Vec3::zeros(), {1, 2, 3});
    expect_vector(r.after, {1, -2, 0.5});
    expect_vector(r.impulse, {-4, 8, -2});
    EXPECT_DOUBLE_EQ(r.heat, -31.5);
}

TEST(BathVerlet, DriftRetainsNoiseWhenDecayRoundsToOne)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // 2 gamma h kBT/M = 1, with a relative correction below 2^-80.
    const auto z = Vec3::zeros();
    const Vec3 sample{1, -2, 0.5};
    const BathVerlet weak(1, 1, 0x1p-81, 0x1p80);
    expect_vector(weak.drift(z, z, z, sample).after, sample);
    const BathVerlet tiny(0x1p-600, 0x1p-600, 0x1p-600, 0x1p599);
    expect_vector(tiny.drift(z, z, z, sample).after, sample);
}

TEST(BathVerlet, DriftResolvesExtremeThermalScalesWhenDecayVanishes)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // Full refresh: unit normal gives speed sqrt(kBT/M), heat kBT/2.
    // Both variances lie outside the positive double range.
    const auto z = Vec3::zeros();
    const BathVerlet hot(2, 0x1p-500, 1000, 0x1p700);
    const auto a = hot.drift(z, z, z, Vec3::unit_x());
    EXPECT_DOUBLE_EQ(a.after.x(), 0x1p600);
    EXPECT_DOUBLE_EQ(a.heat, 0x1p699);
    const BathVerlet cold(0x1p800, 0x1p600, 0x1p800, 0x1p-600);
    const auto b = cold.drift(z, z, z, Vec3::unit_x());
    EXPECT_DOUBLE_EQ(b.after.x(), 0x1p-600);
    EXPECT_DOUBLE_EQ(b.heat, 0x1p-601);
}

TEST(BathVerlet, DriftResolvesSmallHeatAgainstLargeKineticEnergy)
{
    // A single ulp changes K by 3/2 + 2^-53. Subtracting rounded energies would give 2.
    const BathVerlet step(1, 1, 1000, 1);
    const auto z = Vec3::zeros();
    const double v = 0x1.8p26;
    const auto r = step.drift(z, {v, 0, 0}, z, {v + 0x1p-26, 0, 0});
    EXPECT_DOUBLE_EQ(r.heat, 1.5);
    EXPECT_DOUBLE_EQ(r.impulse.x(), 0x1p-26);
    // Moving the large velocity from x to z leaves only the new y energy.
    const auto swap = step.drift(z, {0x1p100, 0, 0}, z, {0, 1, 0x1p100});
    EXPECT_DOUBLE_EQ(swap.heat, 0.5);
    // Even the x contribution alone rounds to -2^69 if the tiny remaining speed is lost.
    const BathVerlet heavy(1, 0x1p70, 1000, 0x1p70);
    const auto partial = heavy.drift(z, {1, 0, 0}, z, {0x1p-35, 1, 0});
    EXPECT_DOUBLE_EQ(partial.heat, 0.5);
}

TEST(BathVerlet, DriftKeepsHeatSmallerThanTheRoundingErrorOfOneSquaredSpeed)
{
    // Rotating the large speed costs no energy. Its square has a 2^120 tail,
    // also large enough to obscure the new unit y speed in a single correction.
    const BathVerlet step(1, 1, 1000, 1);
    const double speed = 0x1p100 + 0x1p60;
    const auto r = step.drift(Vec3::zeros(), {speed, 0, 0}, Vec3::zeros(), {0, 1, speed});
    EXPECT_DOUBLE_EQ(r.heat, 0.5);
}

TEST(BathVerlet, DriftRejectsNonfiniteDataEvenWithoutFriction)
{
    const BathVerlet step(1, 1, 0, 0);
    const auto z = Vec3::zeros();
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        const Vec3 invalid{0, bad, 0};
        EXPECT_THROW((void)step.drift(invalid, z, z, z), std::invalid_argument);
        EXPECT_THROW((void)step.drift(z, invalid, z, z), std::invalid_argument);
        EXPECT_THROW((void)step.drift(z, z, invalid, z), std::invalid_argument);
        EXPECT_THROW((void)step.drift(z, z, z, invalid), std::invalid_argument);
    }
}

TEST(BathVerlet, DriftRejectsOverflowInTheStagesAndExchange)
{
    const BathVerlet step(2, 1, 1000, 4);
    const auto z = Vec3::zeros();
    const Vec3 high{0, 0, largest};
    EXPECT_THROW((void)step.drift(z, high, high, z), std::invalid_argument);
    EXPECT_THROW((void)step.drift(high, high, z, z), std::invalid_argument);
    EXPECT_THROW((void)step.drift(z, z, z, high), std::invalid_argument);
    EXPECT_THROW((void)step.drift(high, z, z, high * 0.5), std::invalid_argument);
    EXPECT_THROW((void)step.drift(z, {0x1p600, 0, 0}, z, z), std::invalid_argument);
    const BathVerlet heavy(1, 4, 1000, 4);
    EXPECT_THROW((void)heavy.drift(z, high * 0.25, z, high * -0.25), std::invalid_argument);
}

TEST(BathVerlet, DriftRejectsAnUnrepresentableImpulseEvenWhenHeatIsResolved)
{
    // Deterministic cooling removes both components. The x impulse is below the smallest double.
    const BathVerlet step(1, .25, 1000, 0);
    const auto z = Vec3::zeros();
    EXPECT_THROW((void)step.drift(z, {smallest, 1, 0}, z, z), std::invalid_argument);
}

TEST(BathVerlet, FinishUsesTheRecomputedForceForOneHalfKick)
{
    const BathVerlet step(0.5, 2, 2 * std::numbers::ln2, 6);
    expect_vector(step.finish({4, -2, -0.5}, {-4, 16, 0}), {3.5, 0, -0.5});
}

TEST(BathVerlet, FinishRejectsNonfiniteInputsAndOverflow)
{
    const BathVerlet step(2, 1, 0, 0);
    const Vec3 bad{std::numeric_limits<double>::quiet_NaN(), 0, 0};
    EXPECT_THROW((void)step.finish(bad, Vec3::zeros()), std::invalid_argument);
    EXPECT_THROW((void)step.finish(Vec3::zeros(), bad), std::invalid_argument);
    EXPECT_THROW((void)step.finish({largest, 0, 0}, {largest, 0, 0}), std::invalid_argument);
}

} // namespace
