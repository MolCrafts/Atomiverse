/// @file tests/cpu/multiscale/internal/test_clamped_balance.cpp
#include "atomiverse/cpu/multiscale/internal/clamped_balance.h"

#include <array>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::clamped_balance;
using ATV::cpu::multiscale::internal::SiteChange;
using ATV::cpu::multiscale::internal::Support;

void expect_vector(const Vec3& actual, const Vec3& expected)
{
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(actual[d], expected[d]) << "component " << d;
}

TEST(ClampedBalance, ClampedBalanceSeparatesReactionsAndReportsNonzeroResidualsAfterSwappingEnds)
{
    // For M=2 the free site's kinetic energy goes from 14 to 17.
    // Fixed sites gain 5/4 in potential energy and the free site loses 3/2.
    // Each reaction impulse is the negative sum of both endpoint forces divided by four.
    std::array sites{SiteChange{Support::left, {}, {}, {}, {2, -4, 6}, {6, 0, -2}, 3.5},
                     SiteChange{Support::left, {}, {}, {}, {1, 2, -3}, {-2, 3, 4}, -.25},
                     SiteChange{Support::free, {.75, -.5, 1}, {1, -2, 3}, {4, 0, -1}, {2, -1, -5}, {-5, 2, -10}, -1.5},
                     SiteChange{Support::right, {}, {}, {}, {-5, 3, 2}, {1, -5, 8}, -2}};
    for (int side : {0, 1})
    {
        const auto b = clamped_balance(sites, .5, 2, -1.25, {2, -2, .75});
        EXPECT_EQ(b.kinetic_change, 3);
        EXPECT_EQ(b.potential_change, -.25);
        expect_vector(b.momentum_change, {6, 4, -8});
        expect_vector(b.reaction_before[side], {-3, 2, -3});
        expect_vector(b.reaction_after[side], {-4, -3, -2});
        expect_vector(b.impulse[side], {-1.75, -.25, -1.25});
        expect_vector(b.reaction_before[1 - side], {5, -3, -2});
        expect_vector(b.reaction_after[1 - side], {-1, 5, -8});
        expect_vector(b.impulse[1 - side], {1, .5, -2.5});
        EXPECT_EQ(b.energy_residual, 4);
        expect_vector(b.momentum_residual, {4.75, 5.75, -5});
        sites[0].support = sites[1].support = Support::right;
        sites[3].support = Support::left;
    }
}

TEST(ClampedBalance, ClampedBalancePreservesAnUnforcedStationarySite)
{
    const std::array sites{SiteChange{}};
    const auto b = clamped_balance(sites, 1, 1, 0, {});
    EXPECT_EQ(b.kinetic_change, 0);
    EXPECT_EQ(b.potential_change, 0);
    EXPECT_EQ(b.energy_residual, 0);
    expect_vector(b.momentum_change, {});
    expect_vector(b.momentum_residual, {});
    for (int side : {0, 1})
    {
        expect_vector(b.reaction_before[side], {});
        expect_vector(b.reaction_after[side], {});
        expect_vector(b.impulse[side], {});
    }
}

TEST(ClampedBalance, ClampedBalanceResolvesAnUlpOfVelocityAgainstABulkDrift)
{
    // For v0 = a+h and v1 = a+2h, ΔK = a*h + 3h²/2. Subtracting
    // separately rounded squared speeds discards the second term.
    constexpr double a = 0x1p40;
    constexpr double h = 0x1p-12;
    const std::array sites{SiteChange{Support::free, {}, {a + h, 0, 0}, {a + 2 * h, 0, 0}, {}, {}, -0x1p28}};
    const auto b = clamped_balance(sites, 1, 1, 0, {});
    EXPECT_EQ(b.kinetic_change, 0x1p28 + 0x1.8p-24);
    EXPECT_EQ(b.energy_residual, 0x1.8p-24);
    expect_vector(b.momentum_change, {h, 0, 0});
    expect_vector(b.momentum_residual, {h, 0, 0});
}

TEST(ClampedBalance, ClampedBalanceResolvesSmallSpeedsAgainstLargeChangesAcrossAxesAndSites)
{
    // A speed a moves from x to y, leaving a unit x component.
    // Only that unit speed contributes to the kinetic energy change.
    constexpr double a = 0x1p70;
    std::array sites{SiteChange{Support::free, {}, {a, 0, 0}, {1, a, 0}, {}, {}, 0}, SiteChange{}};
    const auto rotated = clamped_balance(sites, 1, 1, 0, {});
    EXPECT_EQ(rotated.kinetic_change, .5);
    EXPECT_EQ(rotated.energy_residual, .5);

    // Transfer the speed a to another site on the same axis. The
    // momentum increments now cancel down to the same unit speed.
    sites[0].final_velocity.y() = 0;
    sites[1].final_velocity.x() = a;
    const auto exchanged = clamped_balance(sites, 1, 1, 0, {});
    EXPECT_EQ(exchanged.kinetic_change, .5);
    expect_vector(exchanged.momentum_change, {1, 0, 0});
    expect_vector(exchanged.momentum_residual, {1, 0, 0});
}

TEST(ClampedBalance, ClampedBalancePreservesMassProductRemaindersInBothResiduals)
{
    // M = 2^40+1. On x, Δv=M, v0+v1=2 and therefore ΔK=ΔP=M².
    // The exactly representable bath terms cancel all but the final +1.
    constexpr double a = 0x1p40;
    constexpr double m = a + 1;
    constexpr double bath = 0x1p80 + 0x1p41;
    const std::array sites{SiteChange{Support::free, {}, {1 - .5 * m, 0, 0}, {1 + .5 * m, 0, 0}, {}, {}, 0}};
    const auto b = clamped_balance(sites, 1, m, bath, {bath, 0, 0});
    EXPECT_EQ(b.energy_residual, 1);
    expect_vector(b.momentum_residual, {1, 0, 0});
}

TEST(ClampedBalance, ClampedBalanceRetainsSmallSiteChangesAndReactionsBetweenOppositeTerms)
{
    // The two large velocity changes cancel exactly in both K and P.
    // Only the central free site contributes, with |v|²=9 and M=2.
    constexpr double a = 0x1p80;
    const Vec3 v{a, -a, a};
    const Vec3 f{a, a, -a};
    const std::array sites{SiteChange{Support::left, {}, {}, {}, v, f, 0},
                           SiteChange{Support::left, {}, {}, {}, {2, -2, 3}, {-1, -3, 1}, 0},
                           SiteChange{Support::left, {}, {}, {}, v * -1, f * -1, 0},
                           SiteChange{Support::free, {}, {}, v, {}, {}, a},
                           SiteChange{Support::free, {}, {}, {1, 2, -2}, {}, {}, .25},
                           SiteChange{Support::free, {}, v, {}, {}, {}, -a}};
    const auto b = clamped_balance(sites, 2, 2, 0, {});
    EXPECT_EQ(b.kinetic_change, 9);
    EXPECT_EQ(b.potential_change, .25);
    expect_vector(b.momentum_change, {2, 4, -4});
    expect_vector(b.reaction_before[0], {-2, 2, -3});
    expect_vector(b.reaction_after[0], {1, 3, -1});
    expect_vector(b.impulse[0], {-1, 5, -4});
    expect_vector(b.impulse[1], {});
    EXPECT_EQ(b.energy_residual, 9.25);
    expect_vector(b.momentum_residual, {3, -1, 0});
}

TEST(ClampedBalance, ClampedBalanceCarriesSmallCorrectionsThroughTheResiduals)
{
    // The two large support impulses cancel. The bath supplies the
    // large site energy exactly, leaving the middle site's 1/4.
    constexpr double a = 0x1p80;
    const std::array sites{SiteChange{Support::left, {}, {}, {}, {a, 0, 0}, {a, 0, 0}, a},
                           SiteChange{Support::left, {}, {}, {}, {1, 0, 0}, {3, 0, 0}, .25},
                           SiteChange{Support::right, {}, {}, {}, {-a, 0, 0}, {-a, 0, 0}, 0}};
    const auto b = clamped_balance(sites, 1, 1, a, {});
    EXPECT_EQ(b.energy_residual, .25);
    expect_vector(b.momentum_residual, {2, 0, 0});
}

TEST(ClampedBalance, ClampedBalanceRejectsEmptyInputUnknownSupportsAndMovingClamps)
{
    EXPECT_THROW((void)clamped_balance({}, 1, 1, 0, {}), std::invalid_argument);
    std::array sites{SiteChange{}};
    sites[0].support = static_cast<Support>(3);
    EXPECT_THROW((void)clamped_balance(sites, 1, 1, 0, {}), std::invalid_argument);
    for (const auto side : {Support::left, Support::right})
    {
        sites[0].support = side;
        for (auto* field : {&sites[0].displacement, &sites[0].initial_velocity, &sites[0].final_velocity})
        {
            field->z() = std::numeric_limits<double>::min();
            EXPECT_THROW((void)clamped_balance(sites, 1, 1, 0, {}), std::invalid_argument);
            field->z() = 0;
        }
    }
}

TEST(ClampedBalance, ClampedBalanceRejectsInvalidScalesAndNonfiniteDataEvenOnFreeSites)
{
    std::array sites{SiteChange{}};
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    for (double x : {0., -1., inf, nan})
    {
        EXPECT_THROW((void)clamped_balance(sites, x, 1, 0, {}), std::invalid_argument);
        EXPECT_THROW((void)clamped_balance(sites, 1, x, 0, {}), std::invalid_argument);
    }
    for (double x : {-inf, nan})
    {
        EXPECT_THROW((void)clamped_balance(sites, 1, 1, x, {}), std::invalid_argument);
        EXPECT_THROW((void)clamped_balance(sites, 1, 1, 0, {0, x, 0}), std::invalid_argument);
        auto& s = sites[0];
        for (double* value : {&s.displacement.x(), &s.initial_velocity.y(), &s.final_velocity.z(), &s.initial_force.x(),
                              &s.final_force.y(), &s.potential_change})
        {
            *value = x;
            EXPECT_THROW((void)clamped_balance(sites, 1, 1, 0, {}), std::invalid_argument);
            *value = 0;
        }
    }
}

TEST(ClampedBalance, ClampedBalanceRejectsUnrepresentableChangesReactionsImpulsesAndResiduals)
{
    constexpr double a = std::numeric_limits<double>::max();
    std::array sites{SiteChange{}, SiteChange{}};
    sites[0].final_velocity = {a, 0, 0};
    EXPECT_THROW((void)clamped_balance(sites, 1, 1, 0, {}), std::invalid_argument);
    sites[0] = {Support::free, {}, {1, 0, 0}, {-1, 0, 0}, {}, {}, 0};
    EXPECT_THROW((void)clamped_balance(sites, 1, a, 0, {}), std::invalid_argument);
    sites[0] = {Support::left, {}, {}, {}, {a, 0, 0}, {a, 0, 0}, a};
    // h=1 is representable even though the unscaled force sum exceeds double range.
    const auto b = clamped_balance(sites, 1, 1, 0, {});
    expect_vector(b.impulse[0], {-a, 0, 0});
    EXPECT_THROW((void)clamped_balance(sites, 2, 1, 0, {}), std::invalid_argument);
    EXPECT_THROW((void)clamped_balance(sites, 1, 1, -a, {}), std::invalid_argument);
    EXPECT_THROW((void)clamped_balance(sites, 1, 1, 0, {-a, 0, 0}), std::invalid_argument);
    sites[1].potential_change = a;
    EXPECT_THROW((void)clamped_balance(sites, 1, 1, 0, {}), std::invalid_argument);
    sites[1] = {Support::left, {}, {}, {}, {a, 0, 0}, {}, 0};
    EXPECT_THROW((void)clamped_balance(sites, .25, 1, 0, {}), std::invalid_argument);
}

TEST(ClampedBalance, ClampedBalanceRetainsEnergyBelowTwoCancellingRoundingErrors)
{
    // The x energy transferred into z has a squared-speed rounding error larger than the y increment.
    const double speed = 0x1p100 + 0x1p60;
    const auto z = Vec3::zeros();
    const std::array sites{SiteChange{Support::free, z, {speed, 0, 0}, {0, 1, speed}, z, z, 0}};
    const auto result = clamped_balance(sites, 1, 1, 0, z);
    EXPECT_DOUBLE_EQ(result.kinetic_change, .5);
    EXPECT_DOUBLE_EQ(result.energy_residual, .5);
}

} // namespace
