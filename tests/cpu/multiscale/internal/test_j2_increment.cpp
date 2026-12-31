/// @file cpu/multiscale/internal/test_j2_increment.cpp
/// @brief Closed-form point responses for isotropic linear hardening.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/internal/j2_increment.h"
#include "extended_precision.h"

namespace
{
using ATV::cpu::multiscale::internal::J2History;
using ATV::cpu::multiscale::internal::J2Increment;
using ATV::cpu::multiscale::internal::J2Tensor;

constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr double maximum = std::numeric_limits<double>::max();
constexpr J2Tensor loaded{1. / 128};
constexpr J2History prior{{1. / 512, -1. / 1024, -1. / 1024}, 1. / 512};

TEST(J2Increment, ConstructorRejectsInvalidMaterial)
{
    for (double value : {0., -1., nan_value, std::numeric_limits<double>::infinity()})
    {
        EXPECT_THROW(J2Increment(value, 0, 1, 1), std::invalid_argument);
        EXPECT_THROW(J2Increment(1, 0, value, 1), std::invalid_argument);
        EXPECT_THROW(J2Increment(1, 0, 1, value), std::invalid_argument);
    }
    for (double nu : {-1., 0.5, nan_value})
        EXPECT_THROW(J2Increment(1, nu, 1, 1), std::invalid_argument);
    EXPECT_THROW(J2Increment(maximum, 0, 1, 1), std::invalid_argument);
    EXPECT_THROW(J2Increment(std::numeric_limits<double>::denorm_min(), 0, 1, 1), std::invalid_argument);
}

TEST(J2Increment, TrialSeparatesStoredEnergyDissipationAndTimeDiscretization)
{
    // For uniaxial strain x and ν=0, σxx=8(x-p), σyy=σzz=4p.
    // First yield gives p=α=(8x-Y)/(12+H). The initial state is stress free.
    const auto point = J2Increment(8, 0, 1. / 32, 4).trial({}, loaded, {});
    EXPECT_DOUBLE_EQ(point.history.alpha, prior.alpha);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(point.history.plastic[i], prior.plastic[i], 2e-18);
    EXPECT_DOUBLE_EQ(point.stress[0], 3. / 64);
    EXPECT_DOUBLE_EQ(point.stress[1], 1. / 128);
    EXPECT_DOUBLE_EQ(point.stress[2], 1. / 128);
    EXPECT_DOUBLE_EQ(point.energy.elastic, 19. / 131072);
    EXPECT_DOUBLE_EQ(point.energy.hardening, 1. / 131072);
    EXPECT_DOUBLE_EQ(point.energy.yield_loss, 1. / 16384);
    EXPECT_DOUBLE_EQ(point.energy.elastic_remainder, 19. / 131072);
    EXPECT_DOUBLE_EQ(point.energy.hardening_remainder, 1. / 131072);
    EXPECT_DOUBLE_EQ(point.energy.work, 3. / 8192);
}

TEST(J2Increment, TrialKeepsPlasticStrainOnElasticUnloading)
{
    // An axial release of 1/512 lowers σxx by 1/64. Work is signed.
    const auto point = J2Increment(8, 0, 1. / 32, 4).trial(loaded, {3. / 512}, prior);
    EXPECT_EQ(point.history.alpha, prior.alpha);
    EXPECT_EQ(point.history.plastic, prior.plastic);
    EXPECT_DOUBLE_EQ(point.stress[0], 1. / 32);
    EXPECT_DOUBLE_EQ(point.energy.work, -1. / 16384);
    EXPECT_DOUBLE_EQ(point.energy.elastic_remainder, 1. / 65536);
    EXPECT_EQ(point.energy.hardening_remainder, 0);
    EXPECT_EQ(point.energy.yield_loss, 0);
}

TEST(J2Increment, TrialAccumulatesEquivalentStrainOnReverseFlow)
{
    // Reverse loading solves 12p - 8x = Y + Hα with p+α fixed at 1/256.
    const J2Increment law(8, 0, 1. / 32, 4);
    auto input = prior;
    const auto point = law.trial({3. / 512}, {-1. / 256}, input);
    EXPECT_EQ(input.plastic, prior.plastic);
    EXPECT_EQ(input.alpha, prior.alpha);
    EXPECT_DOUBLE_EQ(point.history.plastic[0], 1. / 1024);
    EXPECT_DOUBLE_EQ(point.history.alpha, 3. / 1024);
    EXPECT_DOUBLE_EQ(point.stress[0], -5. / 128);
    EXPECT_DOUBLE_EQ(point.stress[1], 1. / 256);
    EXPECT_DOUBLE_EQ(point.energy.elastic, 51. / 524288);
    EXPECT_DOUBLE_EQ(point.energy.hardening, 9. / 524288);
    EXPECT_DOUBLE_EQ(point.energy.yield_loss, 1. / 32768);
    EXPECT_DOUBLE_EQ(point.energy.elastic_remainder, 163. / 524288);
    EXPECT_DOUBLE_EQ(point.energy.hardening_remainder, 1. / 524288);
    EXPECT_DOUBLE_EQ(point.energy.work, 25. / 65536);
}

TEST(J2Increment, TrialPreservesHistoryAtRestOnTheYieldSurface)
{
    const auto point = J2Increment(8, 0, 1. / 32, 4).trial(loaded, loaded, prior);
    EXPECT_EQ(point.history.plastic, prior.plastic);
    EXPECT_EQ(point.history.alpha, prior.alpha);
    EXPECT_DOUBLE_EQ(point.stress[0], 3. / 64);
    EXPECT_EQ(point.energy.work, 0);
    EXPECT_EQ(point.energy.yield_loss, 0);
    EXPECT_EQ(point.energy.elastic_remainder, 0);
    EXPECT_EQ(point.energy.hardening_remainder, 0);
}

TEST(J2Increment, TrialCountsBothOffDiagonalShearEntries)
{
    // q = √3 |τ| and dεp_ij = sign(τ) √3 dα/2. Work is 2τε_ij.
    const double alpha = (std::numbers::sqrt3 / 16 - 1. / 32) / 16;
    const double tau = -(1. / 32 + 4 * alpha) / std::numbers::sqrt3;
    for (int i = 3; i < 6; ++i)
    {
        J2Tensor strain{};
        strain[i] = -1. / 128;
        const auto point = J2Increment(8, 0, 1. / 32, 4).trial({}, strain, {});
        EXPECT_DOUBLE_EQ(point.history.alpha, alpha);
        EXPECT_DOUBLE_EQ(point.history.plastic[i], -std::numbers::sqrt3 * alpha / 2);
        EXPECT_DOUBLE_EQ(point.stress[i], tau);
        EXPECT_DOUBLE_EQ(point.energy.work, -tau / 64);
        EXPECT_DOUBLE_EQ(point.energy.elastic, tau * tau / 8);
    }
}

TEST(J2Increment, TrialLeavesPureVolumeChangeElastic)
{
    // σ=K tr(ε) I, with K=8/3. Hydrostatic pressure does not affect yield.
    const auto point = J2Increment(8, 0, 1. / 32, 4).trial({}, {0.125, 0.125, 0.125}, {});
    EXPECT_EQ(point.history.plastic, J2Tensor{});
    EXPECT_EQ(point.history.alpha, 0);
    EXPECT_EQ(point.stress, (J2Tensor{1, 1, 1}));
    EXPECT_DOUBLE_EQ(point.energy.elastic, 3. / 16);
    EXPECT_DOUBLE_EQ(point.energy.work, 3. / 8);
}

TEST(J2Increment, TrialRetainsWorkBetweenOpposingShears)
{
    // Equal large shear stresses do opposite work. Only 2τxy Δεxy=16 survives.
    const auto point = J2Increment(8, 0, 0x1p85, 4).trial({0, 0, 0, 0, 0, 0x1p76}, {0, 0, 0, 1, 0x1p75, 0x1p75}, {});
    EXPECT_EQ(point.energy.work, 16);
}

TEST(J2Increment, TrialResolvesAnIncrementBelowTheInitialTracePrecision)
{
    // At ν=0, an independent transverse increment d contributes E d²/2.
    const auto point = J2Increment(8, 0, 10, 4).trial({1}, {1, 0x1p-80}, {});
    EXPECT_DOUBLE_EQ(point.stress[1], 0x1p-77);
    EXPECT_DOUBLE_EQ(point.energy.work, 0x1p-157);
    EXPECT_DOUBLE_EQ(point.energy.elastic_remainder, 0x1p-158);
}

TEST(J2Increment, TrialSuperposesPressureWithoutDrivingFlow)
{
    // A hydrostatic increment leaves the equivalent stress sqrt(3) |tau| unchanged.
    const J2Increment law(1, .34, 1e-4, .05);
    const double shear = 7.74e-5;
    const auto point = law.trial({}, {.011, .011, .011, shear}, {});
    const double increment = (std::numbers::sqrt3 * shear / 1.34 - 1e-4) / (1.5 / 1.34 + .05);
    EXPECT_NEAR(point.history.alpha, increment, 1e-19);
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(point.history.plastic[i], 0);
}

TEST(J2Increment, TrialRetainsSmallVolumeChangesOnRestart)
{
    // Two equal and opposite normal strains leave exactly the middle strain in the trace.
    constexpr double nu = .4999999999;
    const J2Increment law(.81, nu, 10, .0405);
    const J2Tensor strain{.01, 0x1p-62, -.01};
    const auto point = law.trial({}, strain, {});
    const double expected = .81 / (1 + nu) * (.01 + nu * strain[1] / (1 - 2 * nu));
    EXPECT_DOUBLE_EQ(point.stress[0], expected);
    EXPECT_EQ(law.trial(strain, strain, point.history).stress, point.stress);
}

TEST(J2Increment, TrialReversesThroughZeroPlasticStrain)
{
    // Reverse yield with p=0 and alpha=2/512 occurs at 8x=-(1/32+4*2/512).
    const J2Increment law(8, 0, 1. / 32, 4);
    const auto first = law.trial({}, loaded, {});
    const auto next = law.trial(loaded, {-3. / 512}, first.history);
    EXPECT_NEAR(next.history.alpha, 1. / 256, 4e-18);
    for (double value : next.history.plastic)
        EXPECT_NEAR(value, 0, 4e-18);
}

TEST(J2Increment, TrialRejectsInadmissibleRestart)
{
    const J2Increment law(8, 0, 1. / 32, 4);
    EXPECT_THROW((void)law.trial(loaded, {}, {}), std::invalid_argument);
    EXPECT_THROW((void)law.trial(loaded, loaded, {}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {}, {{}, -1}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {}, {{1e-24}, 1e-24}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {}, {{0, 0, 0, 1e-24}, 1e-24}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {}, {{0, 0, 0, 0, 0, 1e-200}, 0}), std::invalid_argument);
}

TEST(J2Increment, TrialRejectsFlowWhoseYieldStressCannotBeRecovered)
{
    // The elastic strain on the yield surface is below one ulp of the total strain.
    // A stored plastic strain equal to the total would restart with zero stress.
    const J2Increment law(1, 0, 1e-19, 1e-19);
    EXPECT_THROW((void)law.trial({}, {1, -0.5, -0.5}, {}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {0, 0, 0, 1}, {}), std::invalid_argument);
}

TEST(J2Increment, TrialRejectsNonfiniteState)
{
    const J2Increment law(8, 0, 1. / 32, 4);
    EXPECT_THROW((void)law.trial({nan_value}, {}, {}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {nan_value}, {}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {}, {{nan_value}, 0}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {}, {{}, nan_value}), std::invalid_argument);
}

TEST(J2Increment, TrialRejectsFlowBelowTheResolutionOfAccumulatedStrain)
{
    // Prior reversals left zero plastic strain and a path length of 1/2.
    // Δα = 1.5/(1.5 E + 1) rounds away, yet the trial stress is twice the strength.
    constexpr double modulus = 0x1p55;
    const J2Increment law(modulus, 0, 1, 1);
    EXPECT_THROW((void)law.trial({}, {3 / modulus}, {{}, .5}), std::invalid_argument);

    // At E=2^53 the increment is about 4/3 ulp. Rounding to one ulp
    // would undercount a quarter of the plastic dissipation.
    const J2Increment coarse(0x1p53, 0, 1, 1);
    EXPECT_THROW((void)coarse.trial({}, {3.5 / 0x1p53}, {{}, .5}), std::invalid_argument);
}

TEST(J2Increment, TrialRejectsShearStressBelowTheStorageRange)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // A resolved normal stress cannot mask a nonzero shear stress of 2^-1090.
    const J2Increment law(0x1p-1000, 0, 1, 1);
    const J2Tensor strain{1, 0, 0, 0x1p-90};
    EXPECT_THROW((void)law.trial({}, strain, {}), std::invalid_argument);
    EXPECT_THROW((void)law.trial(strain, strain, {}), std::invalid_argument);
}

TEST(J2Increment, TrialRequiresARepresentableStressBeforeUnloading)
{
    // Hydrostatic pressure E x / (1 - 2ν) exceeds the stress range even
    // though the energy of unloading to a stress-free point would fit.
    const J2Increment law(3e307, .45, 1, 1);
    EXPECT_THROW((void)law.trial({.61, .61, .61}, {}, {}), std::invalid_argument);
}

TEST(J2Increment, TrialRejectsUnrepresentableEnergy)
{
    const J2Increment law(8, 0, 1. / 32, 4);
    EXPECT_THROW((void)law.trial({}, {0x1p-600}, {}), std::invalid_argument);
    EXPECT_THROW((void)law.trial({}, {0x1p600, 0x1p600, 0x1p600}, {}), std::invalid_argument);
}
} // namespace
