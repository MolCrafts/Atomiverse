#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/ea_adc.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

using ATV::cpu::scf::internal::EaAdc;

TEST(EaAdc, ApplyUsesSymmetricParticleExchange)
{
    EaAdc::Tensor g = xt::zeros<double>({3, 3, 2, 1});
    g(1, 1, 1, 0) = 1;
    EaAdc op(g, xt::zeros<double>({1, 1, 2, 2}), {-1, 1, 2});
    double x[12] = {1};
    double y[12];
    x[6 + 3] = 1;
    op.apply(x, y, 2);
    EXPECT_DOUBLE_EQ(y[3], (1 + std::sqrt(3.0)) / 2);
    EXPECT_DOUBLE_EQ(y[4], (1 - std::sqrt(3.0)) / 2);
    EXPECT_DOUBLE_EQ(y[6], y[3]);
    EXPECT_DOUBLE_EQ(y[9], 4);
}

TEST(EaAdc, StrengthsIncludeExchangeInOccupiedTransition)
{
    EaAdc::Tensor t = xt::zeros<double>({2, 2, 2, 2});
    t(0, 1, 0, 1) = t(1, 0, 1, 0) = 0.3;
    EaAdc op(xt::zeros<double>({4, 4, 2, 2}), t, {-2, -1, 1, 2});
    EaAdc::Matrix y = xt::zeros<double>({1, 10});
    y(0, 7) = 1 / std::numbers::sqrt2;
    y(0, 8) = -y(0, 7);
    // S acts by sqrt(3) on the antisymmetric pair. Spin sum cancels 1/2.
    EXPECT_NEAR(op.strengths(y)[0], 0.27, 1e-14);
}

TEST(EaAdc, SolveRetainsNegativeRootsAndSatelliteBeyondSingles)
{
    EaAdc op(xt::zeros<double>({3, 3, 2, 1}), xt::zeros<double>({1, 1, 2, 2}), {-2, -1, 1});
    auto r = op.solve(3);
    EXPECT_DOUBLE_EQ(r.energy_ev[0], -ATV::units::kHartreeInEv);
    EXPECT_DOUBLE_EQ(r.energy_ev[1], 0);
    EXPECT_DOUBLE_EQ(r.energy_ev[2], ATV::units::kHartreeInEv);
    EXPECT_EQ(r.spec_factor, (std::vector<double>{2, 0, 2}));
}

TEST(EaAdc, SolveSeedsIterativeSpaceBeyondVirtualCount)
{
    EaAdc op(xt::zeros<double>({10, 10, 5, 5}), xt::zeros<double>({5, 5, 5, 5}), {-6, -5, -4, -3, -2, -1, 1, 2, 3, 4});
    auto r = op.solve(6);
    ASSERT_EQ(r.energy_ev.size(), 6u);
    EXPECT_DOUBLE_EQ(r.energy_ev.front(), -ATV::units::kHartreeInEv);
    EXPECT_DOUBLE_EQ(r.energy_ev[1], 0);
}
