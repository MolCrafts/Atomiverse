#include "atomiverse/cpu/scf/internal/ea_adc3.h"
#include <gtest/gtest.h>
#include <numbers>

using ATV::cpu::scf::internal::EaAdc3;
using ATV::cpu::scf::internal::MoBlocks;

namespace
{
class EaAdc3Test : public ::testing::Test
{
  protected:
    MoBlocks g{xt::zeros<double>({1, 1, 2, 2}), xt::zeros<double>({1, 2, 2, 1}), xt::zeros<double>({1, 2, 1, 1}),
               xt::zeros<double>({1, 2, 2, 2}), xt::zeros<double>({1, 1, 1, 1}), xt::zeros<double>({2, 2, 2, 2}),
               xt::zeros<double>({2, 2}),       xt::zeros<double>({2, 2})};
    EaAdc3::Tensor t = xt::zeros<double>({1, 1, 2, 2});
};
} // namespace

TEST_F(EaAdc3Test, ApplyCouplingIsSymmetricInExchangeMetric)
{
    g.ovvv(0, 1, 0, 0) = 1;
    EaAdc3 op(g, t, {-1, 1, 2});
    const auto y = op.apply({1, 0, 0, 0, 0, 0});
    // S on the unit pair (0,1) gives (1 ± sqrt(3))/2.
    EXPECT_NEAR(y[3], (1 + std::numbers::sqrt3) / 2, 1e-14);
    EXPECT_NEAR(y[4], (1 - std::numbers::sqrt3) / 2, 1e-14);
    EXPECT_DOUBLE_EQ(op.apply({0, 0, 0, 1, 0, 0})[0], y[3]);
}

TEST_F(EaAdc3Test, ApplyCombinesParticleLadderAndBothHoleInteractions)
{
    g.direct(1, 1) = 1;
    g.exchange(0, 0) = 0.25;
    g.vvvv(1, 0, 0, 1) = g.vvvv(0, 1, 1, 0) = 0.3;
    EaAdc3 op(g, t, {-1, 1, 2});
    const auto y = op.apply({0, 0, 0, 1, 0, 0});
    // S J_y S projects onto particle 1 with square (1+sqrt(3))/2 squared
    // and off-diagonal -1/2. The orbital gap is 4 Ha.
    EXPECT_NEAR(y[3], 4 - 0.25 + 1 + std::numbers::sqrt3 / 2, 1e-14);
    EXPECT_NEAR(y[4], 0.3 - 0.5, 1e-14);
    EXPECT_DOUBLE_EQ(op.apply({0, 0, 1, 0, 0, 0})[2], 3 - 2 * 0.25);
}

TEST_F(EaAdc3Test, StrengthsIncludeSpinSumAndEqualParticlePairs)
{
    t(0, 0, 0, 0) = 0.25;
    EaAdc3 op(g, t, {-1, 1, 2});
    // With no interaction corrections, the occupied transition is -t
    // and the virtual transition is 1-t²/2.
    const auto p = op.strengths({{0, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 0, 0}});
    EXPECT_DOUBLE_EQ(p[0], 0.125);
    EXPECT_DOUBLE_EQ(p[1], 2. * (1. - 1. / 32) * (1. - 1. / 32));
}
