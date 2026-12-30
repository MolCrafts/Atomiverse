#include <gtest/gtest.h>

#include <numbers>

#include "atomiverse/cpu/finite_element/internal/j2_return.h"

using namespace ATV::cpu::fem::internal;

TEST(J2Return, RadialReturnKeepsHydrostaticLoadingElastic)
{
    // Hooke's law σ = K tr(ε) I, even at high pressure.
    const auto trial = radial_return({0.01, 0.01, 0.01, 0, 0, 0}, {}, 0, 100, 20, 1, 10);
    EXPECT_EQ(trial.stress, (Tensor{3, 3, 3, 0, 0, 0}));
    EXPECT_EQ(trial.plastic, Tensor{});
    EXPECT_EQ(trial.alpha, 0);
}

TEST(J2Return, RadialReturnUsesElasticTangentAtYield)
{
    // s=(2,-1,-1) gives q=3 exactly.
    const Tensor d{2, -1, -1, 0, 0, 0};
    const auto trial = radial_return(d, {}, 0, 1, 0.5, 3, 1);
    EXPECT_EQ(trial.stress, d);
    EXPECT_EQ(trial.alpha, 0);
    EXPECT_EQ(tangent_action(trial.tangent, d), d);
}

TEST(J2Return, RadialReturnPureShearSatisfiesConsistency)
{
    // With G=10, H=10 and τ_trial=2, q_trial=√3 |τ_trial|.
    const double increment = (2 * std::numbers::sqrt3 - 1) / 40;
    const auto trial = radial_return({0, 0, 0, 0.1, 0, 0}, {}, 0, 50, 10, 1, 10);
    EXPECT_NEAR(trial.alpha, increment, 1e-15);
    EXPECT_NEAR(trial.plastic[3], std::numbers::sqrt3 * increment / 2, 1e-15);
    EXPECT_NEAR(std::numbers::sqrt3 * trial.stress[3], 1 + 10 * increment, 1e-14);
}

TEST(J2Return, TangentActionSeparatesRadialAndTransverseDirections)
{
    // q_trial=6, Δα=1, b=1/2. Differentiating q_new=Y+Hα gives
    // radial eigenvalue 2GH/(3G+H)=1/2, transverse 2Gb=1.
    const Tensor d{2, -1, -1, 0, 0, 0};
    const auto trial = radial_return(d, {}, 0, 5, 1, 2, 1);
    EXPECT_NEAR(trial.plastic[0] + trial.plastic[1] + trial.plastic[2], 0, 1e-15);
    EXPECT_NEAR(trial.alpha, 1, 1e-15);
    const auto radial = tangent_action(trial.tangent, d);
    const Tensor perpendicular{0, 1, -1, 0, 0, 0};
    EXPECT_EQ(tangent_action(trial.tangent, perpendicular), perpendicular);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(radial[i], 0.5 * d[i], 1e-14);
}
