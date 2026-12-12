#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include <gtest/gtest.h>

using ATV::cpu::linalg::RealMatrix;

TEST(KDiis, KPointHistoryDepthMustBePositive) {
    using ATV::cpu::gpw::internal::KDiis;
    EXPECT_THROW((KDiis(0, {1.0})), std::invalid_argument);
    EXPECT_THROW((KDiis(-1, {1.0})), std::invalid_argument);
}

TEST(KDiis, KPointReductionIsExplicitAndChangesCoefficients) {
    using ATV::cpu::gpw::internal::KDiis;
    using ATV::cpu::linalg::CplxMatrix;
    int reductions = 0;
    KDiis local(2, {1.0});
    KDiis distributed(2, {1.0}, [&](double* block, int count) {
        ++reductions;
        ASSERT_EQ(count, 4); // residual block only, no constraint row
        EXPECT_DOUBLE_EQ(block[0], 4.0);
        EXPECT_DOUBLE_EQ(block[3], 1.0);
        block[3] += 3.0; // another owner's independent residual contribution
    });
    const CplxMatrix h1 = {{1.0, 0.0}, {0.0, 2.0}};
    const CplxMatrix h2 = {{3.0, 0.0}, {0.0, 4.0}};
    const CplxMatrix e1 = {{2.0, 0.0}, {0.0, 0.0}};
    const CplxMatrix e2 = {{0.0, 0.0}, {0.0, 1.0}};
    local.step({h1}, {e1});
    distributed.step({h1}, {e1});
    EXPECT_EQ(reductions, 0);
    const auto a = local.step({h2}, {e2});
    const auto b = distributed.step({h2}, {e2});
    EXPECT_EQ(reductions, 1);
    EXPECT_NEAR(a[0](0, 0).real(), 2.6, 1e-14);
    EXPECT_NEAR(b[0](0, 0).real(), 2.0, 1e-14);
}

TEST(KDiis, SignedQuadratureWeightsGiveANonnegativeResidualMetric) {
    using ATV::cpu::gpw::internal::KDiis;
    using ATV::cpu::linalg::CplxMatrix;
    const CplxMatrix zero = xt::zeros<std::complex<double>>({1, 1});
    const CplxMatrix one = xt::ones<std::complex<double>>({1, 1});
    const CplxMatrix four = 4.0 * one;
    KDiis diis(2, {-0.5, 1.5});

    // Minimize 0.5 c1² + 1.5 c2² with c1+c2=1: c2=1/4.
    diis.step({zero, zero}, {one, zero});
    const auto mixed = diis.step({four, four}, {zero, one});
    for (const auto& h : mixed)
        EXPECT_NEAR(h(0, 0).real(), 1.0, 1e-14);
}
