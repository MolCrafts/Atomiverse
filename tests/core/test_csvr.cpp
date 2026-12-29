/// @file tests/core/test_csvr.cpp
/// @brief Unit tests of the free functions of core/csvr.h: the per-step
///        random draw `md::csvr_noise` and the velocity scale
///        `md::csvr_alpha2` (Bussi CSVR, LAMMPS `resamplekin`).

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/csvr.h"
#include "core/csvr_helpers.h"

TEST(Csvr, CsvrNoiseIsPureFunctionOfSeedStepAndDof)
{
    const auto a = ATV::md::csvr_noise(7u, 123, 40);
    const auto b = ATV::md::csvr_noise(7u, 123, 40);
    EXPECT_EQ(a.r1, b.r1);
    EXPECT_EQ(a.sum_sq, b.sum_sq);
    const auto c = ATV::md::csvr_noise(8u, 123, 40);
    const auto d = ATV::md::csvr_noise(7u, 124, 40);
    EXPECT_NE(a.r1, c.r1);
    EXPECT_NE(a.r1, d.r1);
}

TEST(Csvr, CsvrNoiseMomentsMatchNormalAndChiSquared)
{
    // N_f − 1 = 1 (one normal²), 2 (even), 3 (odd) and 59 (Γ path).
    constexpr int kDraws = 40000;
    for (int n_dof : {2, 3, 4, 60})
    {
        SCOPED_TRACE(n_dof);
        const double k = n_dof - 1;
        double s1 = 0;
        double s2 = 0;
        double q1 = 0;
        double q2 = 0;
        for (int step = 0; step < kDraws; ++step)
        {
            const auto z = ATV::md::csvr_noise(1234u, step, n_dof);
            s1 += z.r1;
            s2 += z.r1 * z.r1;
            q1 += z.sum_sq;
            q2 += z.sum_sq * z.sum_sq;
        }
        const double mean_r = s1 / kDraws;
        const double var_r = s2 / kDraws - mean_r * mean_r;
        const double mean_q = q1 / kDraws;
        const double var_q = q2 / kDraws - mean_q * mean_q;
        // 5σ bands of the sample mean / variance.
        EXPECT_NEAR(mean_r, 0.0, 5.0 / std::sqrt(kDraws));
        EXPECT_NEAR(var_r, 1.0, 5.0 * std::sqrt(2.0 / kDraws));
        EXPECT_NEAR(mean_q, k, 5.0 * std::sqrt(2.0 * k / kDraws));
        // Var of the sample variance of χ²(k): (μ4 − σ⁴)/n, μ4 = 12k(k+4).
        const double sd_var = std::sqrt((12.0 * k * (k + 4.0) - 4.0 * k * k) / kDraws);
        EXPECT_NEAR(var_q, 2.0 * k, 5.0 * sd_var);
    }
}

TEST(Csvr, CsvrAlpha2MatchesLimitsOfCouplingTime)
{
    const ATV::md::CsvrNoise z{0.3, 8.5};
    // τ → ∞: no coupling (c1 = 1, c2 = 0 exactly).
    EXPECT_DOUBLE_EQ(ATV::md::csvr_alpha2(2.0, 3.0, 10.0, 1.0, 1e300, z), 1.0);
    // Weak coupling: α² − 1 is dominated by the cross term 2 R₁ √(c1 c2).
    const double c2 = (1.0 - std::exp(-1e-8)) * 3.0 / 2.0 / 10.0;
    EXPECT_NEAR(ATV::md::csvr_alpha2(2.0, 3.0, 10.0, 1.0, 1e8, z) - 1.0, 2.0 * 0.3 * std::sqrt(c2),
                1e-3 * 2.0 * 0.3 * std::sqrt(c2));
    // τ → 0: K_new = K̄ (R₁² + Σ R²) / N_f.
    EXPECT_NEAR(ATV::md::csvr_alpha2(2.0, 3.0, 10.0, 1.0, 1e-9, z), 3.0 * (0.09 + 8.5) / 10.0 / 2.0, 1e-12);
}

TEST(Csvr, CsvrAlpha2MatchesShiftedGaussianNorm)
{
    for (const auto& draw : atv_test::csvr_cases)
        draw.check(draw.alpha2());
}
