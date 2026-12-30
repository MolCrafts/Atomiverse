#include <gtest/gtest.h>

#include "atomiverse/cpu/vibration/internal/acoustic_sum_rule.h"

#include <array>

using ATV::cpu::vib::internal::AcousticSumRule;

TEST(AcousticSumRule, ProjectRemovesSingleSiteCurvature)
{
    xt::xtensor<double, 2> h = {{1., 2., 3.}, {2., 5., 7.}, {3., 7., 9.}};
    std::array<double, 9> scratch{};
    AcousticSumRule::project(h, scratch.data());
    for (double x : h)
    {
        EXPECT_EQ(x, 0.);
    }
}

TEST(AcousticSumRule, ProjectCentersBothAxesOfRankOneCurvature)
{
    // P vvᵀ P = (Pv)(Pv)ᵀ. The three site means by axis are (2, 4, -1).
    constexpr std::array<double, 9> v{0, 5, 1, 2, 1, -1, 4, 6, -3};
    constexpr std::array<double, 9> centered{-2, 1, 2, 0, -3, 0, 2, 2, -2};
    xt::xtensor<double, 2> h = xt::zeros<double>({9, 9});
    std::array<double, 27> scratch{};
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 9; ++j)
        {
            h(i, j) = v[i] * v[j];
        }
    }
    AcousticSumRule::project(h, scratch.data());
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 9; ++j)
        {
            EXPECT_DOUBLE_EQ(h(i, j), centered[i] * centered[j]);
        }
    }
}

TEST(AcousticSumRule, ProjectPreservesSpringRingAndIsIdempotent)
{
    // Four-site ring with vector springs k=2 and on-site curvature delta.
    // L kills translations already, so P(L + delta I)P = L + delta P.
    constexpr std::array<double, 4> ring{4, -2, 0, -2};
    std::array<double, 36> scratch{};
    for (double delta : {0., 0.5})
    {
        xt::xtensor<double, 2> h = xt::zeros<double>({12, 12});
        for (int i = 0; i < 12; ++i)
        {
            for (int j = i % 3; j < 12; j += 3)
            {
                h(i, j) = ring[((j - i + 12) / 3) % 4] + (i == j ? delta : 0.);
            }
        }
        for (int pass = 0; pass < 2; ++pass)
        {
            AcousticSumRule::project(h, scratch.data());
            for (int i = 0; i < 12; ++i)
            {
                for (int j = 0; j < 12; ++j)
                {
                    const double projected = ring[((j - i + 12) / 3) % 4] + (i == j ? delta : 0.) - delta / 4;
                    EXPECT_EQ(h(i, j), i % 3 == j % 3 ? projected : 0.);
                }
            }
        }
    }
}
