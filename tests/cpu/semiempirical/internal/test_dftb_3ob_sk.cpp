#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::semiempirical::internal;
using ATV::cpu::linalg::RealMatrix;

TEST(Dftb3obSk, FillSkBlock3obTransposesWhenCarbonAndOxygenSwap)
{
    RealMatrix h = xt::zeros<double>({8, 8});
    RealMatrix s = h;
    RealMatrix rev = h;
    RealMatrix rs = h;
    const auto& c = element_3ob(6);
    const auto& o = element_3ob(8);
    fill_sk_block_3ob(c, o, 6, 8, 2.3, 0, 0, 2.3, h, s, 0, 4);
    fill_sk_block_3ob(o, c, 8, 6, -2.3, 0, 0, 2.3, rev, rs, 0, 4);
    EXPECT_NE(h(0, 5), -h(1, 4));
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            EXPECT_NEAR(h(i, j + 4), rev(j, i + 4), 1e-14);
            EXPECT_NEAR(s(i, j + 4), rs(j, i + 4), 1e-14);
        }
    }
}

TEST(Dftb3obSk, FillSkBlockDeriv3obMatchesBothSpDirections)
{
    RealMatrix h = xt::zeros<double>({8, 8});
    RealMatrix s = h;
    RealMatrix l = h;
    RealMatrix t = h;
    RealMatrix dh[3] = {h, h, h};
    RealMatrix ds[3] = {h, h, h};
    const auto& c = element_3ob(6);
    const auto& o = element_3ob(8);
    constexpr double r = 2.31;
    constexpr double d = 2e-5;
    fill_sk_block_deriv_3ob(c, o, 6, 8, r, 0, 0, r, dh, ds, 0, 4);
    fill_sk_block_3ob(c, o, 6, 8, r + d, 0, 0, r + d, h, s, 0, 4);
    fill_sk_block_3ob(c, o, 6, 8, r - d, 0, 0, r - d, l, t, 0, 4);
    for (int i : {0, 1})
    {
        int j = 5 - i;
        EXPECT_NEAR(dh[0](i, j), (h(i, j) - l(i, j)) / (2 * d), 1e-8);
        EXPECT_NEAR(ds[0](i, j), (s(i, j) - t(i, j)) / (2 * d), 1e-8);
    }
}

TEST(Dftb3obSk, SkCutoff3obIncludesHeteronuclearTaper)
{
    const auto& pair = pair_3ob(7, 1);
    EXPECT_DOUBLE_EQ(sk_cutoff_3ob(7, 1), pair.n_grid * pair.grid + 1.);
    EXPECT_GT(sk_cutoff_3ob(7, 1), sk_cutoff_3ob(1, 1));
}

TEST(ForceScratch3ob, FitsRequiresBothBasisAndOccupation)
{
    const ForceScratch3ob scratch(8, 3);
    EXPECT_TRUE(scratch.fits(8, 3));
    EXPECT_FALSE(scratch.fits(8, 4));
    EXPECT_FALSE(scratch.fits(6, 4));
}
