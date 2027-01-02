#include "../../../src/cpu/semiempirical/xtb_multipoles.h"
#include <gtest/gtest.h>

#include <numbers>

namespace
{
using namespace ATV::cpu::semiempirical::internal;

// Normalized primitives with exponent 1/2. The product distribution
// has independent Gaussian coordinates, variance 1/2 and fourth moment 3/4.
class MultipoleBlockTest : public ::testing::Test
{
  protected:
    const double norm = std::pow(std::numbers::pi, -0.75);
    const Gfn2Shell s{.l = 0, .n_prim = 1, .alpha = {0.5}, .coeff = {norm}, .min_alpha = 0.5};
    const Gfn2Shell p{.l = 1, .n_prim = 1, .alpha = {0.5}, .coeff = {norm * std::numbers::sqrt2}, .min_alpha = 0.5};
    const Gfn2Shell d{.l = 2, .n_prim = 1, .alpha = {0.5}, .coeff = {2 * norm / std::numbers::sqrt3}, .min_alpha = 0.5};
    const double origin[3]{};
};

TEST_F(MultipoleBlockTest, ContractPreservesOneCenterMoments)
{
    MultipoleBlock<false> block;
    block.contract(d, origin, d, origin, 0.);
    for (int i = 0; i < 5; ++i)
    {
        for (int j = 0; j < 5; ++j)
            EXPECT_NEAR(block.ao[i][j][0], i == j ? 1. : 0., 1e-14);
    }
    block.contract(s, origin, d, origin, 0.);
    for (int j = 0; j < 5; ++j)
        EXPECT_NEAR(block.ao[0][j][0], 0., 1e-14);
    // d_xy = 2xy times the s primitive.
    EXPECT_NEAR(block.ao[0][2][5], 0.5, 1e-14);
    block.contract(d, origin, p, origin, 0.);
    EXPECT_NEAR(block.ao[2][0][2], std::numbers::sqrt2 / 2, 1e-14);
}

TEST_F(MultipoleBlockTest, ContractDifferentiatesDisplacedMixedShells)
{
    // For s at (x,y,z) and d_xy at zero, the product is centered at
    // (x,y,z)/2. Divide out exp(-r²/4) to get S=xy/2,
    // D_x=y(1/2+x²/4), Q_xy=2(1/2+x²/4)(1/2+y²/4).
    const double a[] = {1., 2., -1.};
    const double e = std::exp(-1.5);
    MultipoleBlock<true> block;
    block.contract(s, a, d, origin, 6.);
    const auto& raw = block.ao[0][2];
    EXPECT_NEAR(raw[0], e, 1e-14);
    EXPECT_NEAR(raw[1], 1.5 * e, 1e-14);
    EXPECT_NEAR(raw[5], 2.25 * e, 1e-14);
    EXPECT_NEAR(raw[10], 0.5 * e, 1e-14);
    EXPECT_NEAR(raw[13], 0.25 * e, 1e-14);
    EXPECT_NEAR(raw[26], -0.75 * e, 1e-14);
    EXPECT_NEAR(raw[27], 1.125 * e, 1e-14);
    block.contract(d, origin, s, a, 6.);
    EXPECT_NEAR(block.ao[2][0][10], -0.5 * e, 1e-14);
    EXPECT_NEAR(block.ao[2][0][13], 0.75 * e, 1e-14);
}

TEST_F(MultipoleBlockTest, ContractDifferentiatesDisplacedCartesianShells)
{
    // For p_x at (x,y,0) and p_y at zero, divide out exp(-r²/4).
    // S = -xy/2, D_x = (1/2-x²/4)y and Q_xy = 2(1/2-x²/4)(1/2+y²/4).
    const double a[] = {2., 1., 0.};
    const double e = std::exp(-1.25);
    MultipoleBlock<true> gradients;
    gradients.contract(p, a, p, origin, 5.);
    const auto& raw = gradients.ao[0][1];
    EXPECT_NEAR(raw[0], -e, 1e-14);
    EXPECT_NEAR(raw[1], -0.5 * e, 1e-14);
    EXPECT_NEAR(raw[5], -0.75 * e, 1e-14);
    EXPECT_NEAR(raw[10], 0.5 * e, 1e-14);
    EXPECT_NEAR(raw[13], -0.5 * e, 1e-14);
    EXPECT_NEAR(raw[25], -0.75 * e, 1e-14);

    // s/p pairs retain their Gaussian tails beyond the d-shell cutoff.
    // At x = 11 Bohr, S = x exp(-x²/4)/sqrt(2) and dS/dx = (1-x²/2) exp(-x²/4)/sqrt(2).
    const double b[] = {11., 0., 0.};
    const double tail = std::exp(-30.25) / std::numbers::sqrt2;
    MultipoleBlock<false> values;
    values.contract(s, b, p, origin, 121.);
    gradients.contract(s, b, p, origin, 121.);
    EXPECT_NEAR(values.ao[0][0][0], 11 * tail, 1e-26);
    EXPECT_NEAR(gradients.ao[0][0][10], -59.5 * tail, 1e-25);
}

TEST_F(MultipoleBlockTest, ContractScreensBeyondDiffuseLimit)
{
    // Displacing d_xy along x gives S=(1-x²/2) exp(-x²/4).
    // The omitted overlap just beyond the cutoff is less than 7e-10.
    for (double x : {9.99999, 10., 10.00001})
    {
        const double a[] = {x, 0., 0.};
        const double r2 = x * x;
        const bool screened = x > 10.;
        EXPECT_EQ(d.vanishes_with(d, r2), screened);
        MultipoleBlock<false> values;
        MultipoleBlock<true> gradients;
        values.contract(d, a, d, origin, r2);
        gradients.contract(d, a, d, origin, r2);
        const double full = (1. - r2 / 2) * std::exp(-r2 / 4);
        const double derivative = -x * std::exp(-r2 / 4) - x * full / 2;
        EXPECT_NEAR(values.ao[2][2][0], screened ? 0. : full, 1e-20);
        EXPECT_NEAR(gradients.ao[2][2][10], screened ? 0. : derivative, 1e-20);
        EXPECT_NEAR(values.ao[2][2][0], full, 7e-10);
        EXPECT_NEAR(gradients.ao[2][2][10], derivative, 4e-9);
    }
}
} // namespace
