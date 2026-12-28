#include "atomiverse/core/lj_pme.h"
#include <gtest/gtest.h>

using namespace ATV;
using namespace ATV::longrange;
using namespace ATV::longrange::internal;

TEST(LJPme, LjBinomialWeightReconstructsArithmeticCrossCoefficient)
{
    LJTypeTable table({{0, 0, .5, 1.3}, {1, 1, 2., .7}}, 4.);
    table.build(2, false);
    double cross = 0;
    for (int i = 0; i <= 6; ++i)
        cross += lj_binomial_weight(table(0, 0), i) * lj_binomial_weight(table(1, 1), 6 - i);
    EXPECT_NEAR(cross, 4., 1e-14);
}

TEST(LJPme, LjScreenedScalesOnlyBareLJ)
{
    LJPairCoeff c;
    c.lj3 = 3;
    c.lj4 = 2;
    for (double scale : {0., .5, 1.})
    {
        const auto term = lj_screened(1., 1., scale, c);
        EXPECT_NEAR(term.energy, scale + 2 - 5 / std::exp(1.), 1e-14);
        EXPECT_NEAR(term.fpair, 24 * scale + 12 - 32 / std::exp(1.), 1e-14);
    }
}

TEST(LJPme, LjSelfAddsDiagonalEnergy) { EXPECT_DOUBLE_EQ(lj_self(.5, 12.), 1. / 64); }

TEST(LJPme, LjZeroPrefactorUsesNegativeVolumeTerm)
{
    EXPECT_NEAR(lj_zero_prefactor(1.), -std::pow(units::pi, 1.5) / 6, 1e-15);
}

TEST(LJPme, LjHalfModeFoldsNyquistAndAllShears)
{
    const int mesh[] = {8, 8, 8};
    const int origin[] = {0, 0, 0};
    const int m[] = {4, 4, 1};
    const double lengths[] = {8, 8, 8};
    double gf[5];
    pppm_gf_b_fill(5, gf);
    EXPECT_EQ(lj_half_mode(origin, mesh, lengths, 1, 5, gf).green, 0);
    const auto h = lj_half_mode(m, mesh, lengths, 1, 5, gf);
    EXPECT_LT(h.green, 0);
    EXPECT_EQ(h.ik[0], 0);
    EXPECT_EQ(h.ik[1], 0);
    EXPECT_DOUBLE_EQ(h.ik[2], units::pi / 4 * h.green);
    EXPECT_NEAR(h.virial[0], h.green + h.virial[3], 1e-14);
    EXPECT_EQ(h.virial[1], h.virial[0]);
    EXPECT_NEAR(h.virial[2], h.green + h.virial[3] / 16, 1e-14);
    EXPECT_NE(h.virial[3], 0);
    EXPECT_EQ(h.virial[4], 0);
    EXPECT_EQ(h.virial[5], 0);
}

TEST(LJChannels, ResolveRetainsNegativeEigenmodeOfExplicitTable)
{
    LJTypeTable table({{0, 0, 1, 1}, {2, 2, 1, 1}, {0, 2, 2, 1}}, 3);
    table.build(3, false);
    LJChannels fields;
    fields.resolve(table, {1, 0, 2}, LJMix::arithmetic, true, .5);
    ASSERT_EQ(fields.channels, 2);
    ASSERT_EQ(fields.coupling.size(), 4u);
    // The contrast vector (1,-1) has eigenvalue -4.
    EXPECT_EQ(fields.coupling[0] - fields.coupling[1], -4);
    EXPECT_EQ(fields.coupling[2] - fields.coupling[3], 4);
    EXPECT_EQ(fields.weights[0], 1);
    EXPECT_EQ(fields.weights[5], 1);
}
