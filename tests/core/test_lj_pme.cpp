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

// Quadratic splines: S(u)=1-sin²u+2sin⁴u/15. Closed-form values below
// use C = -π^(3/2)/3 Π sinc(u)^6/S(u)^2, u=π h_d/K_d, alpha=1,
// R = exp(-b²)+n, n=2b²(√π b erfc(b)-exp(-b²)), b=|k|/2.
// For both signed partners evaluate C (R, kR, R I + 3n kk^T/|k|²)
// at k=(x/2,x/8+y/2,-x/8+y/8+z/2), (x,y,z)=h. Take the odd
// part of kR, and the even scalar and tensor only on interior planes.
TEST(LJPme, LjHalfModeFoldsCartesianFieldsOnSkewMesh)
{
    const int mesh[] = {6, 5, 8};
    const double u = 1 / (16 * units::pi);
    const double inv[] = {4 * u, u, -u, 0, 4 * u, u, 0, 0, 4 * u};
    double gf[3];
    pppm_gf_b_fill(3, gf);
    const auto check = [&](int z, const std::array<double, 10>& ref) {
        const int m[] = {3, 2, z};
        const auto mode = lj_half_mode<true>(m, mesh, inv, 1, 3, gf);
        EXPECT_NEAR(mode.green, ref[0], 1e-12);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(mode.ik[d], ref[d + 1], 1e-12);
        for (int d = 0; d < 6; ++d)
            EXPECT_NEAR(mode.virial[d], ref[d + 4], 1e-12);
    };
    check(1, {-6.705924574132678, 0.6607762143554465, -6.540730520543816, -5.19463748418837, 3.8882183989306993,
              -1.5924102438787533, -3.2024091998573447, 2.134280556084437, -3.0342271336518993, 2.9013880044035023});
    check(0, {-8.38881545126468, 2.0876864549093064, -6.4751028675978155, -2.271177734058612, 5.502857322842984,
              -5.977066705759876, -5.977066705759876, -5.788196989211528, -5.788196989211528, 2.411748745504803});
    check(4, {-18.42387406099637, 8.90793549383218, -10.258266524983537, 6.528950852041133, 10.208574876866031,
              -13.452962787061924, 5.635336504846341, -11.930187057442664, 26.246411526373862, -10.936004802655775});
    const int self[] = {3, 0, 4};
    const auto mode = lj_half_mode<true>(self, mesh, inv, 1, 3, gf);
    EXPECT_NEAR(mode.green, -3.4572205059606067, 1e-12);
    for (double value : mode.ik)
        EXPECT_EQ(value, 0);
}
