#include "../../../src/cpu/semiempirical/stda_xtb_internal.h"
#include <gtest/gtest.h>

namespace ATV::cpu::semiempirical::internal::stda
{
TEST(StdaXtbOrbitals, IntegralsConcentricGaussianMoments)
{
    // exp(-r²) and x exp(-r²). Variance of exp(-2r²) is 1/4 along x.
    basis::Shell shell;
    shell.prim.push_back({1., 1.});
    const double volume = std::pow(std::numbers::pi / 2, 1.5);
    auto p = shell;
    p.l = 1;
    p.nao = 3;
    const auto sp = integrals(shell, {}, p, {}, true)[0][0];
    EXPECT_EQ(sp.overlap, 0.);
    EXPECT_NEAR(sp.position[0], volume / 4, 1e-14);
    const auto pp = integrals(p, {}, p, {}, false)[0][0];
    EXPECT_NEAR(pp.overlap, volume / 4, 1e-14);
    EXPECT_NEAR(pp.kinetic, 2.5 * volume / 4, 1e-14);
}

TEST(StdaXtbOrbitals, IntegralsDisplacedGaussianMoments)
{
    // Equal exponents at (1,2,0) and (-1,-2,0) give a centred product
    // exp(-2r² - 10). Its independent Cartesian variances are 1/4.
    basis::Shell p;
    p.l = 1;
    p.nao = 3;
    p.prim.push_back({1., 1.});
    const double volume = std::pow(std::numbers::pi / 2, 1.5) * std::exp(-10.);
    const auto pp = integrals(p, {1., 2., 0.}, p, {-1., -2., 0.}, true);
    EXPECT_NEAR(pp[2][2].overlap, volume / 4, 1e-16);
    EXPECT_NEAR(pp[0][1].overlap, -2 * volume, 1e-16);
    EXPECT_NEAR(pp[0][1].kinetic, 13 * volume, 1e-16);
    EXPECT_NEAR(pp[0][1].position[0], volume / 2, 1e-16);
    EXPECT_NEAR(pp[0][1].position[1], -volume / 4, 1e-16);
    EXPECT_NEAR(pp[1][0].position[0], -volume / 2, 1e-16);
}

TEST(StdaXtbOrbitals, OnsiteUsesFittedEnergyScale)
{
    // H valence at CN=1, Grimme & Bannwarth, doi:10.1063/1.4959605.
    EXPECT_NEAR(onsite(-13.751157, 1, false), -13.751157 * 1.003 / 27.21139570, 1e-14);
    EXPECT_NEAR(onsite(-14.339618, 1, true), -14.339618 * 1.027 / 27.21139570, 1e-14);
}

TEST(StdaXtbOrbitals, SubtractPopulationCountsBothSpins)
{
    // One doubly occupied MO (3/5,4/5), identity overlap and +/- .1 CM5 correction.
    const linalg::RealMatrix c = {{.6}, {.8}};
    double q[] = {1.1, .9};
    const int owners[] = {0, 1};
    subtract_population(q, owners, c, c, 1);
    EXPECT_NEAR(q[0], .38, 1e-14);
    EXPECT_NEAR(q[1], -.38, 1e-14);
}
} // namespace ATV::cpu::semiempirical::internal::stda
