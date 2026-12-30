#include "atomiverse/cpu/electrodes/internal/gaussian_ewald_2d.h"
#include <cmath>
#include <gtest/gtest.h>

using ATV::cpu::electrodes::internal::GaussianEwald2D;

TEST(GaussianEwald2D, PairRejectsCoincidentPointImages)
{
    GaussianEwald2D kernel(6, 7, .5, 10, 1e-18, 1);
    EXPECT_THROW((void)kernel.pair({6, 0, 0}, {}, 0, 0, false), std::invalid_argument);
}
TEST(GaussianEwald2D, PairHasRegularGaussianLimitAndNoNormalImages)
{
    GaussianEwald2D kernel(6, 7, .5, 10, 1e-18, 1);
    auto p = kernel.pair({}, {}, 1, 0, false);
    auto near = kernel.pair({1e-10, 0, 0}, {}, 1, 0, false);
    EXPECT_NEAR(p.value, near.value, 1e-14);
    EXPECT_NEAR(near.force[0], 0, 1e-10);
    auto far = kernel.pair({0, 0, 200}, {}, 1, 0, false);
    EXPECT_NEAR(far.force[2], 2 * std::acos(-1.) / 42, 1e-14);
}

TEST(GaussianEwald2D, PairPreservesDirectionalForcesAndShearWithinReciprocalShells)
{
    // Parry, Surf. Sci. 49, 433 (1975), corrected 54, 195 (1976). At equal z and eta=1,
    // sum (2 pi / area) cos(G.r) erfc(|G|/2) / |G| over the full nonzero lattice,
    // plus -2 sqrt(pi) / area. Differentiate in r and planar strain at fixed fractional
    // coordinates. |h|, |k| <= 40 and 24 agree for this square cell.
    GaussianEwald2D kernel(6, 6, .5, 10, 1e-20, 1);
    const auto p = kernel.pair({1.25, -.75, 0}, {}, 1, 0, false);
    EXPECT_NEAR(p.value, 0.03105774706762086, 1e-14);
    EXPECT_NEAR(p.force[0], 0.28143106703674337, 1e-14);
    EXPECT_NEAR(p.force[1], -0.17177168022377992, 1e-14);
    EXPECT_NEAR(p.virial[0], 0.08054047109677943, 1e-14);
    EXPECT_NEAR(p.virial[1], -0.1842483973881447, 1e-14);
    EXPECT_NEAR(p.virial[3], -0.20395325102210926, 1e-14);
}

TEST(GaussianEwald2D, PairSumsPointImagesAcrossScreeningLengths)
{
    // Parry, Surf. Sci. 49, 433 (1975), corrected 54, 195 (1976). For points at z > 0,
    // sum (2 pi / area) [−z + sum_{G != 0} cos(G.r) exp(−|G|z) / |G|].
    // Differentiate in r and strain at fixed fractional coordinates. Python 3.12.3
    // math.fsum with |h|, |k| <= 24 and 40 agrees for both cutoffs of the Fourier sum.
    for (double alpha : {0.18, 0.5})
    {
        GaussianEwald2D kernel(6, 7, alpha, 10, 1e-20, 1);
        const auto p = kernel.pair({1.25, -.75, 2.4}, {}, 0, 0, false);
        EXPECT_NEAR(p.value, -0.3207872380729625, 1e-14);
        EXPECT_NEAR(p.force[0], 0.037930879255067745, 1e-14);
        EXPECT_NEAR(p.force[1], -0.028165879511324564, 1e-14);
        EXPECT_NEAR(p.force[2], 0.18451121149748362, 1e-14);
        EXPECT_NEAR(p.virial[0], -0.3401845487704078, 1e-14);
        EXPECT_NEAR(p.virial[1], -0.4234295968965153, 1e-14);
        EXPECT_NEAR(p.virial[2], 0.44282690759396065, 1e-14);
        EXPECT_NEAR(p.virial[3], -0.026872036928657073, 1e-14);
        EXPECT_NEAR(p.virial[4], 0.09103411021216258, 1e-14);
        EXPECT_NEAR(p.virial[5], -0.06759811082717895, 1e-14);
    }
}
