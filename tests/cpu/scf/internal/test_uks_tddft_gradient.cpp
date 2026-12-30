#include <cmath>
#include <limits>
#include <numbers>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/uks_tddft_gradient.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(UksTddftGradient, LsdaDerivativesIncludeBothMixedSpinChannels)
{
    // PySCF 2.15.1 dft.libxc.eval_xc("LDA_X,LDA_C_VWN", [[.3],[.1]], spin=1, deriv=3).
    const auto x = internal::lsda_derivatives(.3, .1);
    EXPECT_NEAR(x.energy, -.4 * .6337789922125486, 1e-12);
    EXPECT_NEAR(x.v[0], -.884938220375177, 1e-12);
    EXPECT_NEAR(x.v[1], -.676640908952296, 1e-12);
    EXPECT_NEAR(x.f[0], -.898113253015904, 1e-12);
    EXPECT_NEAR(x.f[1], -.13768137884818454, 1e-12);
    EXPECT_NEAR(x.f[2], -1.6254777728447702, 1e-12);
    EXPECT_NEAR(x.k[0], 1.9215178523651426, 1e-12);
    EXPECT_NEAR(x.k[1], .18232329527267432, 1e-12);
    EXPECT_NEAR(x.k[2], .6762571478053165, 1e-12);
    EXPECT_NEAR(x.k[3], 8.241004706568376, 1e-12);
}

TEST(LsdaSpectrum, RootsIncludeDeexcitation)
{
    // A=2.5, B=1.5, gap=1 gives omega=2 and P=1/sqrt(2), Q=sqrt(2).
    const auto r = internal::LsdaSpectrum({{2.5}}, {1.}).roots(1);
    EXPECT_NEAR(r.omega(0), 2., 1e-14);
    EXPECT_NEAR(std::abs(r.Y(0, 0)), std::sqrt(.125), 1e-14);
    EXPECT_NEAR(r.X(0, 0) * r.Y(0, 0), -.375, 1e-14);
}

TEST(LsdaSpectrum, LowestRootsNormalizesCoupledUnequalGaps)
{
    // M = [[3,sqrt(2)],[sqrt(2),8]]. For the lower eigenvalue lambda,
    // z is proportional to (1,(lambda-3)/sqrt(2)), up to a global sign.
    const auto r = internal::LsdaSpectrum::lowest_roots({{2., .5}, {.5, 3.}}, {1., 2.}, 1);
    ASSERT_EQ(r.omega.size(), 1u);
    ASSERT_EQ(r.X.shape()[1], 2u);
    ASSERT_EQ(r.Y.shape()[1], 2u);
    const double lambda = (11 - std::sqrt(33.)) / 2;
    const double omega = std::sqrt(lambda);
    EXPECT_NEAR(r.omega(0), omega, 1e-14);
    const double ratio = (lambda - 3) / std::numbers::sqrt2;
    const double z0 = std::copysign(1 / std::hypot(1., ratio), r.X(0, 0));
    double metric = 0;
    for (int i = 0; i < 2; ++i)
    {
        const double z = i == 0 ? z0 : z0 * ratio;
        const double scale = std::sqrt((i + 1) / omega);
        const double x = r.X(0, i);
        const double y = r.Y(0, i);
        EXPECT_NEAR(x + y, z * scale, 1e-14);
        EXPECT_NEAR(x - y, z / scale, 1e-14);
        metric += x * x - y * y;
    }
    EXPECT_NEAR(metric, 1., 1e-14);
}

TEST(LsdaSpectrum, LowestRootsRejectsInstability)
{
    // The diagonal is positive but the two eigenvalues of 2A-D are -1 and 3.
    const RealMatrix a = {{1., 1.}, {1., 1.}};
    EXPECT_THROW((void)internal::LsdaSpectrum::lowest_roots(a, {1., 1.}, 1), std::runtime_error);
    const RealMatrix stable = {{1., 0.}, {0., 1.}};
    for (const double gap :
         {0., 1e-10, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)internal::LsdaSpectrum::lowest_roots(stable, {1., gap}, 1), std::runtime_error);
}

TEST(LsdaSpectrum, LowestRootsRejectsInvalidCounts)
{
    const RealMatrix a = {{1., 0.}, {0., 1.}};
    for (const int count : {0, 3})
        EXPECT_THROW((void)internal::LsdaSpectrum::lowest_roots(a, {1., 1.}, count), std::invalid_argument);
}

TEST(LsdaSpectrum, AdjointSolvesCoupledSpinBlocks)
{
    // H=[[3,1],[1,4]], b=[1,-7] gives z=[-1,2].
    const auto z = internal::LsdaSpectrum({{2., .5}, {.5, 3.}}, {1., 2.}).adjoint({1., -7.});
    EXPECT_NEAR(z(0), -1., 1e-14);
    EXPECT_NEAR(z(1), 2., 1e-14);
}

TEST(LsdaSpectrum, RequireIsolatedRejectsBothSidesOfDoublet)
{
    const internal::LsdaSpectrum spectrum({{1., 0.}, {0., 1.}}, {1., 1.});
    EXPECT_THROW(spectrum.require_isolated(0), std::runtime_error);
    EXPECT_THROW(spectrum.require_isolated(1), std::runtime_error);
}

TEST(LsdaSpectrum, ConstructorRejectsInstability)
{
    EXPECT_THROW(internal::LsdaSpectrum({{.2}}, {1.}), std::runtime_error);
    EXPECT_THROW(internal::LsdaSpectrum({{1.}}, {0.}), std::runtime_error);
}
} // namespace
