/// @file tests/cpu/potentials/test_gaussian_charge.cpp
/// @brief Unit tests of `cpu::GaussianChargeKernel`
///        (cpu/potentials/gaussian_charge.h): effective width, self and pair
///        Green's functions of Gaussian charges. The pair style
///        `cpu::PairGaussianCoul` has its own test (test_pair_gaussian_coul.cpp).
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/gaussian_charge.h"

using namespace ATV;

TEST(GaussianChargeKernel, EtaEffOfEqualWidthsIsWidthOverSqrtTwo)
{
    const double eta = 1.0;
    EXPECT_NEAR(cpu::GaussianChargeKernel::eta_eff(eta, eta), eta / std::sqrt(2.0), 1e-15);
}

TEST(GaussianChargeKernel, EtaEffWithPointPartnerIsOtherWidth)
{
    EXPECT_NEAR(cpu::GaussianChargeKernel::eta_eff(1.2, 0.0), 1.2, 1e-15);
    EXPECT_NEAR(cpu::GaussianChargeKernel::eta_eff(0.0, 0.8), 0.8, 1e-15);
}

TEST(GaussianChargeKernel, SelfGreensMatchesClosedForm)
{
    const double eta = 1.0;
    EXPECT_NEAR(cpu::GaussianChargeKernel::self_greens(eta), eta * std::sqrt(2.0 / ATV::units::pi), 1e-14);
}

TEST(GaussianChargeKernel, GreensRecoversCoulombInPointLimit)
{
    const double r = 3.5;
    EXPECT_NEAR(cpu::GaussianChargeKernel::greens(r, 0.0, 0.0), 1.0 / r, 1e-15);
    // Large η → erf→1 → 1/r
    EXPECT_NEAR(cpu::GaussianChargeKernel::greens(r, 50.0, 50.0), 1.0 / r, 1e-12);
    // Reed et al., JCP 126, 084704 (2007): a point partner gives erf(eta*r)/r.
    EXPECT_EQ(cpu::GaussianChargeKernel::greens(2.0, 2.75, 0.0), std::erf(5.5) / 2.0);
    EXPECT_EQ(cpu::GaussianChargeKernel::greens(2.0, 3.0, 0.0), 0.5);
}

TEST(GaussianChargeKernel, DgreensDrMatchesFiniteDifference)
{
    const double r = 2.5;
    const double eta = 0.9;
    const double h = 1e-6;
    const double g_p = cpu::GaussianChargeKernel::greens(r + h, eta, eta);
    const double g_m = cpu::GaussianChargeKernel::greens(r - h, eta, eta);
    const double fd = (g_p - g_m) / (2.0 * h);
    EXPECT_NEAR(cpu::GaussianChargeKernel::dgreens_dr(r, eta, eta), fd, 1e-8);
}

TEST(GaussianChargeKernel, EtaEffAvoidsOverflowAndUnderflow)
{
    for (double scale : {1e-200, 1e200})
        EXPECT_NEAR(cpu::GaussianChargeKernel::eta_eff(3 * scale, 4 * scale) / scale, 2.4, 1e-15);
}

TEST(GaussianChargeKernel, DgreensDrRetainsDiffuseLimit)
{
    // As x = eta*r tends to zero, G'/(eta^3*r) tends to -4/(3 sqrt(pi)).
    constexpr double eta = 1e-7;
    EXPECT_NEAR(cpu::GaussianChargeKernel::dgreens_dr(1, eta, 0) / (eta * eta * eta),
                -4 / (3 * std::sqrt(ATV::units::pi)), 1e-13);
}
