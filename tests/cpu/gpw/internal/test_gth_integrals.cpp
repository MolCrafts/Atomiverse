/// @file tests/cpu/gpw/internal/test_gth_integrals.cpp
/// @brief Unit tests of cpu/gpw/internal/gth_integrals.h: the analytic GTH
///        matrix elements `gth_local_sr`, `gth_projector_overlap` and
///        `gth_nonlocal`.
///
/// The integral machinery is checked against exact closed forms (derivable by
/// hand for same-center s-Gaussians), against the Gaussian-product symmetry
/// <a|O|b> == <b|O|a>, and for finiteness / correct limits. Parity of the full
/// GTH convention (normalization, solid-harmonic signs) is not tested here.

#include <cmath>
#include <numbers>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/gth_integrals.h"

using ATV::cpu::gpw::gth_local_sr;
using ATV::cpu::gpw::gth_nonlocal;
using ATV::cpu::gpw::gth_projector_overlap;
using ATV::cpu::gpw::GthNonlocalChannel;
using ATV::cpu::gpw::Prim;

namespace
{
constexpr double kPi = std::numbers::pi;
const double kOrigin[3] = {0.0, 0.0, 0.0};

Prim s_prim(double alpha, double x, double y, double z)
{
    Prim p;
    p.alpha = alpha;
    p.center[0] = x;
    p.center[1] = y;
    p.center[2] = z;
    p.l[0] = p.l[1] = p.l[2] = 0;
    return p;
}
} // namespace

// Local SR, constant term only: <g_a|C1 exp(-|r-D|^2/(2 rloc^2))|g_b> for two
// s-Gaussians at the origin with D at the origin = C1 (pi/gamma)^{3/2},
// gamma = alpha_a + alpha_b + 1/(2 rloc^2).
TEST(GthIntegrals, GthLocalSrMatchesConstantTermClosedForm)
{
    const double aa = 0.8;
    const double ab = 1.3;
    const double rloc = 0.5;
    const double C1 = 0.7;
    const double beta = 1.0 / (2.0 * rloc * rloc);
    const double gamma = aa + ab + beta;
    const double expected = C1 * std::pow(kPi / gamma, 1.5);

    const double got = gth_local_sr(s_prim(aa, 0, 0, 0), s_prim(ab, 0, 0, 0), kOrigin, rloc, {C1});
    EXPECT_NEAR(got, expected, 1e-11);
}

// Local SR, first moment term: V = C2 (|r-D|^2/rloc^2) exp(-|r-D|^2/(2rloc^2)).
// Closed form for same-center s-Gaussians: C2/rloc^2 * 3 (pi/gamma)^{3/2}/(2 gamma).
TEST(GthIntegrals, GthLocalSrMatchesMomentTermClosedForm)
{
    const double aa = 0.8;
    const double ab = 1.3;
    const double rloc = 0.5;
    const double C2 = 0.9;
    const double beta = 1.0 / (2.0 * rloc * rloc);
    const double gamma = aa + ab + beta;
    const double expected = C2 / (rloc * rloc) * 3.0 * std::pow(kPi / gamma, 1.5) / (2.0 * gamma);

    const double got = gth_local_sr(s_prim(aa, 0, 0, 0), s_prim(ab, 0, 0, 0), kOrigin, rloc, {0.0, C2});
    EXPECT_NEAR(got, expected, 1e-11);
}

// On the unit sphere <x²y²> = 1/15. With gamma=4 and rloc=1/2 the
// Gaussian integral of x²y² is (pi/4)^(3/2)/64. Each extra (r/rloc)²
// multiplies the preceding radial moment by (7/2 + k), starting at k=0.
TEST(GthIntegrals, GthLocalSrContractsMixedAngularAndRadialPowers)
{
    Prim a = s_prim(1.0, 0, 0, 0);
    Prim b = a;
    a.l[0] = 2;
    b.l[1] = 2;
    const double expected = std::pow(kPi / 4, 1.5) / 64 * (1 + 3.5 * (-2 + 4.5 * (3 - 5.5)));
    EXPECT_NEAR(gth_local_sr(a, b, kOrigin, 0.5, {1, -2, 3, -1}), expected, 1e-12);
}

// Gaussian-product symmetry: <a|V_sr|b> == <b|V_sr|a>, off-center, mixed l.
TEST(GthIntegrals, GthLocalSrIsSymmetric)
{
    Prim a = s_prim(0.9, 0.1, 0.0, 0.0);
    a.l[0] = 1; // p_x on a
    Prim b = s_prim(1.1, 0.0, 0.2, -0.1);
    const double D[3] = {0.05, 0.0, 0.0};
    const std::vector<double> C = {-3.2, 0.8};

    const double ab = gth_local_sr(a, b, D, 0.45, C);
    const double ba = gth_local_sr(b, a, D, 0.45, C);
    EXPECT_NEAR(ab, ba, 1e-12);
    EXPECT_TRUE(std::isfinite(ab));
}

// Projector overlap l=0, i=1: same-center s-Gaussian closed form
// N (1/sqrt(4pi)) (pi/(alpha+beta))^{3/2}, beta = 1/(2 r_l^2),
// N = sqrt(2)/(r_l^{3/2} sqrt(Gamma(3/2))).
TEST(GthIntegrals, GthProjectorOverlapMatchesL0ClosedForm)
{
    const double alpha = 1.4;
    const double r_l = 0.5;
    const double beta = 1.0 / (2.0 * r_l * r_l);
    const double N = std::numbers::sqrt2 / (std::pow(r_l, 1.5) * std::sqrt(std::tgamma(1.5)));
    const double expected = N / std::sqrt(4.0 * kPi) * std::pow(kPi / (alpha + beta), 1.5);

    const double got = gth_projector_overlap(s_prim(alpha, 0, 0, 0), kOrigin, 0, 1, r_l, 0);
    EXPECT_NEAR(got, expected, 1e-11);
}

// Nonlocal channel: single l=0 projector, a==b -> h00 * overlap^2 (positive for
// h00 > 0), and the result is symmetric under a<->b.
TEST(GthIntegrals, GthNonlocalL0IsPositiveAndSymmetric)
{
    GthNonlocalChannel ch;
    ch.l = 0;
    ch.r = 0.5;
    ch.nproj = 1;
    ch.h = {2.5};

    Prim g = s_prim(1.2, 0.1, -0.2, 0.0);
    const double D[3] = {0.0, 0.0, 0.0};

    const double ov = gth_projector_overlap(g, D, 0, 1, ch.r, 0);
    const double diag = gth_nonlocal(g, g, D, ch);
    EXPECT_GT(diag, 0.0);
    EXPECT_NEAR(diag, 2.5 * ov * ov, 1e-12);

    Prim g2 = s_prim(0.7, 0.0, 0.3, 0.1);
    EXPECT_NEAR(gth_nonlocal(g, g2, D, ch), gth_nonlocal(g2, g, D, ch), 1e-12);
}

// Zero coupling -> zero contribution.
TEST(GthIntegrals, GthNonlocalVanishesForZeroCoupling)
{
    GthNonlocalChannel ch;
    ch.l = 0;
    ch.r = 0.5;
    ch.nproj = 1;
    ch.h = {0.0};
    Prim g = s_prim(1.2, 0.1, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(gth_nonlocal(g, g, kOrigin, ch), 0.0);
}

// l=1 channel with a 2x2 h matrix: finite, non-NaN, and symmetric.
TEST(GthIntegrals, GthNonlocalL1IsFiniteAndSymmetric)
{
    GthNonlocalChannel ch;
    ch.l = 1;
    ch.r = 0.45;
    ch.nproj = 2;
    ch.h = {1.3, -0.4, -0.4, 0.9}; // symmetric 2x2

    Prim a = s_prim(0.9, 0.1, 0.0, 0.0);
    a.l[0] = 1;
    Prim b = s_prim(1.1, 0.0, 0.15, 0.0);
    const double D[3] = {0.0, 0.0, 0.0};

    const double ab = gth_nonlocal(a, b, D, ch);
    const double ba = gth_nonlocal(b, a, D, ch);
    EXPECT_TRUE(std::isfinite(ab));
    EXPECT_NEAR(ab, ba, 1e-12);
}
