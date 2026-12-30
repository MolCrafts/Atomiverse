#include "atomiverse/cpu/planewave/internal/metallic_response.h"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>

using namespace ATV::cpu::pw::internal;
using Cx = std::complex<double>;
using ATV::electronic::Smearing;

TEST(MetallicResponse, ApplyUsesSignedDividedDifferencesAndConservesCharge)
{
    const double eps[] = {0, 2};
    const double occ[] = {1, -0.02};
    MetallicResponse response(eps, occ, 0, 1, Smearing::methfessel_paxton, 1);
    const Cx u[] = {1, 0, 0, 1};
    const Cx vu[] = {1, Cx(0, 2), Cx(0, -2), 3};
    Cx matrix[4];
    Cx out[4];
    ChargeConstraint charge;
    response.project(2, u, vu, matrix, 1, charge);
    EXPECT_LT(charge.shift(), 1);
    response.apply(2, u, matrix, charge.shift(), out);
    EXPECT_NEAR(std::abs(out[0] + out[3]), 0, 1e-15);
    EXPECT_EQ(out[1], Cx(0, -.51));
    EXPECT_EQ(out[2], std::conj(out[1]));
}

TEST(MetallicResponse, ProjectCancelsUniformShiftAcrossWeightedPoints)
{
    const double eps[] = {2};
    const double occ[] = {-0.02};
    MetallicResponse response(eps, occ, 0, 1, Smearing::methfessel_paxton, 1);
    const Cx u[] = {1};
    const Cx vu[] = {3};
    Cx matrix[1];
    Cx out[1];
    ChargeConstraint charge;
    response.project(1, u, vu, matrix, .25, charge);
    response.project(1, u, vu, matrix, .75, charge);
    EXPECT_LT(charge.denominator, 0);
    EXPECT_NEAR(charge.shift(), 3, 1e-14);
    response.apply(1, u, matrix, charge.shift(), out);
    EXPECT_NEAR(std::abs(out[0]), 0, 1e-15);
}

TEST(MetallicResponse, ApplyRespectsRotationsOfDegenerateBands)
{
    // V = diag(1,-1) in the original basis, off-diagonal after rotation.
    const double a = std::sqrt(.5);
    const Cx u[] = {a, a, a, -a};
    const Cx vu[] = {a, -a, a, a};
    for (double gap : {0., 1e-12})
    {
        const double eps[] = {0, gap};
        const double occ[] = {1, 1};
        MetallicResponse response(eps, occ, 0, 1, Smearing::methfessel_paxton, 1);
        Cx matrix[4];
        Cx out[4];
        ChargeConstraint charge;
        response.project(2, u, vu, matrix, 1, charge);
        response.apply(2, u, matrix, charge.shift(), out);
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(std::abs(out[i] + 1.5 / std::sqrt(std::numbers::pi) * vu[i]), 0, 1e-14);
    }
}

// δρ for a perturbation inside the band space is the derivative of the
// Fermi function of the matrix H + λV. For V diagonal it is f'(ε) V.
TEST(MetallicResponse, ApplyUsesFermiFunctionDerivativeAtCoincidentLevels)
{
    const double width = 0.5;
    const double e = 0.3;
    const double f = 1 / (1 + std::exp(e / width));
    for (double gap : {0., 1e-9, 1e-3})
    {
        const double eps[] = {e - gap / 2, e + gap / 2};
        const double occ[] = {2 / (1 + std::exp(eps[0] / width)), 2 / (1 + std::exp(eps[1] / width))};
        const MetallicResponse response(eps, occ, 0, width, Smearing::fermi_dirac, 1);
        const Cx u[] = {1, 0, 0, 1};
        const Cx vu[] = {0, 1, 1, 0};
        Cx matrix[4];
        Cx out[4];
        ChargeConstraint charge;
        response.project(2, u, vu, matrix, 1, charge);
        EXPECT_NEAR(charge.denominator, 4 * f * (1 - f) / width, 1e-6);
        response.apply(2, u, matrix, charge.shift(), out);
        EXPECT_NEAR(out[1].real(), -f * (1 - f) / width, 1e-6);
    }
}

TEST(MetallicResponse, ApplyUsesSignedHigherOrderSlopesAcrossWeightedPoints)
{
    // Methfessel & Paxton, PRB 40, 3616 (1989). At unit width the
    // restricted energy slope is -2 D(x). Apply returns half the response.
    const Cx u[] = {1, 0, 0, 1};
    const Cx v[] = {1, Cx(2, 1), Cx(2, -1), 1};
    const Cx uniform[] = {3, 0, 0, 3};
    const double center[] = {0, 0};
    const double occ[] = {1, 1};
    for (int order : {2, 3})
    {
        const double d0 = (order == 2 ? 15. / 8 : 35. / 16) / std::sqrt(std::numbers::pi);
        const double d1 = (order == 2 ? -1. / 8 : -29. / 48) * std::exp(-1.) / std::sqrt(std::numbers::pi);
        const double shift = (d1 + 9 * d0) / (d1 + 3 * d0);
        for (double gap : {0., 1e-9})
        {
            const double tail[] = {1 - gap / 2, 1 + gap / 2};
            const MetallicResponse a(tail, occ, 0, 1, Smearing::methfessel_paxton, order);
            const MetallicResponse b(center, occ, 0, 1, Smearing::methfessel_paxton, order);
            Cx va[4];
            Cx vb[4];
            Cx ya[4];
            Cx yb[4];
            ChargeConstraint charge;
            a.project(2, u, v, va, .25, charge);
            b.project(2, u, uniform, vb, .75, charge);
            EXPECT_NEAR(charge.shift(), shift, 1e-14);
            a.apply(2, u, va, charge.shift(), ya);
            b.apply(2, u, vb, charge.shift(), yb);
            EXPECT_NEAR(std::abs(ya[1] + d1 * v[1]), 0, 1e-14);
            EXPECT_EQ(ya[2], std::conj(ya[1]));
            EXPECT_NEAR(std::abs(.25 * (ya[0] + ya[3]) + .75 * (yb[0] + yb[3])), 0, 1e-14);
        }
    }
}

TEST(ChargeConstraint, ShiftDistinguishesGapFromSignedCancellation)
{
    EXPECT_EQ(ChargeConstraint{}.shift(), 0);
    const ChargeConstraint cancellation{1, 1e-16, 2};
    EXPECT_THROW((void)cancellation.shift(), std::runtime_error);
}
