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

TEST(ChargeConstraint, ShiftDistinguishesGapFromSignedCancellation)
{
    EXPECT_EQ(ChargeConstraint{}.shift(), 0);
    const ChargeConstraint cancellation{1, 1e-16, 2};
    EXPECT_THROW((void)cancellation.shift(), std::runtime_error);
}
