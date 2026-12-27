#include "atomiverse/cpu/planewave/internal/metallic_response.h"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>

using namespace ATV::cpu::pw::internal;
using Cx = std::complex<double>;

TEST(MetallicResponse, ApplyUsesSignedDividedDifferencesAndConservesCharge) {
    const double eps[] = {0, 2}, occ[] = {1, -0.02};
    MetallicResponse response(eps, occ, 0, 1, 1);
    const Cx u[] = {1, 0, 0, 1}, vu[] = {1, Cx(0, 2), Cx(0, -2), 3};
    Cx matrix[4], out[4];
    ChargeConstraint charge;
    response.project(2, u, vu, matrix, 1, charge);
    EXPECT_LT(charge.shift(), 1);
    response.apply(2, u, matrix, charge.shift(), out);
    EXPECT_NEAR(std::abs(out[0] + out[3]), 0, 1e-15);
    EXPECT_EQ(out[1], Cx(0, -.51));
    EXPECT_EQ(out[2], std::conj(out[1]));
}

TEST(MetallicResponse, ProjectCancelsUniformShiftAcrossWeightedPoints) {
    const double eps[] = {2}, occ[] = {-0.02};
    MetallicResponse response(eps, occ, 0, 1, 1);
    const Cx u[] = {1}, vu[] = {3};
    Cx matrix[1], out[1];
    ChargeConstraint charge;
    response.project(1, u, vu, matrix, .25, charge);
    response.project(1, u, vu, matrix, .75, charge);
    EXPECT_LT(charge.denominator, 0);
    EXPECT_NEAR(charge.shift(), 3, 1e-14);
    response.apply(1, u, matrix, charge.shift(), out);
    EXPECT_NEAR(std::abs(out[0]), 0, 1e-15);
}

TEST(MetallicResponse, ApplyRespectsRotationsOfDegenerateBands) {
    // V = diag(1,-1) in the original basis, off-diagonal after rotation.
    const double a = std::sqrt(.5);
    const Cx u[] = {a, a, a, -a}, vu[] = {a, -a, a, a};
    for (double gap : {0., 1e-12}) {
        const double eps[] = {0, gap}, occ[] = {1, 1};
        MetallicResponse response(eps, occ, 0, 1, 1);
        Cx matrix[4], out[4];
        ChargeConstraint charge;
        response.project(2, u, vu, matrix, 1, charge);
        response.apply(2, u, matrix, charge.shift(), out);
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(
                std::abs(out[i] + 1.5 / std::sqrt(std::numbers::pi) * vu[i]), 0,
                1e-14);
    }
}

TEST(ChargeConstraint, ShiftDistinguishesGapFromSignedCancellation) {
    EXPECT_EQ(ChargeConstraint{}.shift(), 0);
    const ChargeConstraint cancellation{1, 1e-16, 2};
    EXPECT_THROW(cancellation.shift(), std::runtime_error);
}
