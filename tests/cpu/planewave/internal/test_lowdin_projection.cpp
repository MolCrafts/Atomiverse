#include "atomiverse/cpu/planewave/internal/lowdin_projection.h"
#include <gtest/gtest.h>

#include <array>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>

using ATV::cpu::pw::internal::LowdinProjection;
using Complex = std::complex<double>;

TEST(LowdinProjection, WeightsOfComplexNonorthogonalColumns)
{
    // Φ = [[2,i],[-i,2],[0,0]] has a positive Hermitian top block
    // (eigenvalues 1,3). Its polar factor consists of e1 and e2.
    const std::array<Complex, 6> phi{2, Complex(0, -1), 0, Complex(0, 1), 2, 0};
    LowdinProjection projection(phi, 3, 2);
    const std::array<Complex, 6> bands{0.6, Complex(0, 0.8), 0, 0, 0, 1};
    std::array<double, 4> w{};
    projection.weights(bands, w);
    EXPECT_NEAR(w[0], 0.36, 1e-13);
    EXPECT_NEAR(w[1], 0.64, 1e-13);
    EXPECT_NEAR(w[2], 0, 1e-13);
    EXPECT_NEAR(w[3], 0, 1e-13);
}

TEST(LowdinProjection, WeightsIgnorePhasesAndSumOverRotatedBands)
{
    // The second column of the positive Hermitian basis is multiplied by i.
    const std::array<Complex, 4> phi{2, Complex(0, -1), -1, Complex(0, 2)};
    LowdinProjection projection(phi, 2, 2);
    const std::array<Complex, 4> phased{Complex(0, -1), 0, 0, -1};
    std::array<double, 4> w{};
    projection.weights(phased, w);
    EXPECT_NEAR(w[0], 1, 1e-13);
    EXPECT_NEAR(w[3], 1, 1e-13);
    const double c = 1 / std::numbers::sqrt2;
    const std::array<Complex, 4> rotated{c, Complex(0, c), Complex(0, c), c};
    projection.weights(rotated, w);
    EXPECT_NEAR(w[0], 0.5, 1e-13);
    EXPECT_NEAR(w[0] + w[2], 1, 1e-13);
    EXPECT_NEAR(w[1] + w[3], 1, 1e-13);
}

TEST(LowdinProjection, ConstructorRejectsIncompleteOrDependentBasis)
{
    const std::array<Complex, 4> phi{1, 2, 2, 4};
    EXPECT_THROW(LowdinProjection(phi, 2, 2), std::invalid_argument);
    EXPECT_THROW(LowdinProjection(phi, 1, 4), std::invalid_argument);
    EXPECT_THROW(LowdinProjection(phi, 3, 2), std::invalid_argument);
}

TEST(LowdinProjection, ConstructorRejectsNonfiniteOverlap)
{
    const std::array<Complex, 1> phi{std::numeric_limits<double>::infinity()};
    EXPECT_THROW(LowdinProjection(phi, 1, 1), std::invalid_argument);
}
