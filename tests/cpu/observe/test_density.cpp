/// @file tests/cpu/observe/test_density.cpp
/// @brief Unit tests of `eval_density_grid` (cpu/observe/density.h).
#include "atomiverse/cpu/observe/density.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using ATV::cpu::eval_density_grid;

TEST(Density, EvalDensityGridSamplesTheHydrogenOneSFunction)
{
    const double P = 1;
    // One sample at the lower corner of a zero-width box: the nucleus.
    const auto grid = eval_density_grid({1}, {0}, {0}, {0}, &P, 1, 1, 1, 1, 0);
    // Hehre, Stewart, Pople, J. Chem. Phys. 51, 2657 (1969), zeta = 1.24:
    // phi(0) = sum_i c_i (2 a_i / pi)^(3/4).
    const double a[] = {3.42525091, 0.62391373, 0.16885540};
    const double c[] = {0.15432897, 0.53532814, 0.44463454};
    double phi = 0;
    for (int i = 0; i < 3; ++i)
        phi += c[i] * std::pow(2 * a[i] / M_PI, 0.75);
    ASSERT_EQ(grid.rho.size(), 1u);
    EXPECT_NEAR(grid.rho[0], phi * phi, 1e-7);
}

TEST(Density, EvalDensityGridRejectsElementsOutsideTheBasis)
{
    const double P = 1;
    for (int z : {0, 118, 119, -1})
        EXPECT_ANY_THROW(eval_density_grid({z}, {0}, {0}, {0}, &P, 1, 2, 2, 2, 1)) << z;
}

TEST(Density, EvalDensityGridRejectsMismatchedSizes)
{
    const std::vector<double> P(4, 1);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, P.data(), 2, 2, 2, 2, 1), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {}, P.data(), 1, 2, 2, 2, 1), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, P.data(), 1, 0, 2, 2, 1), std::invalid_argument);
}

TEST(Density, EvalDensityGridRejectsUnrepresentableSampleCounts)
{
    const double P = 1;
    constexpr int large = std::numeric_limits<int>::max();
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, &P, 1, 1 << 30, 1 << 30, 16, 0), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, &P, 1, large, large, 1, 0), std::invalid_argument);
}

TEST(Density, EvalDensityGridRejectsNullDataAndNonfiniteInputs)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double largest = std::numeric_limits<double>::max();
    const double P = 1;
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, nullptr, 1, 1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {nan}, {0}, &P, 1, 1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {largest}, &P, 1, 1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, &P, 1, 1, 1, 1, inf), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, &P, 1, 1, 1, 1, largest), std::invalid_argument);
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, &nan, 1, 1, 1, 1, 0), std::invalid_argument);
}

TEST(Density, EvalDensityGridRejectsOverflowingBohrSpacing)
{
    const double P = 1;
    // Each endpoint converts to a finite value. A single voxel spans twice the padding.
    EXPECT_THROW(eval_density_grid({1}, {0}, {0}, {0}, &P, 1, 1, 1, 1, 5e307), std::invalid_argument);
}
