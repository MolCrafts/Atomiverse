/// @file tests/cuda/longrange/test_pme_stencil.cu
/// @brief Unit tests of `cuda::kernels::force_matrix_fits`
///        (src/cuda/longrange/pme_stencil.cuh): cells whose off-diagonal
///        entries are round-off keep the two-float force; matrices out of
///        its range do not.
///
/// A file of its own: the header brings in the toolkit's namespace `::cuda`,
/// so the names of this library are written with `ATV::`.

#include "../../../src/cuda/longrange/pme_stencil.cuh"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>

#include "atomiverse/cuda/frame/box.cuh"

namespace
{

// The cell of three lengths and the angle gamma; the other two are 90 deg,
// whose cosine is 6e-17 in FP64.
std::array<double, 9> from_angles(double a, double b, double c, double gamma)
{
    const double right = std::cos(0.5 * std::numbers::pi);
    const double x = b * std::cos(gamma);
    const double y = std::sqrt(b * b - x * x);
    const double yz = (b * c * right - x * c * right) / y;
    return {a, x, c * right, 0, y, yz, 0, 0, std::sqrt(c * c * (1 - right * right) - yz * yz)};
}

bool fits(const std::array<double, 9>& cell, double scale)
{
    ATV::cuda::Box box{};
    box.assign_cell(cell.data());
    double entry[9];
    for (int k = 0; k < 9; ++k)
        entry[k] = scale * box.inv_cell[k];
    return ATV::cuda::kernels::force_matrix_fits(entry);
}

} // namespace

TEST(PmeStencil, ForceMatrixFitsIgnoresRoundOffOfCellGivenByAngles)
{
    const auto right_angled = from_angles(11.5, 11.5, 15.5, 0.5 * std::numbers::pi);
    ASSERT_NE(right_angled[1], 0);
    for (const double scale : {1e-6, 1.0, 1e3})
    {
        EXPECT_TRUE(fits(right_angled, scale));
        EXPECT_TRUE(fits(from_angles(80, 80, 80, 0.5 * std::numbers::pi), scale));
        EXPECT_TRUE(fits(from_angles(60, 60, 90, std::numbers::pi * 2 / 3), scale));
    }
    EXPECT_FALSE(fits(right_angled, 1e-30));
    EXPECT_FALSE(fits(right_angled, 1e30));
}
