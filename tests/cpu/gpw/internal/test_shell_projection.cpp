/// @file tests/cpu/gpw/internal/test_shell_projection.cpp
/// @brief Analytic two-orbital symmetric Löwdin projections.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <numbers>

#include "atomiverse/cpu/gpw/internal/shell_projection.h"

using ATV::cpu::gpw::internal::GpwAtom;
using ATV::cpu::gpw::internal::ShellProjection;
using ATV::cpu::linalg::CplxMatrix;

namespace
{
// exp(-r²) has squared norm (pi/2)^(3/2).
GpwAtom atom(int z, double scale)
{
    GpwAtom a;
    a.z = z;
    a.basis_l = {0};
    a.basis = {{{1.0, {0, 0, 0}, {0, 0, 0}, scale * std::pow(2 / std::numbers::pi, 0.75)}}};
    return a;
}
} // namespace

TEST(ShellProjection, WeightsUndoIndependentScalesAndPreserveRotatedTrace)
{
    using namespace std::complex_literals;
    // Normalized S has off-diagonal 4i/5. Its positive root is
    // [[2,i],[-i,2]]/sqrt(5). Gram-Schmidt columns start at e1.
    for (const double scale : {1.0, 3.0})
    {
        const ShellProjection projection({atom(8, scale), atom(14, 1 / scale)});
        const CplxMatrix metric{{scale * scale, 0.8i}, {-0.8i, 1 / (scale * scale)}};
        const CplxMatrix c{{1 / scale, -4.0i / (3 * scale)}, {0.0, 5 * scale / 3}};
        const auto weights = projection.weights(metric, c);
        EXPECT_NEAR(weights[0][0], 0.8, 1e-13);
        EXPECT_NEAR(weights[0][1], 0.2, 1e-13);
        EXPECT_NEAR(weights[1][0], 0.2, 1e-13);
        EXPECT_NEAR(weights[1][1], 0.8, 1e-13);
        auto rotated = c;
        for (int row = 0; row < 2; ++row)
        {
            rotated(row, 0) = (c(row, 0) + 1i * c(row, 1)) / std::numbers::sqrt2;
            rotated(row, 1) = (c(row, 0) - 1i * c(row, 1)) / std::numbers::sqrt2;
        }
        const auto block = projection.weights(metric, rotated);
        for (int ch = 0; ch < 2; ++ch)
            EXPECT_NEAR(block[0][ch] + block[1][ch], 1, 1e-13);
    }
}

TEST(ShellProjection, WeightsKeepOnlyTheSuppliedColumnAtRankOne)
{
    const ShellProjection projection({atom(1, 1), atom(8, 1)});
    const CplxMatrix metric{{1., 1.}, {1., 1.}};
    auto column = CplxMatrix::from_shape({2, 1});
    column.fill(0.5);
    const auto weights = projection.weights(metric, column);
    ASSERT_EQ(weights.size(), 1u);
    EXPECT_NEAR(weights[0][0], 0.5, 1e-13);
    EXPECT_NEAR(weights[0][1], 0.5, 1e-13);
}

TEST(ShellProjection, ConstructorRejectsMissingAndInvalidTagsAndZeroNorm)
{
    auto a = atom(8, 1);
    a.basis_l.clear();
    EXPECT_THROW((void)ShellProjection({a}), std::invalid_argument);
    a.basis_l = {-1};
    EXPECT_THROW((void)ShellProjection({a}), std::invalid_argument);
    EXPECT_THROW((void)ShellProjection({atom(1, 0)}), std::invalid_argument);
}

TEST(ShellProjection, WeightsRejectInconsistentDimensionsAndIndefiniteMetric)
{
    const ShellProjection projection({atom(1, 1), atom(8, 1)});
    const CplxMatrix bad{{1., 2.}, {2., 1.}};
    EXPECT_THROW((void)projection.weights(bad, bad), std::runtime_error);
    EXPECT_THROW((void)projection.weights(bad, CplxMatrix::from_shape({1, 2})), std::invalid_argument);
}
