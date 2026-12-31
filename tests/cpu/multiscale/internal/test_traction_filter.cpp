/// @file tests/cpu/multiscale/internal/test_traction_filter.cpp
/// @brief Analytic signed P1 load rows and their work conjugates.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/internal/traction_filter.h"

namespace
{
using ATV::cpu::multiscale::internal::traction_weights;
using ATV::cpu::multiscale::internal::TractionMesh;

TractionMesh square()
{
    return {{0, 1, 2, 3},
            {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
            {{0, 1, 2}, {0, 2, 3}},
            {{0.5, 0.5, 0}, {0.75, 0.25, 0}, {0, 0, 0}},
            1. / 6};
}

TEST(TractionFilter, TractionWeightsMatchesSignedSquareRowsInEitherOrientation)
{
    // The only moment-free direction is d = (1,-1,1,-1). For point load h,
    // the filtered load is h + c d. Testing with M^-1 d = (12,-24,12,-24)
    // gives c = -length² (6h0 - 12h1 + 6h2 - 12h3) / (1 + 36 length²).
    constexpr std::array expected{10, 2, 10, 2, 7, 11, 7, -1, 22, 2, -2, 2};
    auto mesh = square();
    for (int pass = 0; pass < 2; ++pass)
    {
        const auto weights = traction_weights(mesh);
        ASSERT_EQ(weights.size(), expected.size());
        for (std::size_t i = 0; i < weights.size(); ++i)
            EXPECT_NEAR(weights[i], expected[i] / 24., 1e-12);
        mesh.faces = {{3, 2, 0}, {1, 0, 2}};
    }
}

TEST(TractionFilter, TractionWeightsPreservesAffineFieldsAndDualWorkOnUnequalTriangles)
{
    const TractionMesh mesh{{0, 1, 2, 3},
                            {{0, 0, 0}, {1, 0, 0}, {0.5, 0.5, 0}, {0, 0.5, 0}},
                            {{0, 1, 2}, {3, 2, 0}},
                            {{0, 0, 0}, {0.5, 0.25, 0}, {0.125, 0.375, 0}},
                            1. / 8};
    // Here d = (1,-1,2,-2). Projecting onto M^-1 d as above gives
    // c = (-96,-89,192)/3340 for the three sites. Apply these exact rows
    // independently to the prescribed force and virtual displacement.
    constexpr std::array r{2., -3., 5.};
    constexpr std::array u{2., 1., 3., -4.};
    constexpr std::array expected_load{-1877, 708, -247, -1256};
    constexpr std::array expected_motion{1048, 1236, 75};
    const auto weights = traction_weights(mesh);
    ASSERT_EQ(weights.size(), u.size() * r.size());
    std::array<double, 4> load{};
    std::array<double, 3> motion{};
    for (std::size_t s = 0; s < r.size(); ++s)
    {
        double sum = 0;
        double x = 0;
        double y = 0;
        for (std::size_t i = 0; i < u.size(); ++i)
        {
            const double w = weights[s * u.size() + i];
            sum += w;
            x += w * mesh.nodes[i].x();
            y += w * mesh.nodes[i].y();
            motion[s] += w * u[i];
            load[i] -= w * r[s];
        }
        EXPECT_NEAR(sum, 1, 1e-12);
        EXPECT_NEAR(x, mesh.points[s].x(), 1e-12);
        EXPECT_NEAR(y, mesh.points[s].y(), 1e-12);
        EXPECT_NEAR(motion[s], expected_motion[s] / 668., 1e-12);
    }
    for (std::size_t i = 0; i < u.size(); ++i)
        EXPECT_NEAR(load[i], expected_load[i] / 668., 1e-12);
    const double solid_work = std::inner_product(load.begin(), load.end(), u.begin(), 0.);
    const double site_work = std::inner_product(motion.begin(), motion.end(), r.begin(), 0.);
    EXPECT_NEAR(solid_work + site_work, 0, 1e-12);
}

TEST(TractionFilter, TractionWeightsRejectsUncoveredSitesAndQuadrilaterals)
{
    auto mesh = square();
    mesh.points.back() = {-0.01, 0, 0};
    EXPECT_THROW((void)traction_weights(mesh), std::invalid_argument);
    mesh = square();
    mesh.faces = {{0, 1, 2, 3}};
    EXPECT_THROW((void)traction_weights(mesh), std::invalid_argument);
}

TEST(TractionFilter, TractionWeightsRejectsInvalidAndUnresolvedLengths)
{
    auto mesh = square();
    for (double length : {-1., 0., 1e-200, 1e-12, 1e6, 1e200, std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()})
    {
        mesh.length = length;
        EXPECT_THROW((void)traction_weights(mesh), std::invalid_argument);
    }
}

TEST(TractionFilter, TractionWeightsRejectsAnUnresolvedMomentDirection)
{
    // The triangles and smoothing term are resolved, but the transverse
    // moment pivot scales with the square of the narrow patch width.
    const TractionMesh mesh{{0, 1, 2}, {{0, 0, 0}, {1, 0, 0}, {0.5, 1e-7, 0}}, {{0, 1, 2}}, {{0, 0, 0}}, 1e-7};
    EXPECT_THROW((void)traction_weights(mesh), std::invalid_argument);
}
} // namespace
