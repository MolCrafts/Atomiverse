#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace {
using ATV::cpu::gpw::internal::sample_kpoints;

TEST(GpwKSampling, GammaCenterShiftsEvenAxesAndKeepsOddAxes) {
    const int mesh[3] = {2, 1, 3};
    const auto full = sample_kpoints(mesh, false, {}, {}, true);
    ASSERT_EQ(full.size(), 6u);
    for (std::size_t i = 0; i < full.size(); ++i) {
        EXPECT_DOUBLE_EQ(full[i].frac[0], i < 3 ? 0.0 : 0.5);
        EXPECT_DOUBLE_EQ(full[i].frac[1], 0);
        EXPECT_DOUBLE_EQ(full[i].frac[2], (static_cast<int>(i % 3) - 1) / 3.0);
        EXPECT_DOUBLE_EQ(full[i].weight, 1.0 / 6);
    }
    const auto standard = sample_kpoints(mesh, false, {}, {});
    EXPECT_DOUBLE_EQ(standard.front().frac[0], -0.25);
    EXPECT_DOUBLE_EQ(standard.back().frac[0], 0.25);
}

TEST(GpwKSampling, GammaAndZoneBoundaryKeepTheirWeightsUnderTimeReversal) {
    const int mesh[3] = {1, 1, 4};
    const auto folded = sample_kpoints(mesh, true, {}, {}, true);
    ASSERT_EQ(folded.size(), 3u);
    for (const auto& k : folded)
        EXPECT_DOUBLE_EQ(k.weight, std::abs(k.frac[2]) == 0.25 ? 0.5 : 0.25);
    EXPECT_DOUBLE_EQ(folded[0].frac[2], -0.25);
    EXPECT_DOUBLE_EQ(folded[1].frac[2], 0);
    EXPECT_DOUBLE_EQ(folded[2].frac[2], 0.5);
}

TEST(GpwKSampling, ExplicitPointsRejectMeshCentering) {
    const int mesh[3] = {1, 1, 1};
    const std::array<std::array<double, 3>, 1> points{{{0.25, 0, 0}}};
    EXPECT_THROW(sample_kpoints(mesh, false, points, std::array{1.0}, true),
                 std::invalid_argument);
}

TEST(GpwKSampling, ExplicitWeightsAreRelativeToTheirTotal) {
    const int mesh[3] = {1, 1, 1};
    const std::array<std::array<double, 3>, 2> points{{{0, 0, 0}, {0, 0, 0.5}}};
    const double large = std::numeric_limits<double>::max();
    for (const auto weights : {std::array{1.0, 3.0}, std::array{0.25, 0.75},
                               std::array{large / 3, large}}) {
        const auto sampled = sample_kpoints(mesh, false, points, weights);
        ASSERT_EQ(sampled.size(), 2u);
        EXPECT_DOUBLE_EQ(sampled[0].weight, 0.25);
        EXPECT_DOUBLE_EQ(sampled[1].weight, 0.75);
        EXPECT_DOUBLE_EQ(sampled[1].frac[2], 0.5);
    }
    EXPECT_THROW(sample_kpoints(
                     mesh, false, points,
                     std::array{std::numeric_limits<double>::infinity(), 1.0}),
                 std::invalid_argument);
}

TEST(GpwKSampling, ExplicitZeroAndSignedWeightsKeepTheirPoints) {
    const int mesh[3] = {1, 1, 1};
    const std::array<std::array<double, 3>, 2> points{{{0, 0, 0}, {0, 0, 0.5}}};
    for (const auto weights : {std::array{0.0, 1.0}, std::array{-1.0, 3.0},
                               std::array{-2.0, -6.0}}) {
        const auto sampled = sample_kpoints(mesh, false, points, weights);
        ASSERT_EQ(sampled.size(), points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            EXPECT_DOUBLE_EQ(sampled[i].frac[2], points[i][2]);
            EXPECT_DOUBLE_EQ(sampled[i].weight,
                             weights[i] / (weights[0] + weights[1]));
        }
    }
    EXPECT_THROW(sample_kpoints(mesh, false, points, std::array{0.0, 0.0}),
                 std::invalid_argument);
    EXPECT_THROW(sample_kpoints(mesh, false, points, std::array{-1.0, 1.0}),
                 std::invalid_argument);
}
} // namespace
