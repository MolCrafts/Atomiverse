/// @file tests/cpu/electronic/test_spectrum.cpp
/// @brief Unit tests of cpu/electronic/spectrum.h.

#include "atomiverse/cpu/electronic/spectrum.h"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

using namespace ATV::cpu::electronic;

namespace {
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
}

TEST(BandEdges, ScanLocatesIndirectGapAndKeepsFirstTie) {
    BandEdges edges;
    edges.scan({{-1, -0.1, 1}, {-1, -0.5, 0.2}, {-1, -0.1, 0.2}}, 2);
    EXPECT_EQ(edges.valence.energy, -0.1);
    EXPECT_EQ(edges.valence.k, 0);
    EXPECT_EQ(edges.valence.band, 1);
    EXPECT_EQ(edges.conduction.energy, 0.2);
    EXPECT_EQ(edges.conduction.k, 1);
    EXPECT_EQ(edges.conduction.band, 2);
    EXPECT_NEAR(edges.gap(), 0.3, 1e-15);
}

TEST(BandEdges, ScanJoinsSpinChannels) {
    BandEdges edges;
    edges.scan({{0, 3}}, 1, 0);
    edges.scan({{1, 2}, {-1, 4}}, 0, 1); // empty channel
    EXPECT_EQ(edges.valence.spin, 0);
    EXPECT_EQ(edges.conduction.spin, 1);
    EXPECT_EQ(edges.conduction.k, 1);
    EXPECT_EQ(edges.gap(), -1);
}

TEST(BandEdges, GapNeedsOccupiedAndEmptyStates) {
    BandEdges occupied;
    occupied.scan({{0}}, 1); // allowed: the caller may not need a gap
    EXPECT_EQ(occupied.conduction.k, -1);
    EXPECT_THROW(occupied.gap(), std::invalid_argument);
    BandEdges empty;
    empty.scan({{0}}, 0);
    EXPECT_THROW(empty.gap(), std::invalid_argument);
}

TEST(BandEdges, ScanRejectsBadSpectrum) {
    BandEdges edges;
    EXPECT_THROW(edges.scan({}, 1), std::invalid_argument);
    EXPECT_THROW(edges.scan({{0, 1}}, -1), std::invalid_argument);
    EXPECT_THROW(edges.scan({{0, 1}, {0}}, 2), std::invalid_argument);
    EXPECT_THROW(edges.scan({{kNan, 1}}, 1), std::invalid_argument);
    EXPECT_THROW(edges.scan({{0, kNan}}, 1), std::invalid_argument);
}

TEST(Spectrum, GaussianDosWeightsEachState) {
    std::vector<double> energy, dos;
    gaussian_dos({0, 1}, {0.25, 0.75}, 0, 1, 2, 1, energy, dos, 1);
    const double norm = std::sqrt(2 * std::numbers::pi);
    ASSERT_EQ(dos.size(), 2u);
    EXPECT_NEAR(dos[0], (0.25 + 0.75 * std::exp(-0.5)) / norm, 1e-15);
    EXPECT_NEAR(dos[1], (0.75 + 0.25 * std::exp(-0.5)) / norm, 1e-15);
}

TEST(Spectrum, GaussianDosIntegratesToOccupation) {
    std::vector<double> energy, dos;
    gaussian_dos({-0.5, 0.5}, {0.25, 0.75}, -1, 1, 2001, 0.05, energy, dos, 2);
    EXPECT_NEAR(integrate_dos_to(energy, dos, 0), 0.5, 1e-12);
    EXPECT_NEAR(integrate_dos_to(energy, dos, 1), 2, 1e-12);
}

TEST(Spectrum, GaussianDosRejectsBadInput) {
    std::vector<double> energy, dos;
    EXPECT_THROW(gaussian_dos({0}, {}, 0, 1, 2, 1, energy, dos, 1),
                 std::invalid_argument);
    EXPECT_THROW(gaussian_dos({0}, {1}, 0, 1, 1, 1, energy, dos, 1),
                 std::invalid_argument);
    EXPECT_THROW(gaussian_dos({0}, {1}, 0, 1, 2, 0, energy, dos, 1),
                 std::invalid_argument);
    EXPECT_THROW(gaussian_dos({0}, {1}, 1, 1, 2, 1, energy, dos, 1),
                 std::invalid_argument);
    EXPECT_THROW(gaussian_dos({0}, {1}, 0, 1, 2, 1, energy, dos, 0),
                 std::invalid_argument);
}

TEST(Spectrum, IntegrateDosToFollowsUnevenGrid) {
    EXPECT_DOUBLE_EQ(integrate_dos_to({0, 1, 2}, {0, 2, 4}, 1.5), 2.25);
    EXPECT_DOUBLE_EQ(integrate_dos_to({0, 1, 3}, {0, 2, 6}, 3), 9);
    EXPECT_DOUBLE_EQ(integrate_dos_to({0, 1, 3}, {0, 2, 6}, 2), 4);
    EXPECT_DOUBLE_EQ(integrate_dos_to({0, 1, 3}, {0, 2, 6}, 9), 9);
    EXPECT_DOUBLE_EQ(integrate_dos_to({0, 1, 3}, {0, 2, 6}, -1), 0);
}

TEST(Spectrum, IntegrateDosToRejectsBadInput) {
    EXPECT_THROW(integrate_dos_to({0, 1}, {0}, 1), std::invalid_argument);
    EXPECT_THROW(integrate_dos_to({0}, {0}, 1), std::invalid_argument);
    EXPECT_THROW(integrate_dos_to({0, 0}, {0, 1}, 1), std::invalid_argument);
    EXPECT_THROW(integrate_dos_to({0, 1}, {0, kNan}, 1), std::invalid_argument);
    EXPECT_THROW(integrate_dos_to({0, 1}, {0, 1}, kNan), std::invalid_argument);
}

TEST(Spectrum, FccBandPathSharesSegmentEndpoints) {
    using Point = std::array<double, 3>;
    const auto path = fcc_band_path(4);
    ASSERT_EQ(path.size(), 16u);
    EXPECT_EQ(path[0], (Point{0, 0, 0}));
    EXPECT_EQ(path[3], (Point{0.5, 0, 0.5}));
    EXPECT_EQ(path[6], (Point{0.5, 0.25, 0.75}));
    EXPECT_EQ(path[9], (Point{0.5, 0.5, 0.5}));
    EXPECT_EQ(path[12], (Point{0, 0, 0}));
    EXPECT_EQ(path[15], (Point{0.375, 0.375, 0.75}));
    EXPECT_THROW(fcc_band_path(1), std::invalid_argument);
}
