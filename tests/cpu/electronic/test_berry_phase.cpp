/// @file tests/cpu/electronic/test_berry_phase.cpp
/// @brief Unit tests of cpu/electronic/berry_phase.h.

#include "atomiverse/cpu/electronic/berry_phase.h"

#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

using namespace ATV::cpu::electronic;
using ATV::cpu::linalg::CplxMatrix;
using std::numbers::pi;
using Cplx = std::complex<double>;

namespace {
double phase_of(const std::vector<Cplx>& dets) {
    return phase_from_link_dets(dets);
}
} // namespace

TEST(BerryPhase, StringKpointsOrdersTransverseBlocks) {
    for (int dir = 0; dir < 3; ++dir) {
        const auto points = string_kpoints(dir, 2, 4);
        ASSERT_EQ(points.size(), 16u);
        for (int i = 0; i < 16; ++i) {
            EXPECT_EQ(points[i][dir], 0.25 * (i % 4));
            EXPECT_EQ(points[i][(dir + 1) % 3], 0.5 * (i / 8));
            EXPECT_EQ(points[i][(dir + 2) % 3], 0.5 * ((i / 4) % 2));
        }
    }
}

TEST(BerryPhase, StringKpointsRejectsInvalidMeshOrAxis) {
    EXPECT_THROW(string_kpoints(-1, 1, 2), std::invalid_argument);
    EXPECT_THROW(string_kpoints(3, 1, 2), std::invalid_argument);
    EXPECT_THROW(string_kpoints(0, 0, 2), std::invalid_argument);
    EXPECT_THROW(string_kpoints(0, 1, 1), std::invalid_argument);
}

TEST(BerryPhase, DeterminantPivotsAndKeepsSign) {
    const CplxMatrix a{{0, 2, 0}, {Cplx(0, 1), 5, 0}, {7, 1, 3}};
    // Expand along the last column: 3 · (0·5 − 2·i).
    EXPECT_NEAR(std::abs(determinant(a) - Cplx(0, -6)), 0, 1e-14);
    EXPECT_EQ(determinant(CplxMatrix{{1, 2}, {2, 4}}), 0.0);
    EXPECT_THROW(determinant(CplxMatrix(xt::ones<Cplx>({2, 3}))),
                 std::invalid_argument);
}

TEST(BerryPhase, PhaseFromLinkDetsSumsPhasesAndIgnoresModulus) {
    EXPECT_NEAR(phase_of({std::polar(0.3, 0.4), std::polar(7.0, -1.1),
                          std::polar(0.05, 0.9)}),
                0.4 - 1.1 + 0.9, 1e-12);
}

TEST(BerryPhase, PhaseFromLinkDetsWrapsAcrossBranchCut) {
    for (double sign : {-1., 1.}) {
        const auto z = std::polar(1e-10, sign * 0.75 * pi);
        EXPECT_NEAR(phase_of({z, z}), -sign * pi / 2, 1e-14);
    }
    const auto third = std::polar(1.0, 2 * pi / 3);
    EXPECT_NEAR(phase_of({third, third, third}), 0, 1e-12);
}

TEST(BerryPhase, PhaseFromLinkDetsRejectsBrokenStrings) {
    EXPECT_THROW(phase_of({}), std::invalid_argument);
    EXPECT_THROW(phase_of({1., 1e-12}), std::invalid_argument);
    EXPECT_THROW(phase_of({1., std::nan("")}), std::invalid_argument);
}

// Phases on both sides of ±π, and a first string far from the others.
TEST(BerryPhase, AverageStringPhaseIgnoresBranchAndOrder) {
    const std::vector<double> phases{0.9 * pi, -0.9 * pi, -0.9 * pi};
    const std::vector<double> reversed(phases.rbegin(), phases.rend());
    const double expected = -2.9 * pi / 3; // mean of 1.1π, 1.1π, 0.9π minus 2π
    EXPECT_NEAR(average_string_phase(phases), expected, 1e-12);
    EXPECT_NEAR(average_string_phase(reversed), expected, 1e-12);
    const std::vector<double> spread{-0.5, 2.0, 2.4, 2.6};
    EXPECT_NEAR(average_string_phase(spread), 1.625, 1e-12);
    EXPECT_THROW(average_string_phase({}), std::invalid_argument);
}

TEST(BerryPhase, PolarizationQuantumFollowsValenceParity) {
    const std::vector<double> silicon{4, 4}, hydride{1, 7};
    EXPECT_EQ(polarization_quantum(silicon, true), 2);
    EXPECT_EQ(polarization_quantum(hydride, true), 1);
    EXPECT_EQ(polarization_quantum(silicon, false), 1);
}

TEST(BerryPhase, WrapCenteredIncludesPositiveEndpoint) {
    for (int shift : {-3, 0, 2}) {
        EXPECT_DOUBLE_EQ(wrap_centered(shift - 0.5, 1), 0.5);
        EXPECT_DOUBLE_EQ(wrap_centered(shift + 0.5, 1), 0.5);
        EXPECT_DOUBLE_EQ(wrap_centered(2 * shift + 1.25, 2), -0.75);
    }
    EXPECT_THROW(wrap_centered(1, 0), std::invalid_argument);
}
