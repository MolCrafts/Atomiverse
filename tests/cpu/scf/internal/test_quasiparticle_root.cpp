/// @file tests/cpu/scf/internal/test_quasiparticle_root.cpp
/// @brief Unit tests of `cpu::scf::internal::solve_quasiparticle`
///        (cpu/scf/internal/quasiparticle_root.h).

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/quasiparticle_root.h"

using ATV::cpu::scf::internal::solve_quasiparticle;

TEST(SolveQuasiparticle, ReturnsShiftedEnergyWithoutCorrelation) {
    double root = 0;
    EXPECT_TRUE(
        solve_quasiparticle(-0.5, 0.125, [](double) { return 0.0; }, root));
    EXPECT_NEAR(root, -0.375, 1e-12);
}

// One pole: w - e = t/(w - p) is a quadratic. Seeded at e, the solver must
// return the main peak and not the satellite on the far side of the pole.
TEST(SolveQuasiparticle, SelectsMainPeakBesidePole) {
    const double e = -0.5, pole = -0.9, t = 0.01;
    const double half = 0.5 * (e - pole);
    const double main_peak = 0.5 * (e + pole) + std::sqrt(half * half + t);
    double root = 0;
    EXPECT_TRUE(solve_quasiparticle(
        e, 0.0, [&](double w) { return t / (w - pole); }, root));
    EXPECT_NEAR(root, main_peak, 1e-8);
}

TEST(SolveQuasiparticle, ReportsFailureOnNonfiniteSelfEnergy) {
    double root = 0;
    EXPECT_FALSE(solve_quasiparticle(
        -0.5, 0.0,
        [](double) { return std::numeric_limits<double>::infinity(); }, root));
}
