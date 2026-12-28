/// @file tests/cpu/planewave/test_periodic_wannier.cpp
/// @brief Unit tests of cpu/planewave/periodic_wannier.h. No SCF.

#include "atomiverse/cpu/planewave/periodic_wannier.h"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV::cpu::pw;

TEST(PeriodicWannier, DiamondBondMidpointsLieHalfwayToNeighbors) {
    const double a = 5.43;
    for (const auto& m : diamond_bond_midpoints(a)) {
        EXPECT_NEAR(std::hypot(m[0], m[1], m[2]), a * std::sqrt(3.0) / 8,
                    1e-14);
        EXPECT_GT(m[0] * m[1] * m[2], 0);
    }
    EXPECT_THROW(diamond_bond_midpoints(0), std::invalid_argument);
}

TEST(PeriodicWannier, ComputeRejectsSmearingAndBadParameters) {
    PW method{
        {std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
        15.0,
        1};
    const ATV::cpu::Frame frame(2);
    const auto rejects = [&](auto change) {
        PeriodicWannier wannier;
        change(wannier);
        EXPECT_THROW(wannier.compute(method, frame), std::invalid_argument);
    };
    rejects([](auto& w) { w.k_mesh = 0; });
    rejects([](auto& w) { w.max_iter = -1; });
    rejects([](auto& w) { w.tol = 0; });
    rejects([](auto& w) { w.step = 0; });
    rejects([](auto& w) { w.proj_alpha_ang = 0; });
    method.smearing = ATV::electronic::Smearing::gaussian;
    rejects([](auto&) {});
}
