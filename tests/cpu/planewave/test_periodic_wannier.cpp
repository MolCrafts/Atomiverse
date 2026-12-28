/// @file tests/cpu/planewave/test_periodic_wannier.cpp
/// @brief Unit tests of cpu/planewave/periodic_wannier.h. No SCF.

#include "atomiverse/cpu/planewave/periodic_wannier.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV::cpu::pw;

TEST(PeriodicWannier, DiamondBondMidpointsLieHalfwayToNeighbors)
{
    const double a = 5.43;
    for (const auto& m : diamond_bond_midpoints(a))
    {
        EXPECT_NEAR(std::hypot(m[0], m[1], m[2]), a * std::sqrt(3.0) / 8, 1e-14);
        EXPECT_GT(m[0] * m[1] * m[2], 0);
    }
    EXPECT_THROW(diamond_bond_midpoints(0), std::invalid_argument);
}

TEST(PeriodicWannier, ComputeRejectsSmearing)
{
    PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 15.0, 1};
    method.set_smearing(ATV::electronic::Smearing::gaussian);
    EXPECT_THROW((void)PeriodicWannier{}.compute(method, ATV::cpu::Frame(2)), std::invalid_argument);
}

TEST(PeriodicWannier, SettersRejectValuesOutsideTheirRange)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    PeriodicWannier wannier;
    EXPECT_THROW(wannier.set_k_points({{2, 0, 2}, true, false}), std::invalid_argument);
    EXPECT_THROW(wannier.set_k_points({{2, 2, 2}, true, true}), std::invalid_argument);
    EXPECT_THROW(wannier.set_max_iter(-1), std::invalid_argument);
    EXPECT_NO_THROW(wannier.set_max_iter(0));
    for (const double bad : {0.0, -1.0, nan})
    {
        EXPECT_THROW(wannier.set_convergence(bad), std::invalid_argument);
        EXPECT_THROW(wannier.set_step(bad), std::invalid_argument);
        EXPECT_THROW(wannier.set_projection(ATV::cpu::electronic::GaussianProjection{bad, {}}), std::invalid_argument);
    }
}
