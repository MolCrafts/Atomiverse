/// @file tests/cpu/gpw/test_periodic_wannier.cpp
/// @brief Unit tests of cpu/gpw/periodic_wannier.h. No SCF.

#include "atomiverse/cpu/gpw/periodic_wannier.h"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV::cpu::gpw;

TEST(PeriodicWannier, DiamondBctBondMidpointsLieHalfwayBetweenAtoms)
{
    const double a = 5.43;
    const double t = a / std::numbers::sqrt2;
    const double edges[3] = {t, t, a};
    const double atoms[4][3] = {{0, 0, 0}, {t / 2, t / 2, a / 2}, {t / 2, 0, a / 4}, {0, t / 2, 3 * a / 4}};
    for (const auto& m : diamond_bct_bond_midpoints(a))
    {
        int touching = 0;
        for (const auto& atom : atoms)
        {
            double r2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                const double x = m[d] - atom[d];
                r2 += std::pow(x - edges[d] * std::round(x / edges[d]), 2);
            }
            touching += static_cast<int>(std::abs(std::sqrt(r2) - a * std::numbers::sqrt3 / 8) < 1e-12);
        }
        EXPECT_EQ(touching, 2);
    }
    EXPECT_THROW(diamond_bct_bond_midpoints(-1), std::invalid_argument);
}

TEST(PeriodicWannier, SettersRejectValuesOutsideTheirRangeForGpw)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    PeriodicWannier wannier;
    EXPECT_THROW(wannier.set_k_points({{2, 1, 2}, false, false}), std::invalid_argument);
    EXPECT_THROW(wannier.set_k_points({{2, 2, 2}, false, true}), std::invalid_argument);
    EXPECT_THROW(wannier.set_max_iter(-1), std::invalid_argument);
    EXPECT_THROW(wannier.set_convergence(0), std::invalid_argument);
    EXPECT_THROW(wannier.set_convergence(nan), std::invalid_argument);
    EXPECT_THROW(wannier.set_step(0), std::invalid_argument);
    EXPECT_THROW(wannier.set_projection(ATV::cpu::electronic::GaussianProjection{0.0, {}}), std::invalid_argument);
    EXPECT_TRUE(wannier.projection().has_value());
    wannier.set_projection(std::nullopt);
    EXPECT_FALSE(wannier.projection().has_value());
}

TEST(PeriodicWannier, ComputeRejectsMetal)
{
    GpwDft method{{Kind{molrs::Element::H, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                        GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
                  50.0,
                  ATV::cpu::xc::XCType::PADE};
    method.set_smearing(ATV::electronic::Smearing::fermi_dirac);
    ATV::cpu::Frame frame(2);
    EXPECT_THROW((void)PeriodicWannier{}.compute(method, frame), std::invalid_argument);
}
