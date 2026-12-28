/// @file tests/cpu/gpw/test_periodic_wannier.cpp
/// @brief Unit tests of cpu/gpw/periodic_wannier.h. No SCF.

#include "atomiverse/cpu/gpw/periodic_wannier.h"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV::cpu::gpw;

TEST(PeriodicWannier, DiamondBctBondMidpointsLieHalfwayBetweenAtoms) {
    const double a = 5.43, t = a / std::sqrt(2.0);
    const double edges[3] = {t, t, a};
    const double atoms[4][3] = {{0, 0, 0},
                                {t / 2, t / 2, a / 2},
                                {t / 2, 0, a / 4},
                                {0, t / 2, 3 * a / 4}};
    for (const auto& m : diamond_bct_bond_midpoints(a)) {
        int touching = 0;
        for (const auto& atom : atoms) {
            double r2 = 0;
            for (int d = 0; d < 3; ++d) {
                const double x = m[d] - atom[d];
                r2 += std::pow(x - edges[d] * std::round(x / edges[d]), 2);
            }
            touching +=
                std::abs(std::sqrt(r2) - a * std::sqrt(3.0) / 8) < 1e-12;
        }
        EXPECT_EQ(touching, 2);
    }
    EXPECT_THROW(diamond_bct_bond_midpoints(-1), std::invalid_argument);
}

TEST(PeriodicWannier, ComputeRejectsMetalAndBadParameters) {
    GpwDft method{{Kind{molrs::Element::H,
                        GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                        GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
                  50.0,
                  ATV::cpu::xc::XCType::PADE};
    method.n_occ = 1;
    ATV::cpu::Frame frame(2);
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
    method.smearing = ATV::electronic::Smearing::fermi_dirac;
    rejects([](auto&) {});
}
