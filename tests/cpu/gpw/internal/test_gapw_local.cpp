/// @file Analytic monopole tests for the electrostatic first variation.
#include "atomiverse/cpu/gpw/internal/gapw_local.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

TEST(GapwLocal, HartreeDifferentiatesHardAndCompensatingSelfEnergy)
{
    // h=Y00^2 exp(-r²) * 4/sqrt(pi) carries one electron. The
    // compensation carries its full moment with exponent 4. Each
    // normalized Gaussian of exponent a has J=sqrt(a/(2pi)).
    constexpr double pi = std::numbers::pi;
    const ATV::cpu::gpw::internal::GapwLocal local({1, {{0, 0.5}}, 0, 1, 4, 0}, 160, ATV::cpu::gpw::GapwTerm::hartree);
    const double amplitude = 4 / std::sqrt(pi);
    const double hard[] = {amplitude};
    const double soft[] = {0.};
    double q[1] = {};
    double vh[1] = {};
    double vs[1] = {};
    std::vector<double> scratch;
    const auto center = local.hartree(hard, soft, scratch, q, vh, vs);
    EXPECT_NEAR(q[0], std::sqrt(4 * pi), 1e-12);
    EXPECT_NEAR(center.e_h - center.e_0, -1 / std::sqrt(2 * pi), 1e-11);
    EXPECT_NEAR(vh[0], -2 / (amplitude * std::sqrt(2 * pi)), 1e-11);
    // dJ[s+g]/ds includes the Coulomb interaction of unit Gaussians
    // 2 sqrt(a b / (pi (a+b))) minus the compensation self derivative.
    EXPECT_NEAR(vs[0], (2 * std::sqrt(4 / (5 * pi)) - 4 / std::sqrt(2 * pi)) / amplitude, 1e-11);
}

TEST(GapwLocal, AddGridAdjointUsesTheSameMomentOnBothBranches)
{
    // Unit constant voltage couples to charge q00/sqrt(4pi).
    const ATV::cpu::gpw::internal::GapwLocal local({1, {{0, 0.5}}, 1, 1, 4, 0}, 160, ATV::cpu::gpw::GapwTerm::hartree);
    const double dual[] = {1 / std::sqrt(4 * std::numbers::pi)};
    double vh[1] = {};
    double vs[1] = {};
    local.add_grid_adjoint(dual, vh, vs);
    EXPECT_NEAR(vh[0], std::sqrt(std::numbers::pi) / 4, 1e-13);
    EXPECT_DOUBLE_EQ(vs[0], vh[0]);
}
