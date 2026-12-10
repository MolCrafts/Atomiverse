/// @file tests/cpu/potentials/test_eam_potential.cpp
/// @brief Unit tests of `cpu::EAMPotential` (cpu/potentials/eam_potential.h):
///        the table lookup, the embedding function and the analytic
///        derivatives of the pair and density functions (Sutton-Chen).

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/potentials/eam_potential.h"

using namespace ATV;

/// The lookup constructor throws rather than inventing a fallback.
TEST(EAMPotential, ConstructorThrowsOnUnsupportedElementOrParameterization) {
    EXPECT_NO_THROW(cpu::EAMPotential(molrs::Element::Cu, "sutton-chen"));
    EXPECT_THROW(
        cpu::EAMPotential(molrs::Element::Cu, "no-such-parameterization"),
        std::out_of_range);
    EXPECT_THROW(cpu::EAMPotential(molrs::Element::C, "sutton-chen"),
                 std::out_of_range);
}

/// The embedding function is nonlinear — the property that makes EAM many-body.
/// If F were linear in rho, EAM would collapse to a pair potential.
TEST(EAMPotential, FIsNonlinearBindingWithFiniteSlope) {
    const cpu::EAMPotential p(molrs::Element::Cu, "sutton-chen");
    // F(2 rho) != 2 F(rho) for a sqrt embedding.
    const double rho = 3.0;
    EXPECT_GT(std::fabs(p.F(2.0 * rho) - 2.0 * p.F(rho)), 1e-6);
    // F is negative (binding) and dF is negative and finite away from zero.
    EXPECT_LT(p.F(rho), 0.0);
    EXPECT_LT(p.dF(rho), 0.0);
    // rho = 0 must not produce a NaN even though sqrt has infinite slope there.
    EXPECT_TRUE(std::isfinite(p.dF(0.0)));
}

/// Analytic derivatives of phi and f match finite differences.
TEST(EAMPotential, DphiAndDfMatchFiniteDifference) {
    const cpu::EAMPotential p(molrs::Element::Cu, "sutton-chen");
    const double h = 1e-6;
    for (double r : {2.2, 2.556, 3.0, 4.5, 6.0}) {
        const double dphi_fd = (p.phi(r + h) - p.phi(r - h)) / (2 * h);
        const double df_fd = (p.f(r + h) - p.f(r - h)) / (2 * h);
        EXPECT_NEAR(p.dphi(r), dphi_fd, 1e-6 * std::fabs(dphi_fd) + 1e-9);
        EXPECT_NEAR(p.df(r), df_fd, 1e-6 * std::fabs(df_fd) + 1e-9);
    }
}
