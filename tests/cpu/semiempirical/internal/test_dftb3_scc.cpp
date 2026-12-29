/// @file tests/cpu/semiempirical/internal/test_dftb3_scc.cpp
/// @brief Unit tests of `internal::Dftb3Scc`
///        (cpu/semiempirical/internal/dftb3_scc.h): constructor validation of
///        the Hubbard derivatives.

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/internal/dftb3_scc.h"

using namespace ATV::cpu::semiempirical;

TEST(Dftb3Scc, ConstructorRejectsAllZeroHubbardDerivatives)
{
    const std::vector<double> u{10.0, 10.0};
    const std::vector<double> ud{0.0, 0.0};
    const std::vector<double> r{0.0, 1.0, 1.0, 0.0};
    EXPECT_THROW(internal::Dftb3Scc(u, ud, r), std::invalid_argument);
}

TEST(Dftb3Scc, ConstructorRejectsSizeMismatch)
{
    const std::vector<double> u{10.0, 10.0};
    const std::vector<double> ud{-1.0};
    const std::vector<double> r{0.0, 1.0, 1.0, 0.0};
    EXPECT_THROW(internal::Dftb3Scc(u, ud, r), std::invalid_argument);
}

TEST(Dftb3Scc, GammaChargeDerivativeUsesHalfOnSiteAndBothDirections)
{
    internal::Dftb3Scc k({.4195, .4954}, {-.1857, -.1575}, {0, 2, 2, 0}, {1, 8}, 4.0);
    EXPECT_DOUBLE_EQ(k.gamma_charge_derivative(0, 0), -.1857 / 2);
    EXPECT_NE(k.gamma_charge_derivative(0, 1), k.gamma_charge_derivative(1, 0));
    EXPECT_EQ(k.gamma_charge_distance_derivative(1, 1), 0);
}

TEST(Dftb3Scc, MolecularPotentialSatisfiesEulerIdentityWithDampedHH)
{
    internal::Dftb3Scc k({.4195, .4195, .4954}, {-.1857, -.1857, -.1575}, {0, 3, 1.8, 3, 0, 2, 1.8, 2, 0}, {1, 1, 8},
                         4.0);
    const std::vector<double> q{-.3, -.4, .7};
    std::vector<double> v(3);
    k.molecular_potential(q, v);
    const auto expected = k.potential(q);
    double sum = 0;
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_NEAR(v[i], expected[i], 1e-14);
        sum += v[i] * q[i];
    }
    EXPECT_NEAR(sum, 2 * k.second_order_energy(q) + 3 * k.third_order_energy(q), 1e-14);
}

TEST(Dftb3Scc, RefreshReplacesPairAndOnsiteTerms)
{
    internal::Dftb3Scc k(2);
    k.refresh({.4195, .4954}, {-.1857, -.1575}, {0, 2, 2, 0}, {1, 8}, 4.0);
    const double old = k.gamma(0, 1);
    k.refresh({.4195, .4954}, {-.18, -.1575}, {0, 100, 100, 0}, {1, 8}, 4.0);
    EXPECT_NE(k.gamma(0, 1), old);
    EXPECT_DOUBLE_EQ(k.gamma(0, 1), .01);
    EXPECT_DOUBLE_EQ(k.gamma_charge_derivative(0, 0), -.09);
    EXPECT_DOUBLE_EQ(k.gamma_charge_distance_derivative(1, 0), 0.);
}

TEST(Dftb3Scc, RefreshChangesDirectedDerivativesWithoutChangingOnsiteOrTail)
{
    // Slater integral and product rule at 2 Bohr as in DampedGamma, multiplied by the first site's dU/dq.
    internal::Dftb3Scc k(2);
    const std::vector<double> u{.4195, .4954};
    const std::vector<double> du{-.1857, -.1575};
    k.refresh(u, du, {0, 2, 2, 0}, {1, 8}, 3.5);
    EXPECT_NEAR(k.gamma_charge_derivative(0, 1), du[0] * .338248253937458, 1e-12);
    EXPECT_NEAR(k.gamma_charge_derivative(1, 0), du[1] * .255594370193879, 1e-12);
    EXPECT_NEAR(k.gamma_charge_distance_derivative(0, 1), -du[0] * .262413966775679, 1e-12);
    EXPECT_NEAR(k.gamma_charge_distance_derivative(1, 0), -du[1] * .194888573466976, 1e-12);
    k.refresh(u, du, {0, 2, 2, 0}, {1, 8}, std::nullopt);
    EXPECT_NEAR(k.gamma_charge_derivative(0, 1), du[0] * .299882101966163, 1e-12);
    EXPECT_NEAR(k.gamma_charge_derivative(1, 0), du[1] * .192795302850478, 1e-12);
    EXPECT_DOUBLE_EQ(k.gamma_charge_derivative(0, 0), du[0] / 2);
    k.refresh(u, du, {0, 100, 100, 0}, {1, 8}, 3.5);
    EXPECT_DOUBLE_EQ(k.gamma(0, 1), .01);
    EXPECT_DOUBLE_EQ(k.gamma_distance_derivative(0, 1), -.0001);
    EXPECT_EQ(k.gamma_charge_derivative(0, 1), 0.);
}
