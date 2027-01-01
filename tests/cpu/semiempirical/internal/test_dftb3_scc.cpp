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

TEST(Dftb3Scc, MolecularHessianDifferentiatesHalfOnsiteCoefficient)
{
    // E(q) = U q²/2 + U' q³/6 for the molecular on-site term.
    const internal::Dftb3Scc k({.4195}, {-.1857}, {0}, {1}, 4.);
    EXPECT_DOUBLE_EQ(k.molecular_hessian({.3})[0], .4195 - .3 * .1857);
}

TEST(Dftb3Scc, MolecularHessianCombinesDirectedTermsSymmetrically)
{
    // Product rule for the damped Slater integral at 2 Bohr (see Refresh above).
    const internal::Dftb3Scc k({.4195, .4954}, {-.1857, -.1575}, {0, 2, 2, 0}, {1, 8}, 3.5);
    const std::vector<double> q{-.2, .3};
    const auto f = k.molecular_hessian(q);
    const double g01 = -.1857 * .338248253937458;
    const double g10 = -.1575 * .255594370193879;
    EXPECT_NEAR(f[0], .4195 - .1857 * q[0] + (2. / 3) * g01 * q[1], 1e-12);
    EXPECT_NEAR(f[1], k.gamma(0, 1) + (2. / 3) * (q[0] * g01 + q[1] * g10), 1e-12);
    EXPECT_EQ(f[2], f[1]);
    EXPECT_NEAR(f[3], .4954 - .1575 * q[1] + (2. / 3) * g10 * q[0], 1e-12);
    // Euler's theorem for the linear and quadratic parts of the potential.
    const auto v2 = k.second_order_potential(q);
    const auto v3 = k.third_order_potential(q);
    for (std::size_t a = 0; a < q.size(); ++a)
        EXPECT_NEAR(f[2 * a] * q[0] + f[2 * a + 1] * q[1], v2[a] + 2 * v3[a], 1e-13);
}

TEST(Dftb3Scc, MolecularHessianReducesToGammaForExplicitZeroDerivatives)
{
    const internal::Dftb3Scc k({.4195, .4954}, {0, 0}, {0, 2, 2, 0}, {1, 8}, 4.);
    const auto f = k.molecular_hessian({-.2, .2});
    EXPECT_DOUBLE_EQ(f[0], .4195);
    EXPECT_DOUBLE_EQ(f[1], k.gamma(0, 1));
    EXPECT_DOUBLE_EQ(f[2], f[1]);
    EXPECT_DOUBLE_EQ(f[3], .4954);
}

TEST(Dftb3Scc, RefreshDiagonalRetainsOnlyLocalCubicResponse)
{
    internal::Dftb3Scc kernel(2);
    EXPECT_THROW((void)kernel.cluster_neighbors(0), std::runtime_error);
    const std::vector<double> u{.4195, .4954};
    const std::vector<double> du{-.1857, -.1575};
    const std::vector<double> q{-.2, .2};
    kernel.refresh(u, du, {0, 2, 2, 0}, {1, 8}, std::nullopt, true);
    const auto response = kernel.molecular_hessian(q);
    EXPECT_DOUBLE_EQ(response[0], u[0] + du[0] * q[0]);
    EXPECT_DOUBLE_EQ(response[1], kernel.gamma(0, 1));
    EXPECT_DOUBLE_EQ(response[3], u[1] + du[1] * q[1]);
    EXPECT_EQ(kernel.gamma_charge_distance_derivative(0, 1), 0.);
    EXPECT_EQ(kernel.gamma_charge_distance_derivative(1, 0), 0.);
    kernel.refresh(u, du, {0, 2, 2, 0}, {1, 8}, std::nullopt);
    EXPECT_NE(kernel.gamma_charge_distance_derivative(0, 1), 0.);
}
