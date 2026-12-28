/// @file tests/cpu/gpw/internal/test_ot.cpp
/// @brief Unit tests of the orbital-transformation kernels
///        (cpu/gpw/internal/ot.h).

#include <array>
#include <complex>

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/gpw/internal/ot.h"

using ATV::cpu::gpw::internal::diagonalize_subspace_k;
using ATV::cpu::gpw::internal::occupied_eigenvectors;
using ATV::cpu::linalg::CplxMatrix;
using ATV::cpu::linalg::RealMatrix;

TEST(OccupiedEigenvectors, SpanLowestOrthonormalSolutionsOfHcEqualsSce)
{
    const RealMatrix h = {{-1.0, 0.3, 0.1}, {0.3, 0.5, -0.2}, {0.1, -0.2, -0.4}};
    const RealMatrix s = {{1.0, 0.2, 0.0}, {0.2, 1.0, 0.1}, {0.0, 0.1, 1.0}};
    const RealMatrix c = occupied_eigenvectors(h, s, 2);
    ASSERT_EQ(c.shape(0), 3u);
    ASSERT_EQ(c.shape(1), 2u);
    const RealMatrix sc = xt::linalg::dot(s, c);
    const RealMatrix hc = xt::linalg::dot(h, c);
    const RealMatrix overlap = xt::linalg::dot(xt::transpose(c), sc);
    const RealMatrix eps = xt::linalg::dot(xt::transpose(c), hc);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            EXPECT_NEAR(overlap(i, j), i == j ? 1.0 : 0.0, 1e-12);
    // Stationary: H C lies in the span of S C.
    const RealMatrix residual = hc - RealMatrix(xt::linalg::dot(sc, eps));
    for (const double r : residual)
        EXPECT_NEAR(r, 0.0, 1e-12);
    // The third solution lies above: tr(S^-1 H) is the sum of all three.
    const RealMatrix all = occupied_eigenvectors(h, s, 3);
    const RealMatrix e3 = xt::linalg::dot(xt::transpose(all), RealMatrix(xt::linalg::dot(h, all)));
    EXPECT_LT(eps(0, 0), eps(1, 1));
    EXPECT_LT(eps(1, 1), e3(2, 2));
}

TEST(Ot, DiagonalizeSubspaceKKeepsTheDirectionOfTheDensity)
{
    using Cplx = std::complex<double>;
    const CplxMatrix h = {{{-1.0, 0.0}, {0.3, 0.2}, {0.1, -0.1}},
                          {{0.3, -0.2}, {0.5, 0.0}, {-0.2, 0.4}},
                          {{0.1, 0.1}, {-0.2, -0.4}, {-0.4, 0.0}}};
    const CplxMatrix s = {{{1.0, 0.0}, {0.2, 0.1}, {0.0, 0.0}},
                          {{0.2, -0.1}, {1.0, 0.0}, {0.1, 0.0}},
                          {{0.0, 0.0}, {0.1, 0.0}, {1.0, 0.0}}};
    const CplxMatrix start = {{{0.9, 0.1}, {0.2, 0.0}}, {{0.1, -0.3}, {0.8, 0.2}}, {{0.0, 0.4}, {-0.5, 0.1}}};
    const CplxMatrix before = ATV::cpu::linalg::lowdin_orthonormalize_k(start, s);
    const CplxMatrix direction = {{{0.3, -0.1}, {0.1, 0.5}}, {{-0.2, 0.0}, {0.4, 0.1}}, {{0.7, 0.2}, {0.0, -0.3}}};
    CplxMatrix c = before;
    CplxMatrix d = direction;
    const auto energies = diagonalize_subspace_k(c, h, s, std::array{&d});

    const CplxMatrix band = ATV::cpu::linalg::c_dagger_mul(c, ATV::cpu::linalg::c_mul(h, c));
    ASSERT_EQ(energies.size(), 2u);
    EXPECT_LT(energies[0], energies[1]);
    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t j = 0; j < 2; ++j)
            EXPECT_NEAR(std::abs(band(i, j) - (i == j ? energies[i] : 0.0)), 0.0, 1e-12);
    }
    EXPECT_GT(std::abs(c(0, 0) - before(0, 0)), 0.01);
    // The first-order change of the density along the direction is d C†.
    for (std::size_t mu = 0; mu < 3; ++mu)
    {
        for (std::size_t nu = 0; nu < 3; ++nu)
        {
            Cplx change = 0;
            for (std::size_t o = 0; o < 2; ++o)
                change += d(mu, o) * std::conj(c(nu, o)) - direction(mu, o) * std::conj(before(nu, o));
            EXPECT_NEAR(std::abs(change), 0.0, 1e-12);
        }
    }
}
