#include <complex>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"

namespace
{
using ATV::cpu::gpw::internal::NetMullikenBlock;
using ATV::cpu::linalg::RealMatrix;

TEST(NetMullikenBlock, ApplyDifferentiatesCrossContractions)
{
    RealMatrix p = {{0.4, 0.8, 0.2}, {0.8, 0.5, 0.1}, {0.2, 0.1, 0.6}};
    RealMatrix s = {{1., 0.1, -0.3}, {0.1, 1., 0.2}, {-0.3, 0.2, 1.}};
    RealMatrix q = xt::zeros<double>({2, 2});
    RealMatrix h = xt::zeros<double>({3, 3});
    auto energy = [&] {
        h.fill(0.);
        return NetMullikenBlock({0, 2}, 2., s).apply(h, p, q);
    };
    EXPECT_NEAR(energy(), 0.48 - 2 * 0.0036, 1e-15);
    EXPECT_DOUBLE_EQ(q(0, 1), -0.06);
    EXPECT_DOUBLE_EQ(h(1, 1), 0.);
    const double dp = h(0, 2) + h(2, 0);
    const double ds = -4 * q(0, 1) * p(0, 2);
    auto derivative = [&](RealMatrix& m) {
        constexpr double step = 1e-5;
        const double original = m(0, 2);
        m(0, 2) = m(2, 0) = original + step;
        double plus = energy();
        m(0, 2) = m(2, 0) = original - step;
        double minus = energy();
        m(0, 2) = m(2, 0) = original;
        return (plus - minus) / (2 * step);
    };
    EXPECT_NEAR(derivative(p), dp, 1e-10);
    EXPECT_NEAR(derivative(s), ds, 1e-10);
}

TEST(NetMullikenBlock, AddPotentialUsesOnlyFrozenOnSiteOverlaps)
{
    // Q_02 = P_02 S_02 = -0.06. For U=2 the off-diagonal
    // derivative -U Q_20 S_02 is -0.036, with no intersite contribution.
    RealMatrix s = {{1., 0.1, -0.3}, {0.1, 1., 0.2}, {-0.3, 0.2, 1.}};
    const NetMullikenBlock block({0, 2}, 2., s);
    RealMatrix h = xt::zeros<double>({3, 3});
    block.add_potential(h, {{0.4, -0.06}, {-0.06, 0.6}});
    EXPECT_NEAR(h(0, 0), 0.2, 1e-15);
    EXPECT_NEAR(h(2, 2), -0.2, 1e-15);
    EXPECT_NEAR(h(0, 2), -0.036, 1e-15);
    EXPECT_EQ(h(2, 0), h(0, 2));
    EXPECT_EQ(h(1, 2), 0.);
}

TEST(DftPlusU, AddDftuPotentialCplxWeightsThePathOverlap)
{
    using C = std::complex<double>;
    using ATV::cpu::linalg::CplxMatrix;
    // Direct anticommutator for the (0,2) block [[2,1],[1,-1]].
    // H_01 = S_01 + S_21/2, H_02 = 1 + S_02/2.
    const RealMatrix v = {{2., 0., 1.}, {0., 0., 0.}, {1., 0., -1.}};
    const CplxMatrix s = {
        {C(1), C(0, 0.2), C(0.1, -0.3)}, {C(0, -0.2), C(1), C(0.4, 0.1)}, {C(0.1, 0.3), C(0.4, -0.1), C(1)}};
    CplxMatrix h = xt::zeros<C>({3, 3});
    ATV::cpu::gpw::internal::add_dftu_potential_cplx(h, v, s);
    EXPECT_NEAR(std::abs(h(0, 0) - 2.1), 0., 1e-15);
    EXPECT_NEAR(std::abs(h(2, 2) + 0.9), 0., 1e-15);
    EXPECT_EQ(h(1, 1), C(0));
    EXPECT_NEAR(std::abs(h(0, 1) - C(0.2, 0.15)), 0., 1e-15);
    EXPECT_NEAR(std::abs(h(0, 2) - C(1.05, -0.15)), 0., 1e-15);
    EXPECT_NEAR(std::abs(h(1, 2) - C(-0.2, -0.15)), 0., 1e-15);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            EXPECT_NEAR(std::abs(h(i, j) - std::conj(h(j, i))), 0., 1e-15);
    }
}

TEST(DftPlusU, AddDftuPotentialCplxLeavesZeroCorrectionUnchanged)
{
    using C = std::complex<double>;
    using ATV::cpu::linalg::CplxMatrix;
    const CplxMatrix s = {{C(1), C(0, 0.4)}, {C(0, -0.4), C(1)}};
    CplxMatrix h = s;
    const auto original = h;
    ATV::cpu::gpw::internal::add_dftu_potential_cplx(h, xt::zeros<double>({2, 2}), s);
    EXPECT_EQ(h, original);
}

TEST(DftPlusU, BuildDftuPotentialKWeightsOccupationsBeforeProjection)
{
    using C = std::complex<double>;
    using ATV::cpu::linalg::CplxMatrix;
    const CplxMatrix p = {{C(0.3), C(0, 0.2)}, {C(0, -0.2), C(0.6)}};
    const CplxMatrix a = {{C(1), C(0, 0.4)}, {C(0, -0.4), C(1)}};
    const CplxMatrix b = {{C(1), C(0, -0.2)}, {C(0, 0.2), C(1)}};
    // Only AO 0 is selected. Re(PS)_00 is 0.38 at a, 0.26 at b.
    // Weighted 1:1:2 the three samples give n=0.29, U=2 Ha.
    RealMatrix v;
    const double energy = ATV::cpu::gpw::internal::build_dftu_potential_k(
        {p, p, p}, {a, b, b}, {0.25, 0.25, 0.5}, 0, 1, false, {{0, 0}, {1, 0}}, {1, 2}, {{0, 2.}}, {1}, v);
    EXPECT_NEAR(energy, 0.29 * 0.71, 1e-15);
    EXPECT_NEAR(v(0, 0), 0.42, 1e-15);
    EXPECT_EQ(v(1, 1), 0.);
    EXPECT_EQ(v(0, 1), 0.);
}
} // namespace
