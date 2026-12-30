#include "atomiverse/cpu/scf/internal/ip_adc2x.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using ATV::cpu::scf::internal::IpAdc2x;
using ATV::scf::internal::IpAdcSpace;
using Block = IpAdc2x::Block;

// One virtual, one core and one valence. Packed order: x, 00, 01, 10.
// Isolate the terms of the first-order 2h1p block (Schirmer, Cederbaum
// and Walter, Phys. Rev. A 28, 1237). Zero gaps isolate interactions.
struct IpAdc2xTest : testing::Test
{
    IpAdcSpace space{2, 1, 1};
    xt::xtensor<double, 2> mij = xt::zeros<double>({1, 1});
    ATV::cpu::linalg::RealVector eps = {0., 0., 0.};
    Block ovoc = xt::zeros<double>({2, 1, 2, 1});
    Block ovvo = xt::zeros<double>({2, 1, 1, 2});
    Block oovv = xt::zeros<double>({2, 2, 1, 1});
    Block coco = xt::zeros<double>({1, 2, 1, 2});
    Block ccoo = xt::zeros<double>({1, 1, 2, 2});
};

TEST_F(IpAdc2xTest, ApplyExchangesMixedHolesAndProjectsValencePairs)
{
    ccoo(0, 0, 1, 1) = 7;
    coco(0, 1, 0, 1) = 3;
    oovv(0, 0, 0, 0) = 1;
    oovv(1, 1, 0, 0) = 2;
    const IpAdc2x op(space, mij, eps, ovoc, ovvo, oovv, coco, ccoo);
    // (00|11) - (00|aa) - (11|aa) = 4 on both diagonals, (01|10) = 3 across.
    EXPECT_EQ(op.apply({0, 0, 1, 0}), (IpAdc2x::Vector{0, 0, 4, 3}));
    EXPECT_EQ(op.apply({0, 0, 0, 1}), (IpAdc2x::Vector{0, 0, 3, 4}));
}

TEST_F(IpAdc2xTest, ApplyUsesSymmetricExchangeMetric)
{
    ovvo(0, 0, 0, 0) = 2;
    ovoc(0, 0, 1, 0) = 2;
    const IpAdc2x op(space, mij, eps, ovoc, ovvo, oovv, coco, ccoo);
    const auto hole = op.apply({1, 0, 0, 0});
    const auto left = op.apply({0, 0, 1, 0});
    const auto right = op.apply({0, 0, 0, 1});
    // -S B and S diag(2,0) S, S = sqrt(2I-P).
    EXPECT_NEAR(hole[2], -1 - std::numbers::sqrt3, 1e-14);
    EXPECT_NEAR(hole[3], -1 + std::numbers::sqrt3, 1e-14);
    EXPECT_DOUBLE_EQ(left[0], hole[2]);
    EXPECT_DOUBLE_EQ(right[0], hole[3]);
    EXPECT_NEAR(left[2], 2 + std::numbers::sqrt3, 1e-14);
    EXPECT_NEAR(right[3], 2 - std::numbers::sqrt3, 1e-14);
    EXPECT_NEAR(left[3], -1, 1e-14);
    EXPECT_DOUBLE_EQ(right[2], left[3]);
}

TEST_F(IpAdc2xTest, RootsRetainRepeatedSatellitesWithAllHolesSelected)
{
    const Block integrals = xt::zeros<double>({2, 2, 2, 2});
    const xt::xtensor<double, 2> occupied = {{-2., 0.}, {0., -1.}};
    const IpAdc2x op({2, 2, 2}, occupied, {-2., -1., 1., 2.}, integrals, integrals, integrals, integrals, integrals);
    // Independent orbitals give -eps_i and eps_a - eps_j - eps_k.
    EXPECT_EQ(op.roots(10), (IpAdc2x::Vector{1, 2, 3, 4, 4, 4, 5, 5, 5, 6}));
}

TEST_F(IpAdc2xTest, RootsFindIsolatedSatelliteBelowOneHoleState)
{
    // With 97 coordinates the solver starts in a proper subspace. The last
    // virtual has the largest bare gap but both holes attract its particle.
    mij(0, 0) = -1;
    eps.resize({97});
    eps(0) = -1;
    for (int a = 0; a < 96; ++a)
        eps(a + 1) = 0.100 + 0.001 * a;
    ovoc = xt::zeros<double>({1, 96, 1, 1});
    ovvo = xt::zeros<double>({1, 96, 96, 1});
    oovv = xt::zeros<double>({1, 1, 96, 96});
    oovv(0, 0, 95, 95) = 0.7;
    const IpAdc2x op({1, 96, 1}, mij, eps, ovoc, ovvo, oovv, coco, ccoo);
    // D = 0.195 - 2(-1) - 2(0.7) = 0.795 Ha, below the 1 Ha pole.
    EXPECT_NEAR(op.roots(1).at(0), 0.795, 1e-14);
}

TEST_F(IpAdc2xTest, RootsRecoverRelaxedHoleBelowDisconnectedSatellites)
{
    // One hole at 2 Ha couples only to the last double at 3 Ha.
    // All other doubles are isolated at 1.5 Ha, below both diagonals.
    // The lower eigenvalue of [[2,-2],[-2,3]] is (5-sqrt(17))/2.
    mij(0, 0) = -2;
    eps = xt::ones<double>({97});
    eps(0) = -1;
    ovoc = xt::zeros<double>({1, 96, 1, 1});
    ovoc(0, 95, 0, 0) = 2;
    ovvo = xt::zeros<double>({1, 96, 96, 1});
    oovv = xt::zeros<double>({1, 1, 96, 96});
    for (int a = 0; a < 95; ++a)
        oovv(0, 0, a, a) = 0.75;
    const IpAdc2x op({1, 96, 1}, mij, eps, ovoc, ovvo, oovv, coco, ccoo);
    EXPECT_NEAR(op.roots(1).at(0), (5 - std::sqrt(17.)) / 2, 1e-14);
}
} // namespace
