#include "atomiverse/cpu/scf/internal/ip_adc2x.h"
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

TEST(IpAdc2x, RootsRetainRepeatedSatellitesWithAllHolesSelected)
{
    const Block integrals = xt::zeros<double>({2, 2, 2, 2});
    const xt::xtensor<double, 2> mij = {{-2., 0.}, {0., -1.}};
    const IpAdc2x op({2, 2, 2}, mij, {-2., -1., 1., 2.}, integrals, integrals, integrals, integrals, integrals);
    // Independent orbitals give -eps_i and eps_a - eps_j - eps_k.
    EXPECT_EQ(op.roots(10), (IpAdc2x::Vector{1, 2, 3, 4, 4, 4, 5, 5, 5, 6}));
}
} // namespace
