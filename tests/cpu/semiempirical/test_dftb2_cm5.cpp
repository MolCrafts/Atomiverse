/// @file tests/cpu/semiempirical/test_dftb2_cm5.cpp
#include "../../../src/cpu/semiempirical/dftb2_cm5.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using ATV::cpu::Frame;
using ATV::cpu::semiempirical::internal::dftb2::cm5_charges;

TEST(Dftb2Cm5, Cm5ChargesAtCovalentContact)
{
    // Marenich et al., doi:10.1021/ct200866d. At the sum of the
    // covalent radii [Å], the bond order is one for each special pair.
    struct Pair
    {
        int a, b;
        double distance, transfer;
    };
    constexpr Pair pairs[]{{1, 6, 1.07, .0502}, {1, 7, 1.03, .1747}, {1, 8, .96, .1671},
                           {6, 7, 1.46, .0556}, {6, 8, 1.39, .0234}, {7, 8, 1.35, -.0346}};
    Frame frame(2);
    constexpr std::array gross{.25, .75};
    std::array<double, 2> q{};
    for (const auto& [a, b, distance, transfer] : pairs)
    {
        frame.span(ATV::kAtom_y)[1] = distance;
        cm5_charges(frame, std::array{a, b}, gross, q);
        EXPECT_NEAR(q[0], .25 + transfer, 1e-5);
        EXPECT_NEAR(q[1], .75 - transfer, 1e-5);
        EXPECT_NEAR(q[0] + q[1], 1., 1e-9);
        cm5_charges(frame, std::array{b, a}, gross, q);
        EXPECT_NEAR(q[0], .25 - transfer, 1e-5);
        EXPECT_NEAR(q[1], .75 + transfer, 1e-5);
    }
}

TEST(Dftb2Cm5, Cm5ChargesSumTransfersWithoutChangingLikePairs)
{
    // Two equal O-H bonds with bond order 1/2. H-H contributes zero.
    Frame frame(3);
    const double r = .96 + std::numbers::ln2 / 2.474;
    frame.span(ATV::kAtom_x)[1] = r;
    frame.span(ATV::kAtom_z)[2] = -r;
    std::array<double, 3> q{};
    cm5_charges(frame, std::array{8, 1, 1}, std::array{-.5, .3, .2}, q);
    EXPECT_NEAR(q[0], -.6671, 1e-5);
    EXPECT_NEAR(q[1], .38355, 1e-5);
    EXPECT_NEAR(q[2], .28355, 1e-5);
    EXPECT_NEAR(q[0] + q[1] + q[2], 0., 1e-9);
}

TEST(Dftb2Cm5, Cm5ChargesPreserveAnIsolatedIon)
{
    std::array<double, 1> q{};
    cm5_charges(Frame(1), std::array{1}, std::array{1.}, q);
    EXPECT_EQ(q[0], 1.);
}
} // namespace
