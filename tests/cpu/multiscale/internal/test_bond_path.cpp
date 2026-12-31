/// @file tests/cpu/multiscale/internal/test_bond_path.cpp
/// @brief Strict radial membership and simultaneous crossings of linear segments.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/multiscale/internal/bond_path.h"

namespace
{
using ATV::cpu::multiscale::internal::BondDrift;
using ATV::cpu::multiscale::internal::BondPath;
using ATV::cpu::multiscale::internal::CrossingKind;

TEST(BondPath, ConstructorFindsBothPassagesThroughEverySphere)
{
    // |r(t)|^2 = 9 + (12t - 6)^2. Neither endpoint is on the neighbor list.
    std::array input{BondDrift{0, 1, {-6, 0, 3}, {6, 0, 3}}};
    const BondPath path(2, input, 2, 4, 5, 6);
    input[0].start.x() = 0;
    ASSERT_EQ(path.bonds().size(), 1U);
    EXPECT_EQ(path.bonds()[0].start.x(), -6);
    EXPECT_EQ(path.sites(), 2);
    EXPECT_EQ(path.inner(), 4);
    EXPECT_EQ(path.cutoff(), 5);
    constexpr std::array radii{6., 5., 4., 4., 5., 6.};
    ASSERT_EQ(path.events().size(), radii.size());
    for (std::size_t k = 0; k < radii.size(); ++k)
    {
        const auto& event = path.events()[k];
        const int change = k < 3 ? 1 : -1;
        EXPECT_EQ(event.kind, CrossingKind::simple);
        EXPECT_EQ(event.bond, 0U);
        EXPECT_EQ(event.radius, radii[k]);
        EXPECT_EQ(event.change, change);
        EXPECT_NEAR(event.time, 0.5 - change * std::sqrt(radii[k] * radii[k] - 9) / 12, 2e-16);
    }
}

TEST(BondPath, ConstructorCountsOnlyTheInteriorSideOfAnEndpoint)
{
    // At t=0 and t=1 exact equality is outside. Reverse each track to test both directions.
    std::array input{BondDrift{0, 1, {5, 0, 0}, {4, 0, 0}}, BondDrift{0, 2, {5, 0, 0}, {6, 0, 0}},
                     BondDrift{0, 3, {4, 0, 0}, {5, 0, 0}}, BondDrift{0, 4, {6, 0, 0}, {5, 0, 0}}};
    for (bool reverse : {false, true})
    {
        if (reverse)
        {
            for (auto& bond : input)
                std::swap(bond.start, bond.end);
        }
        const BondPath path(5, input, 2, 3, 5, 7);
        constexpr std::array changes{1, 0, -1, 0};
        ASSERT_EQ(path.events().size(), changes.size());
        for (std::size_t k = 0; k < changes.size(); ++k)
        {
            const auto& event = path.events()[k];
            EXPECT_EQ(event.bond, reverse ? (k + 2) % 4 : k);
            EXPECT_EQ(event.kind, CrossingKind::simple);
            EXPECT_EQ(event.time, k < 2 ? 0 : 1);
            EXPECT_EQ(event.offset, 0);
            EXPECT_EQ(event.change, changes[k]);
        }
    }
}

TEST(BondPath, ConstructorDistinguishesConstantContactAndTangency)
{
    // The 3-4-5 triangle stays on the sphere. The other squared distances are 25 + z(t)^2.
    const std::array input{BondDrift{0, 1, {3, 4, 0}, {3, 4, 0}}, BondDrift{0, 2, {5, 0, -1}, {5, 0, 1}},
                           BondDrift{0, 3, {5, 0, 0}, {5, 0, 1}}, BondDrift{0, 4, {5, 0, 1}, {5, 0, 0}}};
    const BondPath path(5, input, 2, 4, 5, 7);
    constexpr std::array indices{0U, 2U, 1U, 3U};
    constexpr std::array times{0., 0., 0.5, 1.};
    ASSERT_EQ(path.events().size(), times.size());
    for (std::size_t k = 0; k < times.size(); ++k)
    {
        const auto& event = path.events()[k];
        EXPECT_EQ(event.bond, indices[k]);
        EXPECT_EQ(event.kind, k == 0 ? CrossingKind::constant : CrossingKind::tangent);
        EXPECT_EQ(event.time, times[k]);
        EXPECT_EQ(event.change, 0);
    }
}

TEST(BondPath, ConstructorOrdersCoincidentRootsAndAllowsAnImageExchange)
{
    // Four simple roots at t=1/3. The first two images have disjoint open interaction intervals.
    const std::array input{BondDrift{0, 1, {5.25, 0, 0}, {4.5, 0, 0}}, BondDrift{0, 1, {-4.75, 0, 0}, {-5.5, 0, 0}},
                           BondDrift{0, 2, {6.75, 0, 0}, {7.5, 0, 0}}, BondDrift{0, 3, {3.75, 0, 0}, {4.5, 0, 0}}};
    const BondPath path(4, input, 2, 4, 5, 7);
    constexpr std::array order{3U, 0U, 1U, 2U};
    ASSERT_EQ(path.events().size(), order.size());
    for (std::size_t k = 0; k < order.size(); ++k)
    {
        const auto& event = path.events()[k];
        EXPECT_EQ(event.bond, order[k]);
        EXPECT_EQ(event.change, k == 1 ? 1 : -1);
        EXPECT_EQ(event.time, 1. / 3);
        EXPECT_EQ(event.offset, path.events().front().offset);
        EXPECT_NEAR(event.offset, 0x1p-54 / 3, 1e-32);
    }
}

TEST(BondPath, ConstructorSeparatesDistinctRootsWithTheSameRoundedTime)
{
    // For the exact binary endpoints evaluate (R^2 - x.x)/(x.d + sqrt((x.d)^2 + d.d*(R^2 - x.x)))
    // with d = end - x at 90 decimal digits. The positive roots differ only in their low parts.
    std::array input{
        BondDrift{0, 1, {5.415, 3.61, 1.805}, {5.56129430481498, 3.8294414572224693, 1.8781471524074898}},
        BondDrift{0, 2, {1.805, 5.415, 3.61}, {1.9512943048149796, 5.6344414572224695, 3.6831471524074897}}};
    for (bool reverse : {false, true})
    {
        if (reverse)
        {
            for (auto& bond : input)
                std::swap(bond.start, bond.end);
        }
        const BondPath path(3, input, 2, 5.85, 6.5, 6.8);
        ASSERT_EQ(path.events().size(), 2U);
        const auto& a = path.events().front();
        const auto& b = path.events().back();
        EXPECT_EQ(a.bond, reverse ? 0U : 1U);
        EXPECT_EQ(b.bond, reverse ? 1U : 0U);
        EXPECT_EQ(a.change, reverse ? 1 : -1);
        EXPECT_EQ(a.radius, 6.8);
        EXPECT_EQ(a.time, b.time);
        EXPECT_NEAR(a.time, reverse ? 0.8178844154191292 : 0.1821155845808708, 2e-16);
        EXPECT_NEAR(b.offset - a.offset, 1.709734588855467e-18, 1e-31);
    }
}

TEST(BondPath, ConstructorRejectsOverlappingImagesEvenWhenBothStartOutside)
{
    // Midpoints lie inside the cutoff sphere, while both endpoints lie outside.
    const std::array input{BondDrift{0, 1, {3, -6, 0}, {3, 6, 0}}, BondDrift{0, 1, {3, -7, 0}, {3, 5, 0}}};
    EXPECT_THROW(BondPath(2, input, 2, 4, 5, 7), std::invalid_argument);
    const std::array duplicate{BondDrift{0, 1, {3, 0, 0}, {3, 0, 0}}, BondDrift{0, 1, {-3, 0, 0}, {-3, 0, 0}}};
    EXPECT_THROW(BondPath(2, duplicate, 2, 4, 5, 7), std::invalid_argument);
}

TEST(BondPath, ConstructorChecksTheExactMinimumAlongTheWholeSegment)
{
    // The minimum of (6t - 3)^2 + y^2 occurs at t=1/2.
    std::array input{BondDrift{0, 1, {-3, 2, 0}, {3, 2, 0}}};
    EXPECT_THROW(BondPath(2, input, 2, 4, 5, 7), std::invalid_argument);
    input[0].start.y() = input[0].end.y() = std::nextafter(2., 3.);
    EXPECT_NO_THROW(BondPath(2, input, 2, 4, 5, 7));
    input[0].start.y() = input[0].end.y() = 0;
    EXPECT_THROW(BondPath(2, input, 2, 4, 5, 7), std::invalid_argument);
    input[0].start.x() = 2;
    EXPECT_THROW(BondPath(2, input, 2, 4, 5, 7), std::invalid_argument);
}

TEST(BondPath, ConstructorRejectsInconsistentEndpointMembership)
{
    // For these exact binary inputs 25 - x^2 - y^2 = 719272842361470935 / 2^110,
    // but the native squared norm rounds to 25.
    std::array input{BondDrift{0, 1, {0.1, 4.998999899979995, 0}, {0, 6, 0}}};
    EXPECT_THROW(BondPath(2, input, 2, 4, 5, 7), std::invalid_argument);
    std::swap(input[0].start, input[0].end);
    EXPECT_THROW(BondPath(2, input, 2, 4, 5, 7), std::invalid_argument);
}

TEST(BondPath, ConstructorRejectsUnresolvedDurations)
{
    // sqrt(25-y^2) differs from 5 by about y^2/10. Distinct roots near 1/3
    // can occupy the same grid cell or have the same two-part representation.
    for (double y : {0x1p-80, 0x1p-54})
    {
        const std::array input{BondDrift{0, 1, {4.5, 0, 0}, {6, 0, 0}}, BondDrift{0, 2, {4.5, y, 0}, {6, y, 0}}};
        EXPECT_THROW(BondPath(3, input, 2, 4, 5, 7), std::invalid_argument);
    }
    std::array endpoint{BondDrift{0, 1, {5, 0x1p-80, 0}, {4.5, 0x1p-80, 0}}};
    EXPECT_THROW(BondPath(2, endpoint, 2, 4, 5, 7), std::invalid_argument);
    std::swap(endpoint[0].start, endpoint[0].end);
    EXPECT_THROW(BondPath(2, endpoint, 2, 4, 5, 7), std::invalid_argument);
}

TEST(BondPath, ConstructorValidatesIndicesRadiiAndCoordinates)
{
    EXPECT_TRUE(BondPath(4096, {}, 2, 4, 5, 1e4).events().empty());
    EXPECT_THROW(BondPath(1, {}, 2, 4, 5, 7), std::invalid_argument);
    EXPECT_THROW(BondPath(4097, {}, 2, 4, 5, 7), std::invalid_argument);
    EXPECT_THROW(BondPath(2, {}, 0, 4, 5, 7), std::invalid_argument);
    EXPECT_THROW(BondPath(2, {}, 2, 5, 5, 7), std::invalid_argument);
    EXPECT_THROW(BondPath(2, {}, 2, 4, 5, 10001), std::invalid_argument);
    EXPECT_THROW(BondPath(2, {}, 2, 4, std::numeric_limits<double>::quiet_NaN(), 7), std::invalid_argument);
    std::array input{BondDrift{0, 2, {9, 0, 0}, {9, 0, 0}}, BondDrift{0, 1, {9, 0, 0}, {9, 0, 0}}};
    EXPECT_THROW(BondPath(3, input, 2, 4, 5, 7), std::invalid_argument);
    std::swap(input[0], input[1]);
    EXPECT_THROW(BondPath(2, input, 2, 4, 5, 7), std::invalid_argument);
    input[0].i = 1;
    EXPECT_THROW(BondPath(3, input, 2, 4, 5, 7), std::invalid_argument);
    input[0].i = 0;
    for (double value : {10001., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        input[0].end.z() = value;
        EXPECT_THROW(BondPath(3, input, 2, 4, 5, 7), std::invalid_argument);
    }
}

} // namespace
