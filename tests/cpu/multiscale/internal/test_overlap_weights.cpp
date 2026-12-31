/// @file tests/cpu/multiscale/internal/test_overlap_weights.cpp
#include "atomiverse/cpu/multiscale/internal/overlap_weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include <gtest/gtest.h>

using ATV::cpu::multiscale::internal::axial_weights;
using ATV::cpu::multiscale::internal::overlap_weights;

namespace
{

constexpr auto linear = [] {
    std::array<double, 16> alpha{};
    for (int i = 0; i < 16; ++i)
        alpha[i] = (31 - 2 * i) / 32.;
    return alpha;
}();

} // namespace

TEST(OverlapWeights, AxialWeightsPartitionsAnAsymmetricRampAndInterpolatesLinearHats)
{
    // Equal drops of 1/32 up to the last exterior drop of 1/2. The solid share
    // of layer i is the ramp at its midpoint, (4i+3)/64.
    std::array<double, 16> alpha{};
    for (int i = 0; i < 16; ++i)
        alpha[i] = 1 - (i + 1) / 32.;
    const auto table = axial_weights(alpha);
    for (int x = 0; x <= 16; ++x)
    {
        EXPECT_EQ(table.atom_mass[x], x == 16 ? .25 : 1 - (2 * x + 1) / 64.);
        EXPECT_EQ(table.test_weight[x], x == 16 ? .5 : 1. / 32);
        for (int i = 0; i <= 8; ++i)
            EXPECT_EQ(table.interpolation[9 * x + i], std::max(0., 1 - .5 * std::abs(x - 2 * i)));
    }
    for (int i = 0; i < 8; ++i)
        EXPECT_EQ(table.solid_fraction[i], (4 * i + 3) / 64.);
    // Four adjacent cells on either side, including the exterior shares 0 and 1.
    EXPECT_EQ(table.node_mass.front(), 3. / 16);
    for (int i = 1; i < 8; ++i)
        EXPECT_EQ(table.node_mass[i], (8 * i + 2) / 16.);
    EXPECT_EQ(table.node_mass.back(), 95. / 16);
}

TEST(OverlapWeights, AxialWeightsRejectsInvalidLengthAndUnresolvedDrops)
{
    EXPECT_THROW((void)axial_weights(std::span(linear).first<15>()), std::invalid_argument);
    auto alpha = linear;
    alpha[5] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)axial_weights(alpha), std::invalid_argument);
    alpha = linear;
    alpha[5] = alpha[4];
    EXPECT_THROW((void)axial_weights(alpha), std::invalid_argument);
    alpha = linear;
    alpha.back() = std::nextafter(1e-5, 0.);
    EXPECT_THROW((void)axial_weights(alpha), std::invalid_argument);
}

TEST(OverlapWeights, OverlapWeightsPartitionsLinearSlabsIncludingBothExteriorHalfCells)
{
    const auto table = overlap_weights(linear, 4, 4);
    ASSERT_EQ(table.atom_mass.size(), 272u);
    ASSERT_EQ(table.test_weight.size(), 272u);
    ASSERT_EQ(table.node_mass.size(), 36u);
    ASSERT_EQ(table.interpolation.size(), 272u * 36);
    ASSERT_EQ(table.solid_fraction.size(), 8u);

    // Unit-slab midpoint rule for 1 − x/16. The exterior slabs are constant.
    for (int a = 0; a < 272; ++a)
    {
        const int x = a / 16;
        EXPECT_EQ(table.atom_mass[a], x == 0 ? 63. / 64 : x == 16 ? 1. / 64 : 1 - x / 16.);
        EXPECT_EQ(table.test_weight[a], x == 0 || x == 16 ? 1. / 32 : 1. / 16);
    }
    for (int i = 0; i < 8; ++i)
        EXPECT_EQ(table.solid_fraction[i], (2 * i + 1) / 16.);
    for (int n = 0; n < 36; ++n)
    {
        const int layer = n / 4;
        EXPECT_EQ(table.node_mass[n], n < 4 ? .25 : n >= 32 ? 7.75 : layer);
    }
}

TEST(OverlapWeights, OverlapWeightsConservesMassForAsymmetricProfile)
{
    // αᵢ = 1 − (i+1)²/512. Adjacent square differences give odd
    // numerators for D, and paired squares give 1024 βⱼ = 8j²+12j+5.
    std::array<double, 16> alpha{};
    for (int i = 0; i < 16; ++i)
        alpha[i] = 1 - (i + 1) * (i + 1) / 512.;
    const auto table = overlap_weights(alpha, 6, 8);
    ASSERT_EQ(table.atom_mass.size(), 17u * 48);
    ASSERT_EQ(table.test_weight.size(), 17u * 48);
    ASSERT_EQ(table.node_mass.size(), 9u * 12);
    ASSERT_EQ(table.solid_fraction.size(), 8u);
    for (std::size_t x = 0; x <= 16; ++x)
    {
        EXPECT_EQ(table.atom_mass[48 * x], x == 16 ? .25 : 1 - (2 * x * x + 2 * x + 1) / 1024.);
        EXPECT_EQ(table.test_weight[48 * x], x == 16 ? .5 : (2 * x + 1) / 512.);
    }
    for (int j = 0; j < 8; ++j)
        EXPECT_EQ(table.solid_fraction[j], (8 * j * j + 12 * j + 5) / 1024.);
    EXPECT_EQ(table.node_mass.front(), 5. / 256);
    for (std::size_t j = 1; j < 8; ++j)
        EXPECT_EQ(table.node_mass[12 * j], (16 * j * j + 8 * j + 6) / 256.);
    EXPECT_EQ(table.node_mass.back(), 1505. / 256);

    // Per transverse site, 16 shared slabs plus a half atomic slab and half a coarse cell.
    const auto sum = [](const auto& values) { return std::accumulate(values.begin(), values.end(), 0.); };
    EXPECT_EQ(sum(table.atom_mass) + sum(table.node_mass), 48 * (16 + .5 + 1));
    EXPECT_EQ(sum(table.test_weight), 48);
}

TEST(OverlapWeights, OverlapWeightsInterpolatesTrilinearlyAcrossBothPeriodicSeams)
{
    // Independent tensor product of linear hats evaluated by nearest-image
    // distance on a 4 × 6 torus. The axial distance has no periodic image.
    const auto table = overlap_weights(linear, 4, 6);
    ASSERT_EQ(table.interpolation.size(), 408u * 54);
    const auto hat = [](int distance) { return std::max(0., 1 - .5 * distance); };
    for (int a = 0; a < 408; ++a)
    {
        double sum = 0;
        for (int n = 0; n < 54; ++n)
        {
            const int dx = std::abs(a / 24 - 2 * (n / 6));
            const int dy = std::abs(a / 6 % 4 - 2 * (n / 3 % 2));
            const int dz = std::abs(a % 6 - 2 * (n % 3));
            const double expected = hat(dx) * hat(std::min(dy, 4 - dy)) * hat(std::min(dz, 6 - dz));
            const double value = table.interpolation[54 * a + n];
            ASSERT_EQ(value, expected) << "atom " << a << ", node " << n;
            sum += value;
        }
        EXPECT_EQ(sum, 1.);
    }
}

TEST(OverlapWeights, OverlapWeightsAcceptsSmallestResolvedDropsAndLargestPeriods)
{
    auto alpha = linear;
    alpha[14] = 2e-5;
    alpha[15] = 1e-5;
    const auto table = overlap_weights(alpha, 4, 24);
    ASSERT_EQ(table.test_weight.size(), 17u * 96);
    EXPECT_EQ(table.test_weight[std::size_t{15} * 96], 1e-5);
    EXPECT_EQ(table.test_weight.back(), 1e-5);
    EXPECT_EQ(overlap_weights(alpha, 24, 4).node_mass.size(), 9u * 24);
}

TEST(OverlapWeights, OverlapWeightsRejectsInvalidDimensionsAndProfileLength)
{
    for (int size : {std::numeric_limits<int>::min(), -2, 0, 2, 5, 23, 26, std::numeric_limits<int>::max()})
    {
        EXPECT_THROW((void)overlap_weights(linear, size, 4), std::invalid_argument);
        EXPECT_THROW((void)overlap_weights(linear, 4, size), std::invalid_argument);
    }
    EXPECT_THROW((void)overlap_weights({}, 4, 4), std::invalid_argument);
    EXPECT_THROW((void)overlap_weights(std::span(linear).first<15>(), 4, 4), std::invalid_argument);
    std::array<double, 17> extra{};
    std::ranges::copy(linear, extra.begin());
    extra.back() = 1. / 64;
    EXPECT_THROW((void)overlap_weights(extra, 4, 4), std::invalid_argument);
}

TEST(OverlapWeights, OverlapWeightsRejectsNonfiniteFlatReversedAndUnresolvedSlabs)
{
    for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(), linear[6], linear[6] + .01, linear[6] - 5e-6})
    {
        auto alpha = linear;
        alpha[7] = value;
        EXPECT_THROW((void)overlap_weights(alpha, 4, 4), std::invalid_argument);
    }
    for (double value : {-1., 0., std::nextafter(1e-5, 0.)})
    {
        auto alpha = linear;
        alpha.back() = value;
        EXPECT_THROW((void)overlap_weights(alpha, 4, 4), std::invalid_argument);
        alpha = linear;
        alpha.front() = 1 - value;
        EXPECT_THROW((void)overlap_weights(alpha, 4, 4), std::invalid_argument);
    }
}
