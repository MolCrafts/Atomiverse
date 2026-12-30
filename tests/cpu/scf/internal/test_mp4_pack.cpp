#include "atomiverse/cpu/scf/internal/mp4_pack.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

namespace
{
using namespace ATV::cpu::scf;

TEST(Mp4Pack, Mp4EnergyCancelsDisconnectedPairs)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({4, 4, 4, 4});
    SlaterDeterminant det(xt::eye<double>(4), {-1, -1, 1, 1}, {1, 1, 0, 0}, 2);
    for (int i = 0; i < 2; ++i)
    {
        const int a = i + 2;
        ints.ERI(i, a, i, a) = ints.ERI(a, i, i, a) = ints.ERI(i, a, a, i) = ints.ERI(a, i, a, i) = 1.;
    }
    const auto result = mp4_energy(ints.view(), det, 0.);
    // Independent pair amplitudes −1/4 give a joint numerator −1/2.
    // Q = (−1/2)²/(−8) − (−1/2)·2·(1/4)². Normalization alone gives 1/16.
    EXPECT_DOUBLE_EQ(result.e_corr_mp2, -0.5);
    EXPECT_DOUBLE_EQ(result.e_corr_q, 1. / 32.);
}

TEST(Mp4Pack, Mp4EnergyReturnsReferenceForFullFreeze)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    SlaterDeterminant det(xt::eye<double>(2), {-1, 1}, {1, 0}, 1);
    const auto result = mp4_energy(ints.view(), det, -2., 1);
    EXPECT_EQ(result.frozen, 1);
    EXPECT_DOUBLE_EQ(result.e_tot, -2.);
    EXPECT_DOUBLE_EQ(result.e_corr, 0.);
}

TEST(Mp4Pack, Mp4EnergyReturnsReferenceWithoutVirtuals)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({1, 1, 1, 1});
    SlaterDeterminant det(xt::eye<double>(1), {-1}, {1}, 1);
    EXPECT_DOUBLE_EQ(mp4_energy(ints.view(), det, -2.).e_tot, -2.);
}

TEST(Mp4Pack, Mp4EnergyRejectsInvalidDenominators)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    for (double energy : {-2., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        SlaterDeterminant det(xt::eye<double>(2), {-1., energy}, {1, 0}, 1);
        EXPECT_THROW(mp4_energy(ints.view(), det, 0.), std::invalid_argument);
    }
}
} // namespace
