#include "atomiverse/cpu/scf/internal/mp2_pack.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

namespace {
using namespace ATV::cpu::scf;

TEST(Mp2Pack, RiMp2EnergyContractsActivePairsAndScalesSpinChannels) {
    internal::IntegralWorkspace ints;
    SlaterDeterminant det(xt::eye<double>(4), {-1, -1, 1, 1}, {1, 1, 0, 0}, 2);
    RealMatrix B = xt::zeros<double>({16, 1});
    B(2, 0) = B(8, 0) = 1;
    B(7, 0) = B(13, 0) = 2;
    // X = diag(1,2), D = -4. Only the two off-diagonal occupied
    // pairs contribute to SS, each with a single nonzero product of 2.
    const auto all = ri_mp2_energy(ints.view(), det, -10, B, 0, 2, 0.5);
    EXPECT_DOUBLE_EQ(all.e_corr_os, -6.25);
    EXPECT_DOUBLE_EQ(all.e_corr_ss, -2);
    EXPECT_DOUBLE_EQ(all.e_tot, -23.5);
    const auto active = ri_mp2_energy(ints.view(), det, -10, B, 1);
    EXPECT_DOUBLE_EQ(active.e_corr, -4);
    EXPECT_DOUBLE_EQ(active.e_corr_ss, 0);
    EXPECT_EQ(active.frozen, 1);
    EXPECT_TRUE(active.ri);
}

TEST(Mp2Pack, RiMp2EnergyChecksFrozenBoundsBeforeTransformation) {
    internal::IntegralWorkspace ints;
    SlaterDeterminant det(xt::eye<double>(2), {0, 0}, {1, 0}, 1);
    for (int frozen : {-1, 2})
        EXPECT_THROW(ri_mp2_energy(ints.view(), det, -1, {}, frozen),
                     std::invalid_argument);
    const auto empty = ri_mp2_energy(ints.view(), det, -1, {}, 1);
    EXPECT_DOUBLE_EQ(empty.e_corr, 0);
    EXPECT_DOUBLE_EQ(empty.e_tot, -1);
    EXPECT_TRUE(empty.ri);
}

TEST(Mp2Pack, RiMp2EnergyRejectsInvalidActiveDenominators) {
    internal::IntegralWorkspace ints;
    RealMatrix B = xt::ones<double>({9, 1});
    for (double e : {0.0, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
        SlaterDeterminant det(xt::eye<double>(3), {e, -1, 0}, {1, 1, 0}, 2);
        EXPECT_THROW(ri_mp2_energy(ints.view(), det, -1, B),
                     std::invalid_argument);
        EXPECT_DOUBLE_EQ(ri_mp2_energy(ints.view(), det, -1, B, 1).e_corr,
                         -0.5);
    }
}

TEST(Mp2Pack, Ump2EnergyScalesRectangularSpinBlocksAfterExchange) {
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({4, 4, 4, 4});
    // (02|13) = 3, (03|12) = 1 with chemist pair symmetries.
    for (int a : {2, 3}) {
        const int b = 5 - a;
        for (int p : {0, a})
            for (int r : {1, b})
                ints.ERI(p, a - p, r, 1 + b - r) =
                    ints.ERI(r, 1 + b - r, p, a - p) = a == 2 ? 3 : 1;
    }
    RealMatrix alpha = xt::eye<double>(4);
    RealMatrix beta = {{0, 0, 0, 1}, {0, 0, 1, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}};
    SlaterDeterminant det(alpha, {-1, -1, 1, 1}, {1, 1, 0, 0}, 2, beta,
                          {-2, 1, 1, 1}, {1, 0, 0, 0}, 1);
    const auto result = ump2_energy(ints.view(), det, -10, 1.5, 0.5);
    // aa: (3-1)^2 / -4. bb: empty. ab: (3^2+1^2) / -5.
    EXPECT_DOUBLE_EQ(result.e_corr_ss, -1);
    EXPECT_DOUBLE_EQ(result.e_corr_os, -2);
    EXPECT_DOUBLE_EQ(result.e_corr, -3.5);
    EXPECT_DOUBLE_EQ(result.e_tot, -13.5);
}

TEST(Mp2Pack, Ump2EnergyHasOnlyOppositeSpinForOneDoublyOccupiedOrbital) {
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, c, {-1, 1}, {1, 0}, 1);
    const auto result = ump2_energy(ints.view(), det, -1);
    EXPECT_EQ(result.e_corr_ss, 0);
    EXPECT_DOUBLE_EQ(result.e_corr_os, -0.25);
    EXPECT_DOUBLE_EQ(result.e_tot, -1.25);
}

TEST(Mp2Pack, Ump2EnergySkipsEmptyExcitationsEvenWithZeroGaps) {
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {0, 0}, {1, 0}, 1, c, {0, 0}, {0, 0}, 0);
    const auto result = ump2_energy(ints.view(), det, -1);
    EXPECT_EQ(result.e_corr_ss, 0);
    EXPECT_EQ(result.e_corr_os, 0);
    EXPECT_EQ(result.e_tot, -1);
}

TEST(Mp2Pack, Ump2EnergyRejectsInvalidOppositeSpinDenominator) {
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    RealMatrix c = xt::eye<double>(2);
    for (double gap : {0.0, std::numeric_limits<double>::infinity()}) {
        SlaterDeterminant det(c, {0, 0}, {1, 0}, 1, c, {0, gap}, {1, 0}, 1);
        EXPECT_THROW(ump2_energy(ints.view(), det, -1), std::invalid_argument);
    }
}

TEST(Mp2Pack, Ump2EnergyRejectsOverflowingCorrelation) {
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    ints.ERI(0, 1, 0, 1) = std::numeric_limits<double>::max();
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, c, {-1, 1}, {1, 0}, 1);
    EXPECT_THROW(ump2_energy(ints.view(), det, -1), std::invalid_argument);
}
} // namespace
