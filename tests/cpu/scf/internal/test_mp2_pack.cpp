#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/mp2_pack.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

namespace
{
using namespace ATV::cpu::scf;

TEST(Mp2Pack, RiMp2EnergyContractsActivePairsAndScalesSpinChannels)
{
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

TEST(Mp2Pack, RiMp2EnergyChecksFrozenBoundsBeforeTransformation)
{
    internal::IntegralWorkspace ints;
    SlaterDeterminant det(xt::eye<double>(2), {0, 0}, {1, 0}, 1);
    for (int frozen : {-1, 2})
        EXPECT_THROW(ri_mp2_energy(ints.view(), det, -1, {}, frozen), std::invalid_argument);
    const auto empty = ri_mp2_energy(ints.view(), det, -1, {}, 1);
    EXPECT_DOUBLE_EQ(empty.e_corr, 0);
    EXPECT_DOUBLE_EQ(empty.e_tot, -1);
    EXPECT_TRUE(empty.ri);
}

TEST(Mp2Pack, RiMp2EnergyRejectsInvalidActiveDenominators)
{
    internal::IntegralWorkspace ints;
    RealMatrix B = xt::ones<double>({9, 1});
    for (double e : {0.0, 1.0, std::numeric_limits<double>::quiet_NaN()})
    {
        SlaterDeterminant det(xt::eye<double>(3), {e, -1, 0}, {1, 1, 0}, 2);
        EXPECT_THROW(ri_mp2_energy(ints.view(), det, -1, B), std::invalid_argument);
        EXPECT_DOUBLE_EQ(ri_mp2_energy(ints.view(), det, -1, B, 1).e_corr, -0.5);
    }
}

TEST(Mp2Pack, RiUmp2EnergyScalesRectangularSpinChannelsAcrossPanels)
{
    internal::IntegralWorkspace ints;
    RealMatrix alpha = xt::eye<double>(4);
    RealMatrix beta = {{0, 0, 0, 1}, {0, 0, 1, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}};
    SlaterDeterminant det(alpha, {-1, -1, 1, 1}, {1, 1, 0, 0}, 2, beta, {-2, 1, 1, 1}, {1, 0, 0, 0}, 1);
    RealMatrix B = xt::zeros<double>({16, 33});
    B(2, 32) = B(8, 32) = 1;
    B(7, 32) = B(13, 32) = 2;
    // X_alpha = diag(1,2), X_beta = [0,2,0]. The last auxiliary
    // plane alone gives aa = 4 / -4, bb = 0, ab = (4 + 16) / -5.
    const auto result = ri_ump2_energy(ints.view(), det, -10, B, 1.5, 0.5);
    EXPECT_TRUE(result.ri);
    EXPECT_EQ(result.frozen, 0);
    EXPECT_DOUBLE_EQ(result.e_corr_os, -4);
    EXPECT_DOUBLE_EQ(result.e_corr_ss, -1);
    EXPECT_DOUBLE_EQ(result.e_corr, -6.5);
    EXPECT_DOUBLE_EQ(result.e_tot, -16.5);
}

TEST(Mp2Pack, RiUmp2EnergySkipsEmptySpinChannels)
{
    internal::IntegralWorkspace ints;
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, c, {0, 0}, {0, 0}, 0);
    // One electron cannot make a double excitation.
    const auto result = ri_ump2_energy(ints.view(), det, -0.5, xt::ones<double>({4, 1}));
    EXPECT_DOUBLE_EQ(result.e_corr, 0);
    EXPECT_DOUBLE_EQ(result.e_tot, -0.5);
}

TEST(Mp2Pack, RiUmp2EnergyUsesIndependentOrbitalsForEqualPopulations)
{
    internal::IntegralWorkspace ints;
    RealMatrix c = xt::eye<double>(2);
    RealMatrix beta = {{0.6, -0.8}, {0.8, 0.6}};
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, beta, {-2, 1}, {1, 0}, 1);
    RealMatrix B = {{0}, {1}, {1}, {0}};
    // X_alpha = 1, X_beta = 0.6^2 - 0.8^2. Only ab contributes.
    const auto result = ri_ump2_energy(ints.view(), det, -3, B);
    EXPECT_NEAR(result.e_corr_os, -0.28 * 0.28 / 5, 1e-15);
    EXPECT_DOUBLE_EQ(result.e_corr_ss, 0);
}

TEST(Mp2Pack, RiUmp2EnergyRejectsInvalidGapsAndFits)
{
    internal::IntegralWorkspace ints;
    RealMatrix c = xt::eye<double>(2);
    RealMatrix B = xt::ones<double>({4, 1});
    for (double e : {0., 1., std::numeric_limits<double>::quiet_NaN()})
    {
        SlaterDeterminant det(c, {0, 0}, {1, 0}, 1, c, {e, 0}, {1, 0}, 1);
        EXPECT_THROW(ri_ump2_energy(ints.view(), det, -1, B), std::invalid_argument);
    }
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, c, {-2, 1}, {1, 0}, 1);
    const auto excited = det.with_occupation(SlaterDeterminant::Spin::beta, 0, 1);
    EXPECT_THROW(ri_ump2_energy(ints.view(), excited, -1, B), std::invalid_argument);
    EXPECT_THROW(ri_ump2_energy(ints.view(), det, -1, {}), std::invalid_argument);
    B(1, 0) = B(2, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(ri_ump2_energy(ints.view(), det, -1, B), std::invalid_argument);
}

TEST(Mp2Pack, Romp2EnergyUsesSpinFockDiagonalsWithPackedIntegrals)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 3;
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    for (int p : {0, 2})
    {
        for (int q : {0, 2})
            ints.ERI(p, 2 - p, q, 2 - q) = 3;
    }
    internal::ExactJK cache;
    cache.prepare(ints.view());
    ints.ERI = {};

    RealMatrix c = xt::eye<double>(3);
    SlaterDeterminant det(c, {0, 0, 0}, {1, 1, 0}, 2, c, {0, 0, 0}, {1, 0, 0}, 1);
    RealMatrix fa = {{-2, 0, 0}, {0, -1, 0}, {0, 0, 1}};
    RealMatrix fb = {{-3, 0, 0}, {0, 1, 0}, {0, 0, 3}};
    const auto result = romp2_energy(ints.view(), det, fa, fb, -10, 1, 1, &cache);
    // Only (02|02) contributes, with denominator -2 -3 -1 -3.
    EXPECT_DOUBLE_EQ(result.e_corr_os, -1);
    EXPECT_DOUBLE_EQ(result.e_corr_ss, 0);
    EXPECT_DOUBLE_EQ(result.e_tot, -11);
}

TEST(Mp2Pack, Ump2EnergyScalesRectangularSpinBlocksAfterExchange)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({4, 4, 4, 4});
    // (02|13) = 3, (03|12) = 1 with chemist pair symmetries.
    for (int a : {2, 3})
    {
        const int b = 5 - a;
        for (int p : {0, a})
        {
            for (int r : {1, b})
                ints.ERI(p, a - p, r, 1 + b - r) = ints.ERI(r, 1 + b - r, p, a - p) = a == 2 ? 3 : 1;
        }
    }
    RealMatrix alpha = xt::eye<double>(4);
    RealMatrix beta = {{0, 0, 0, 1}, {0, 0, 1, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}};
    SlaterDeterminant det(alpha, {-1, -1, 1, 1}, {1, 1, 0, 0}, 2, beta, {-2, 1, 1, 1}, {1, 0, 0, 0}, 1);
    const auto result = ump2_energy(ints.view(), det, -10, 1.5, 0.5);
    // aa: (3-1)^2 / -4. bb: empty. ab: (3^2+1^2) / -5.
    EXPECT_DOUBLE_EQ(result.e_corr_ss, -1);
    EXPECT_DOUBLE_EQ(result.e_corr_os, -2);
    EXPECT_DOUBLE_EQ(result.e_corr, -3.5);
    EXPECT_DOUBLE_EQ(result.e_tot, -13.5);

    // No shells exist here, so a dense reconstruction cannot mask a
    // failure to consume the exact packed rows.
    ints.n_basis = 4;
    internal::ExactJK cache;
    cache.prepare(ints.view());
    ints.ERI = {};
    const auto packed = ump2_energy(ints.view(), det, -10, 1.5, 0.5, &cache);
    EXPECT_DOUBLE_EQ(packed.e_corr_ss, result.e_corr_ss);
    EXPECT_DOUBLE_EQ(packed.e_corr_os, result.e_corr_os);
    EXPECT_DOUBLE_EQ(packed.e_tot, result.e_tot);
}

TEST(Mp2Pack, Ump2EnergyRestoresScreenedNonzeroOppositeSpinIntegral)
{
    ATV::cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_x)[i] = 8. * i;
        frame.span(ATV::kAtom_y)[i] = frame.span(ATV::kAtom_z)[i] = 0.;
    }
    internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    internal::ExactJK cache;
    cache.prepare(ints.view());
    ASSERT_TRUE(cache.cached());
    double row[4];
    cache.unpack_coulomb_cache_row(1, row);
    ASSERT_EQ(row[1], 0.);
    const double integral = ints.view().eri_working()(0, 1, 0, 1);
    ASSERT_GT(integral, 0.);
    // The only excitation samples (01|01). Its small nonzero energy
    // cannot be certified from a screened value of zero.
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, c, {-1, 1}, {1, 0}, 1);
    const auto result = ump2_energy(ints.view(), det, -1, 1, 1, &cache);
    EXPECT_DOUBLE_EQ(result.e_corr_os, -integral * integral / 4);
}

TEST(Mp2Pack, Ump2EnergyIncludesLastOccupiedColumnAcrossPanels)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({19, 19, 19, 19});
    // The last occupied alpha orbital couples to the only occupied beta
    // orbital. Both same-spin blocks vanish for this single integral.
    for (int p : {16, 18})
    {
        for (int r : {0, 1})
            ints.ERI(p, 34 - p, r, 1 - r) = ints.ERI(r, 1 - r, p, 34 - p) = 2.;
    }
    RealMatrix c = xt::eye<double>(19);
    RealVector ea = xt::ones<double>({19});
    RealVector eb = ea;
    RealVector fa = xt::zeros<double>({19});
    RealVector fb = fa;
    for (int i = 0; i < 17; ++i)
    {
        ea(i) = -1.;
        fa(i) = 1.;
    }
    eb(0) = -1.;
    fb(0) = 1.;
    const SlaterDeterminant det(c, ea, fa, 17, c, eb, fb, 1);
    const auto result = ump2_energy(ints.view(), det, -10.);
    EXPECT_DOUBLE_EQ(result.e_corr_os, -1.);
    EXPECT_EQ(result.e_corr_ss, 0.);
}

TEST(Mp2Pack, Ump2EnergyHasOnlyOppositeSpinForOneDoublyOccupiedOrbital)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, c, {-1, 1}, {1, 0}, 1);
    const auto result = ump2_energy(ints.view(), det, -1);
    EXPECT_EQ(result.e_corr_ss, 0);
    EXPECT_DOUBLE_EQ(result.e_corr_os, -0.25);
    EXPECT_DOUBLE_EQ(result.e_tot, -1.25);
}

TEST(Mp2Pack, Ump2EnergySkipsEmptyExcitationsEvenWithZeroGaps)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {0, 0}, {1, 0}, 1, c, {0, 0}, {0, 0}, 0);
    const auto result = ump2_energy(ints.view(), det, -1);
    EXPECT_EQ(result.e_corr_ss, 0);
    EXPECT_EQ(result.e_corr_os, 0);
    EXPECT_EQ(result.e_tot, -1);
}

TEST(Mp2Pack, Ump2EnergyRejectsInvalidOppositeSpinDenominator)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    RealMatrix c = xt::eye<double>(2);
    for (double gap : {0.0, std::numeric_limits<double>::infinity()})
    {
        SlaterDeterminant det(c, {0, 0}, {1, 0}, 1, c, {0, gap}, {1, 0}, 1);
        EXPECT_THROW(ump2_energy(ints.view(), det, -1), std::invalid_argument);
    }
}

TEST(Mp2Pack, Ump2EnergyRejectsOverflowingCorrelation)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    ints.ERI(0, 1, 0, 1) = std::numeric_limits<double>::max();
    RealMatrix c = xt::eye<double>(2);
    SlaterDeterminant det(c, {-1, 1}, {1, 0}, 1, c, {-1, 1}, {1, 0}, 1);
    EXPECT_THROW(ump2_energy(ints.view(), det, -1), std::invalid_argument);
}
} // namespace
