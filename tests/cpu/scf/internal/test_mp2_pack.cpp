#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/mp2_pack.h"
#include "support/reference.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

namespace
{
using namespace ATV::cpu::scf;

TEST(Mp2Pack, Gmp2EnergyMatchesNoncollinearAndLinearHydrogenTrimers)
{
    // PySCF 2.15.1, neutral H3, spin=1, STO-3G, symmetry off. Coordinates in Å:
    // (0,0,0), (1,0,0), (0.5,sqrt(3)/2,0), then x = 0, 0.74, 2.8 on the x axis.
    // GHF with core-guess moments 120° apart (cyclically averaged charge) or parallel,
    // conv_tol=1e-12, conv_tol_grad=1e-10. Each record holds row-major mo_coeff,
    // mo_energy and int2e (s1). Energies are mf.e_tot, e_corr and e_tot [Ha]
    // from mp.GMP2(mf).kernel(with_t2=False).
    atv_test::Reference pins("gmp2_h3");
    internal::IntegralWorkspace ints;
    ints.n_basis = 3;
    ints.ERI.resize({3, 3, 3, 3});
    const auto read_orbitals = [&](xt::xtensor<double, 2>& c, RealVector& eps) {
        pins(c);
        eps.resize({c.shape(1)});
        for (double& e : eps)
            pins(e);
    };
    for (const auto& [hf, corr, total] : {std::array{-1.3404403435411953, -0.00917622888107391, -1.3496165724222693},
                                          std::array{-1.5817318488156902, -0.013098062187764896, -1.5948299110034552}})
    {
        xt::xtensor<double, 2> c;
        RealVector eps;
        read_orbitals(c, eps);
        for (double& v : ints.ERI)
            pins(v);
        const SlaterDeterminant det(SlaterDeterminant::Generalized{}, c, eps, {1, 1, 1, 0, 0, 0}, 3);
        const auto result = internal::gmp2_energy(ints.view(), det, hf);
        EXPECT_NEAR(result.e_corr, corr, 1e-8);
        EXPECT_NEAR(result.e_tot, total, 1e-8);
    }

    // The linear case also has independent UHF(2,1) alpha and beta orbitals.
    // PySCF 2.15.1 mp.UMP2.kernel(with_t2=False) gives the same collinear limit.
    xt::xtensor<double, 2> alpha;
    xt::xtensor<double, 2> beta;
    RealVector ea;
    RealVector eb;
    read_orbitals(alpha, ea);
    read_orbitals(beta, eb);
    const SlaterDeterminant uhf(alpha, ea, {1, 1, 0}, 2, beta, eb, {1, 0, 0}, 1);
    const auto linear = ump2_energy(ints.view(), uhf, -1.581731848815691);
    EXPECT_NEAR(linear.e_corr, -0.013098062187764858, 1e-8);
    EXPECT_NEAR(linear.e_tot, -1.5948299110034558, 1e-8);
}

TEST(Mp2Pack, Gmp2EnergyPreservesSpinRotationAndSeparateOrbitalPermutations)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 3;
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    // Both spins on AO 0 are occupied, both on AO 1 are virtual, and
    // AO 2 lies outside the MO space. (01|01) = 2 is the only excitation.
    for (int p : {0, 1})
    {
        for (int q : {0, 1})
            ints.ERI(p, 1 - p, q, 1 - q) = 2.;
    }
    // Rotating both spins together leaves |A|=2. Exchanging just the
    // occupied or virtual pair changes only its sign.
    for (double sine : {0., 0.8})
    {
        for (bool swap_occ : {false, true})
        {
            for (bool swap_vir : {false, true})
            {
                RealMatrix c = xt::zeros<double>({6, 4});
                RealVector eps = {-2., -1., 1., 4.};
                for (int p : {0, 1})
                {
                    const int a = 2 * p + static_cast<int>(p ? swap_vir : swap_occ);
                    const int b = a ^ 1;
                    c(p, a) = c(p + 3, b) = sine == 0. ? 1. : 0.6;
                    c(p + 3, a) = sine;
                    c(p, b) = -sine;
                    if (a > b)
                        std::swap(eps(a), eps(b));
                }
                SlaterDeterminant det(SlaterDeterminant::Generalized{}, c, eps, {1, 1, 0, 0}, 2);
                const auto result = internal::gmp2_energy(ints.view(), det, -9.);
                EXPECT_NEAR(result.e_corr, 4. / (-2. - 1. - 1. - 4.), 1e-14);
                EXPECT_NEAR(result.e_tot, -9.5, 1e-14);
            }
        }
    }
}

TEST(Mp2Pack, Gmp2EnergyHasNoDoublesWithoutTwoPairs)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    for (int n : {1, 3})
    {
        RealVector occ = xt::zeros<double>({4});
        std::fill_n(occ.begin(), n, 1.);
        SlaterDeterminant det(SlaterDeterminant::Generalized{}, xt::eye<double>(4), {-2, -1, 1, 2}, occ, n);
        const auto result = internal::gmp2_energy(ints.view(), det, -3.);
        EXPECT_DOUBLE_EQ(result.e_corr, 0.);
        EXPECT_DOUBLE_EQ(result.e_tot, -3.);
    }
}

TEST(Mp2Pack, Gmp2EnergyRejectsInvalidSpinorReferenceBeforeTransform)
{
    internal::IntegralWorkspace ints;
    ints.n_basis = 2;
    const auto evaluate = [&](const RealVector& eps, const RealVector& occ) {
        SlaterDeterminant det(SlaterDeterminant::Generalized{}, xt::eye<double>(4), eps, occ, 2);
        return internal::gmp2_energy(ints.view(), det, -1.);
    };
    EXPECT_THROW(evaluate({0, 0, 0, 0}, {1, 1, 0, 0}), std::invalid_argument);
    EXPECT_THROW(evaluate({-1, 0, 1, std::numeric_limits<double>::infinity()}, {1, 1, 0, 0}), std::invalid_argument);
    EXPECT_THROW(evaluate({-2, -1, 1, 2}, {1, 0, 1, 0}), std::invalid_argument);
    EXPECT_THROW(evaluate({-2, -1, 1, 2}, {1, 0.5, 0.5, 0}), std::invalid_argument);
    const SlaterDeterminant rhf(xt::eye<double>(2), {-1, 1}, {1, 0}, 1);
    EXPECT_THROW(internal::gmp2_energy(ints.view(), rhf, -1.), std::invalid_argument);
}

TEST(Mp2Pack, Mp2EnergyReturnsTheSignedDoublesOfTheActiveSpace)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    ints.ERI(1, 2, 1, 2) = 2;
    SlaterDeterminant det(xt::eye<double>(3), {-3, -1, 1}, {1, 1, 0}, 2);
    xt::xtensor<double, 4> t;
    const auto result = mp2_energy(ints.view(), det, -10, 1, 1., 1., nullptr, &t);
    // One active orbital, so the single integral gives 2/(-4).
    ASSERT_EQ(t.size(), 1u);
    EXPECT_DOUBLE_EQ(t(0, 0, 0, 0), -0.5);
    EXPECT_DOUBLE_EQ(result.e_corr, -1.);
}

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

TEST(Mp2Pack, Romp2EnergyUsesSpinFockBlocksForDenseAndPackedIntegrals)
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
    RealMatrix c = xt::eye<double>(3);
    SlaterDeterminant det(c, {0, 0, 0}, {1, 1, 0}, 2, c, {0, 0, 0}, {1, 0, 0}, 1);
    RealMatrix fa = {{-2, 0, 0}, {0, -1, 0}, {0, 0, 1}};
    RealMatrix fb = {{-3, 0, 0}, {0, 1, 0}, {0, 0, 3}};
    const RealMatrix alpha = {{-2, 1, 1}, {1, -2, 0}, {1, 0, 1}};
    const RealMatrix beta = {{-3, 0, 1}, {0, 2, 1}, {1, 1, 2}};
    const auto dense = romp2_energy(ints.view(), det, alpha, beta, -10, 1, 1, nullptr, true);
    ints.ERI = {};
    const auto packed = romp2_energy(ints.view(), det, alpha, beta, -10, 1, 1, &cache, true);
    // Equal mixing in alpha occupied (-3,-1) and beta virtual (1,3).
    // Singles = -3/8 - 5/24. OS = -9/4 (1/8 + 1/10 + 1/6 + 1/8).
    for (const auto& energy : {dense, packed})
    {
        EXPECT_NEAR(energy.e_corr_os, -93.0 / 80, 1e-14);
        EXPECT_DOUBLE_EQ(energy.e_corr_ss, 0);
        EXPECT_NEAR(energy.e_corr_singles, -7.0 / 12, 1e-14);
        EXPECT_NEAR(energy.e_tot, -10 - 93.0 / 80 - 7.0 / 12, 1e-14);
    }
    const auto scaled = romp2_energy(ints.view(), det, alpha, beta, -10, 0, 0, &cache, true);
    EXPECT_NEAR(scaled.e_corr, -7.0 / 12, 1e-14);
    const auto diagonal = romp2_energy(ints.view(), det, alpha, beta, -10, 1, 1, &cache);
    EXPECT_DOUBLE_EQ(diagonal.e_corr_os, -9.0 / 8);
    EXPECT_DOUBLE_EQ(diagonal.e_corr_singles, 0);
    const auto result = romp2_energy(ints.view(), det, fa, fb, -10, 1, 1, &cache);
    // Only (02|02) contributes, with denominator -2 -3 -1 -3.
    EXPECT_DOUBLE_EQ(result.e_corr_os, -1);
    EXPECT_DOUBLE_EQ(result.e_corr_ss, 0);
    EXPECT_DOUBLE_EQ(result.e_tot, -11);
}

TEST(Mp2Pack, Romp2EnergyHandlesEmptySpinSpacesAndChecksSinglesWithoutDoubles)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    const RealMatrix c = xt::eye<double>(2);
    const SlaterDeterminant full(c, {0, 0}, {1, 1}, 2, c, {0, 0}, {0, 0}, 0);
    const SlaterDeterminant one(c, {0, 0}, {1, 0}, 1, c, {0, 0}, {0, 0}, 0);
    RealMatrix f = {{-1, 1}, {1, 1}};
    EXPECT_DOUBLE_EQ(romp2_energy(ints.view(), full, f, f, -1, 1, 1, nullptr, true).e_corr, 0);
    EXPECT_DOUBLE_EQ(romp2_energy(ints.view(), one, f, f, -1, 1, 1, nullptr, true).e_corr, -0.5);
    for (double value : {1.0, 2.0, std::numeric_limits<double>::quiet_NaN()})
    {
        f(0, 0) = value;
        EXPECT_THROW(romp2_energy(ints.view(), one, f, c, -1, 1, 1, nullptr, true), std::invalid_argument);
    }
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
    std::array<xt::xtensor<double, 4>, 3> t;
    const auto result = ump2_energy(ints.view(), det, -10, 1.5, 0.5, nullptr, &t);
    EXPECT_DOUBLE_EQ(t[0](0, 1, 0, 1), -0.5);
    EXPECT_DOUBLE_EQ(t[0](0, 1, 1, 0), 0.5);
    EXPECT_DOUBLE_EQ(t[1](0, 0, 0, 1), -0.6);
    EXPECT_DOUBLE_EQ(t[2](0, 0, 0, 0), 0.);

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
    std::array<xt::xtensor<double, 4>, 3> cached;
    const auto packed = ump2_energy(ints.view(), det, -10, 1.5, 0.5, &cache, &cached);
    EXPECT_DOUBLE_EQ(cached[0](0, 1, 0, 1), -0.5);
    EXPECT_DOUBLE_EQ(cached[1](0, 0, 0, 1), -0.6);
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
