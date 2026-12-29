#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

#include <array>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/scf/internal/integrals.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(CcsdSpatialCycle, ConstructorRejectsInvalidFrozenCount)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    SlaterDeterminant det(xt::eye<double>(2), {-1, 1}, {1, 0}, 1);
    for (int frozen : {-1, 1, 2})
        EXPECT_THROW(CcsdSpatialCycle(ints.view(), det, 0., 0, false, frozen), std::invalid_argument);
}

TEST(CcsdSpatialCycle, UpdateContractsCC2SinglesAndDoubles)
{
    internal::IntegralWorkspace ints;
    // Separable ERIs (pq|rs) = M_pq M_rs give a closed-form numerator
    // X_ia X_jb. Unequal orbital counts expose incorrect panel strides.
    const RealMatrix m = {{2, 1, 3, 0, 4}, {1, 3, 0, 2, 1}, {3, 0, 1, 2, 0}, {0, 2, 2, 4, 3}, {4, 1, 0, 3, 5}};
    ints.ERI.resize({5, 5, 5, 5});
    for (int p = 0; p < 5; ++p)
    {
        for (int q = 0; q < 5; ++q)
        {
            for (int r = 0; r < 5; ++r)
            {
                for (int s = 0; s < 5; ++s)
                    ints.ERI(p, q, r, s) = m(p, q) * m(r, s);
            }
        }
    }
    SlaterDeterminant det(xt::eye<double>(5), {-2, -1, 1, 2, 3}, {1, 1, 0, 0, 0}, 2);
    CcsdSpatialCycle cycle(ints.view(), det, 0., 0, true);
    cycle.t1 = {{0.25, 0., -0.5}, {0., 0.5, 0.25}};
    // X = [I t] M [-t; I].
    const RealMatrix x = {{3.0625, -1.25, 1.75}, {0.5, 2.625, 3.6875}};
    cycle.update();
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < 3; ++b)
                    EXPECT_DOUBLE_EQ(cycle.t2new(i, j, a, b), x(i, a) * x(j, b) / cycle.eijab(i, j, a, b));
            }
        }
    }
    // Only tau_0000 survives. The two Fock terms contribute -18,
    // Fov adds 9, OVVO and OOVV give 18 - 2, OVVV and OVOO give 3 - 6.
    cycle.t2.fill(0.);
    cycle.t1.fill(0.);
    cycle.t1(0, 0) = 1.;
    cycle.update();
    EXPECT_DOUBLE_EQ(cycle.t1new(0, 0), 4. / cycle.eia(0, 0));
}

TEST(CcsdSpatialCycle, UpdateRemovesDoublesForAnEmptyPair)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    SlaterDeterminant det(xt::eye<double>(2), {-1, 1}, {1, 0}, 1);
    // M = -1/4 gives occupation 1/16. With P = 0 the bare doubles
    // numerator is projected out and canonical singles have zero driving term.
    CcsdSpatialCycle cycle(ints.view(), det, 0., 0, false, 0, 0.1);
    cycle.update();
    EXPECT_DOUBLE_EQ(cycle.t2new(0, 0, 0, 0), 0.);
    EXPECT_DOUBLE_EQ(cycle.projected_residual()[1], 0.);
    EXPECT_DOUBLE_EQ(cycle.residual(), 0.);
}

TEST(CcsdSpatialCycle, UpdateKeepsTheFirstEquationNormAndReusesTheProposals)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    SlaterDeterminant det(xt::eye<double>(2), {-1, 1}, {1, 0}, 1);
    CcsdSpatialCycle cycle(ints.view(), det, 0., 0, false, 0, 0.);
    const auto* singles = cycle.t1new.data();
    const auto* doubles = cycle.t2new.data();
    // One pair, all ERIs unity. With t1 = 0 the T2 numerator is
    // 1 - t² and D = -4. At MP2 (t = -1/4), |R2| = 1/16.
    cycle.update();
    constexpr std::array<double, 2> first{0., 1. / 16.};
    EXPECT_EQ(cycle.first_residual(), first);
    EXPECT_DOUBLE_EQ(cycle.residual(), 1. / 64.);
    cycle.mix();
    cycle.update();
    EXPECT_EQ(cycle.t1new.data(), singles);
    EXPECT_EQ(cycle.t2new.data(), doubles);
    EXPECT_EQ(cycle.first_residual(), first);
    constexpr double t = -15. / 64.;
    EXPECT_DOUBLE_EQ(cycle.projected_residual()[1], 1. + 4. * t - t * t);
}

TEST(CcsdSpatialCycle, EnergyRejectsNonfiniteCorrelationBeforeCaching)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::ones<double>({2, 2, 2, 2});
    SlaterDeterminant det(xt::eye<double>(2), {-1, 1}, {1, 0}, 1);
    CcsdSpatialCycle cycle(ints.view(), det, 0., 0, true);
    const double previous = cycle.energy();
    cycle.t2(0, 0, 0, 0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(cycle.energy(), std::invalid_argument);
    EXPECT_DOUBLE_EQ(cycle.e_corr, previous);
}
} // namespace
