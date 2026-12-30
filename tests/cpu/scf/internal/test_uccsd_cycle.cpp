#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;

struct UccsdCycle : testing::Test
{
    internal::IntegralWorkspace ints;
    RealMatrix identity = {{1., 0.}, {0., 1.}};
    SlaterDeterminant det{identity, {-1., 1.}, {1., 0.}, 1, identity, {-1., 1.}, {1., 0.}, 1};
    void SetUp() override
    {
        ints.Hcore = {{-1., 0.}, {0., 1.}};
        ints.ERI = xt::zeros<double>({2, 2, 2, 2});
    }
};

TEST_F(UccsdCycle, ConstructorRejectsZeroAllowedGap)
{
    ints.Hcore(1, 1) = -1.;
    EXPECT_THROW((internal::UccsdCycle{ints.view(), det, 0., 8}), std::invalid_argument);
}

TEST_F(UccsdCycle, ConstructorRejectsNonfiniteReference)
{
    EXPECT_THROW((internal::UccsdCycle{ints.view(), det, NAN, 8}), std::invalid_argument);
}

TEST_F(UccsdCycle, ConstructorIgnoresEmptySpinSector)
{
    SlaterDeterminant polarized{identity, {-1., 1.}, {1., 1.}, 2, identity, {-1., 1.}, {0., 0.}, 0};
    internal::UccsdCycle cycle(ints.view(), polarized, 0., 8);
    EXPECT_TRUE(cycle.trivial);
    EXPECT_DOUBLE_EQ(cycle.e_corr, 0.);
    EXPECT_EQ(cycle.solution.t1.size(), 4u);
    EXPECT_EQ(cycle.solution.t2.size(), 16u);
    EXPECT_EQ(cycle.solution.ovov.size(), 16u);
    ASSERT_EQ(cycle.solution.fvv.size(), 4u);
    EXPECT_DOUBLE_EQ(cycle.solution.fvv(1, 1), 1.);
}

TEST_F(UccsdCycle, UpdateCountsOneMixedDoubleAndTwoSingles)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    cycle.solution.t1(0, 0) = 3.;
    cycle.solution.t1(1, 1) = 4.;
    cycle.solution.t2(0, 1, 0, 1) = cycle.solution.t2(1, 0, 1, 0) = 12.;
    cycle.solution.t2(1, 0, 0, 1) = cycle.solution.t2(0, 1, 1, 0) = -12.;
    cycle.update();
    EXPECT_DOUBLE_EQ(cycle.maximum, 12.);
    EXPECT_DOUBLE_EQ(cycle.residual(), 13.);
    // Electron attachment consumes tau = t2 + t1 wedge t1 after the update.
    EXPECT_DOUBLE_EQ(cycle.tau(0, 1, 0, 1), 24.);
    EXPECT_DOUBLE_EQ(cycle.tau(0, 0, 0, 0), 0.);
}

TEST_F(UccsdCycle, UpdateProjectsTwoElectronPairResidual)
{
    // Parity isolates |oo> and |vv>. Their diagonal energies differ by
    // 4 Ha and their coupling is g. Projecting H(1,t) perpendicular to
    // (1,t) gives g + 4t - g t². The orbital gap is 1.875 Ha per electron.
    constexpr double g = 0.125;
    constexpr double t = 0.25;
    for (int i = 0; i < 2; ++i)
    {
        ints.ERI(i, i, i, i) = 0.5;
        ints.ERI(i, i, 1 - i, 1 - i) = 0.25;
        for (int j = 0; j < 2; ++j)
            ints.ERI(i, 1 - i, j, 1 - j) = g;
    }
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    auto& t2 = cycle.solution.t2;
    t2(0, 1, 0, 1) = t2(1, 0, 1, 0) = t;
    t2(0, 1, 1, 0) = t2(1, 0, 0, 1) = -t;
    cycle.update();
    EXPECT_NEAR(cycle.residual(), (g + 4 * t - g * t * t) / 3.75, 1e-14);
}

TEST_F(UccsdCycle, UpdateContractsMoreOccupiedThanVirtualOrbitals)
{
    // Three electrons in two noninteracting spatial orbitals leave just
    // one beta single. Its exact Jacobi update goes to zero.
    SlaterDeterminant ion{identity, {-1., 1.}, {1., 1.}, 2, identity, {-1., 1.}, {1., 0.}, 1};
    internal::UccsdCycle cycle(ints.view(), ion, 0., 0);
    cycle.solution.t1(2, 0) = 0.25;
    cycle.update();
    EXPECT_DOUBLE_EQ(cycle.residual(), 0.25);
    EXPECT_DOUBLE_EQ(cycle.maximum, 0.25);
}

TEST_F(UccsdCycle, EnergyCountsCoulombOnceWithExchangeSigns)
{
    for (int p = 0; p < 2; ++p)
    {
        for (int r = 0; r < 2; ++r)
            ints.ERI(p, 1 - p, r, 1 - r) = 0.5;
    }
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    const auto& sol = cycle.solution;
    EXPECT_DOUBLE_EQ(sol.oovv(0, 1, 0, 1), 0.5);
    EXPECT_DOUBLE_EQ(sol.oovv(0, 1, 1, 0), -0.5);
    EXPECT_DOUBLE_EQ(sol.t2(0, 1, 0, 1), -1. / 6.);
    cycle.energy();
    EXPECT_DOUBLE_EQ(cycle.e_corr, -1. / 12.);
}

TEST_F(UccsdCycle, UpdateUsesFittedTwoDeterminantHamiltonian)
{
    ints.ERI = xt::xtensor<double, 4>{};
    const RealMatrix b = {{0.}, {1.}, {1.}, {0.}};
    internal::UccsdCycle cycle(ints.view(), det, 0., 2, &b);
    EXPECT_EQ(cycle.solution.vvvv.size(), 0u);
    EXPECT_EQ(cycle.Wabef.size(), 0u);
    // B exchanges orbitals. In the paired subspace H=[[-2,1],[1,2]].
    // MP2 t=-1/2, residual 1+4t-t²=-5/4, denominator -2.
    EXPECT_DOUBLE_EQ(cycle.e_corr, -0.5);
    cycle.update();
    EXPECT_DOUBLE_EQ(cycle.residual(), 0.625);
    EXPECT_DOUBLE_EQ(cycle.maximum, 0.625);
    cycle.mix();
    EXPECT_DOUBLE_EQ(cycle.solution.t2(0, 1, 0, 1), 0.125);
}

TEST_F(UccsdCycle, ConstructorRejectsIncompleteFit)
{
    const RealMatrix b = {{1.}, {0.}, {0.}};
    EXPECT_THROW((internal::UccsdCycle{ints.view(), det, 0., 8, &b}), std::invalid_argument);
}

TEST_F(UccsdCycle, UpdateSkipsFittedEmptyBetaSector)
{
    const RealMatrix b = {{0.}, {0.}, {0.}, {0.}};
    SlaterDeterminant one{identity, {-1., 1.}, {1., 0.}, 1, identity, {-1., 1.}, {0., 0.}, 0};
    internal::UccsdCycle cycle(ints.view(), one, 0., 8, &b);
    cycle.solution.t1(0, 0) = 0.5;
    cycle.update();
    EXPECT_DOUBLE_EQ(cycle.residual(), 0.5);
    EXPECT_EQ(cycle.excitations.size(), 1u);
}

TEST_F(UccsdCycle, UpdateFitsMoreOccupiedThanVirtualOrbitals)
{
    // Three noninteracting electrons leave one beta single with zero target amplitude.
    const RealMatrix b = {{0.}, {0.}, {0.}, {0.}};
    SlaterDeterminant ion{identity, {-1., 1.}, {1., 1.}, 2, identity, {-1., 1.}, {1., 0.}, 1};
    internal::UccsdCycle cycle(ints.view(), ion, 0., 0, &b);
    cycle.solution.t1(2, 0) = 0.25;
    cycle.update();
    EXPECT_DOUBLE_EQ(cycle.residual(), 0.25);
    EXPECT_DOUBLE_EQ(cycle.maximum, 0.25);
}

TEST_F(UccsdCycle, MixRetainsStorageForShortHistory)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 2);
    cycle.errors[0][0] = 1.;
    cycle.mix();
    cycle.errors[1][1] = 1.;
    cycle.mix();
    EXPECT_EQ(cycle.amplitudes[1].size(), cycle.excitations.size());
    EXPECT_EQ(cycle.errors[1].size(), cycle.excitations.size());
}

TEST_F(UccsdCycle, MixDropsSingularHistory)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 8);
    cycle.update();
    cycle.mix();
    cycle.update();
    cycle.mix();
    EXPECT_DOUBLE_EQ(cycle.solution.t1(0, 0), 0.);
    EXPECT_DOUBLE_EQ(cycle.solution.t2(0, 1, 0, 1), 0.);
}
} // namespace
