#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/mean_field_energy.h"
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"
#include "atomiverse/cpu/scf/spin_analysis.h"
#include "test_ueom_ip_helpers.h"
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

TEST_F(UccsdCycle, UpdateDressesFockOnlyForDoubles)
{
    ints.Hcore(0, 1) = ints.Hcore(1, 0) = 0.5;
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    auto& sol = cycle.solution;
    sol.t1(0, 0) = 1.;
    sol.t1(1, 1) = 2.;
    sol.t2(0, 1, 0, 1) = sol.t2(1, 0, 1, 0) = 3.;
    sol.t2(1, 0, 0, 1) = sol.t2(0, 1, 1, 0) = -3.;
    cycle.update();
    // Gauss and Stanton, Table III, with zero ERIs and f_ov = 1/2.
    // Singles: (1/2 - t_i^2/2 + 3/2)/(-2). The mixed double sees
    // both dressed diagonals: -3 (1 + 2)/(-4).
    EXPECT_EQ(cycle.amplitudes[0], (std::vector<double>{-0.75, 0., 2.25}));
}

TEST_F(UccsdCycle, UpdateContractsOppositeSpinTransfers)
{
    for (int p = 0; p < 2; ++p)
    {
        for (int r = 0; r < 2; ++r)
            ints.ERI(p, 1 - p, r, 1 - r) = 0.5;
    }
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    auto& sol = cycle.solution;
    sol.t1(0, 0) = 1.;
    sol.t1(1, 1) = 2.;
    sol.t2(0, 1, 0, 1) = sol.t2(1, 0, 1, 0) = 3.;
    sol.t2(1, 0, 0, 1) = sol.t2(0, 1, 1, 0) = -3.;
    cycle.update();
    // Gauss and Stanton, Table III. The odd-virtual integrals vanish.
    // Zero transfer includes exchange: 3 * (1/2 + 1/2 * 3/2) - 1/2. Opposite
    // transfers give (-3) * (-1/2) * (-3/2 - 2) in both orientations.
    EXPECT_DOUBLE_EQ(cycle.ring(0, 0, 1, 1), 3.25);
    EXPECT_DOUBLE_EQ(cycle.ring(0, 1, 1, 0), -5.25);
    EXPECT_DOUBLE_EQ(cycle.ring(1, 0, 0, 1), -5.25);
}

TEST_F(UccsdCycle, UpdateContractsOneHolePairAgainstFourParticlePairs)
{
    RealMatrix orbitals = xt::eye<double>(3);
    SlaterDeterminant two{orbitals, {-1., 1., 1.}, {1., 0., 0.}, 1, orbitals, {-1., 1., 1.}, {1., 0., 0.}, 1};
    ints.Hcore = {{-1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
    ints.ERI = xt::zeros<double>({3, 3, 3, 3});
    for (int p = 0; p < 2; ++p)
    {
        for (int r = 0; r < 2; ++r)
            ints.ERI(p, 1 - p, r, 1 - r) = 0.5;
    }
    internal::UccsdCycle cycle(ints.view(), two, 0., 0);
    cycle.update();
    // Gauss and Stanton, JCP 103, 3561 (1995), Table III. Bare hole
    // and particle ladders vanish. Only tau(0,1;0,2) = -1/6 survives,
    // so the sum of their quadratic terms is (-1/6)^2 * 1/2.
    ASSERT_EQ(cycle.ladder.size(), 8u);
    EXPECT_DOUBLE_EQ(cycle.ladder[4], 1. / 72.);
    EXPECT_DOUBLE_EQ(cycle.ladder[5], 0.);
    EXPECT_DOUBLE_EQ(cycle.ladder[6], 0.);
    EXPECT_DOUBLE_EQ(cycle.ladder[7], 0.);
}

TEST_F(UccsdCycle, EnergyMatchesIonizationParentsAtFixedAmplitudes)
{
    for (const auto& p : ueom_ip::parents())
    {
        SCOPED_TRACE(p.name);
        ueom_ip::ReferenceState state(p);
        // Validate the reference energy and spin of the supplied determinant.
        using Spin = SlaterDeterminant::Spin;
        const auto& ao = state.ints;
        const auto& parent = state.det;
        const double m = 0.5 * (p.na - p.nb);
        const double excess = compute_spin_contamination(parent.coefficients(Spin::alpha),
                                                         parent.coefficients(Spin::beta), ao.S, p.na, p.nb);
        ASSERT_NEAR(m * (m + 1.) + excess, p.spin_square, 1e-7);
        const auto pa = parent.density(Spin::alpha);
        const auto pb = parent.density(Spin::beta);
        internal::ExactJK jk;
        jk.prepare(ao.view());
        RealMatrix ja;
        RealMatrix jb;
        RealMatrix ka;
        RealMatrix kb;
        jk.compute(pa, ja, ka);
        jk.compute(pb, jb, kb);
        const RealMatrix h = ao.Hcore + ja + jb;
        const auto energy = internal::mean_field_energy_at_density(false, true, ao.Hcore, h - ka, h - kb, {}, pa, pb,
                                                                   0., 0., ao.V_nuc, 0., 0.);
        ASSERT_NEAR(energy.total, p.uhf, 1e-8);
        state.cycle.energy();
        EXPECT_NEAR(state.cycle.e_corr, p.ccsd - p.uhf, 1e-8);
        EXPECT_NEAR(energy.total + state.cycle.e_corr, p.ccsd, 1e-8);
    }
}

TEST_F(UccsdCycle, UpdateLeavesFixedIonizationAmplitudesStationary)
{
    for (const auto& p : ueom_ip::parents())
    {
        SCOPED_TRACE(p.name);
        ueom_ip::ReferenceState state(p);
        state.cycle.update();
        EXPECT_LT(state.cycle.residual(), 1e-10);
    }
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

TEST_F(UccsdCycle, MixPreconditionsSinglesAcrossTheAlphaDouble)
{
    RealMatrix orbitals = xt::eye<double>(4);
    SlaterDeterminant three{orbitals, {-1., -1., 1., 1.}, {1., 1., 0., 0.}, 2,
                            orbitals, {-1., -1., 1., 1.}, {1., 0., 0., 0.}, 1};
    ints.Hcore = xt::eye<double>(4);
    ints.Hcore(0, 0) = -2.;
    ints.Hcore(1, 1) = -1.;
    ints.ERI = xt::zeros<double>({4, 4, 4, 4});
    internal::UccsdCycle cycle(ints.view(), three, 0., 2);
    // Couple the last alpha single (gap 2) and first beta single (gap 1).
    // V swaps them, so B e_alpha = e_beta and B^2 e_alpha = e_alpha / 2.
    auto& interaction = cycle.sectors[1].bare;
    interaction(3, 4) = interaction(4, 3) = 1.;
    cycle.errors[0][3] = cycle.amplitudes[0][3] = 1.;
    cycle.mix();
    EXPECT_DOUBLE_EQ(cycle.solution.t1(1, 1), 1.5);
    EXPECT_DOUBLE_EQ(cycle.solution.t1(2, 2), 1.);
    EXPECT_DOUBLE_EQ(cycle.solution.t2(1, 0, 1, 0), 0.);
    EXPECT_DOUBLE_EQ(cycle.gram[0][0], 1.);
}

TEST_F(UccsdCycle, MixRecyclesOnlyTheRequestedHistory)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 2);
    EXPECT_EQ(cycle.count, 0);
    cycle.update();
    cycle.mix();
    EXPECT_EQ(cycle.count, 1);
    cycle.update();
    cycle.mix();
    EXPECT_EQ(cycle.count, 1);
    cycle.update();
    cycle.mix();
    // Even a singular two-vector history must leave room for the next update.
    ASSERT_EQ(cycle.count, 1);
    EXPECT_EQ(cycle.amplitudes[cycle.count].size(), cycle.excitations.size());
    EXPECT_EQ(cycle.errors[cycle.count].size(), cycle.excitations.size());
}

TEST_F(UccsdCycle, UpdateUsesFittedTwoDeterminantHamiltonian)
{
    ints.ERI = xt::xtensor<double, 4>{};
    const RealMatrix b = {{0.}, {1.}, {1.}, {0.}};
    internal::UccsdCycle cycle(ints.view(), det, 0., 2, &b);
    EXPECT_EQ(cycle.solution.vvvv.size(), 0u);
    for (const auto& block : cycle.ladders)
        EXPECT_EQ(block.Wabef.size(), 0u);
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
    // Orthogonal unit increments give equal Pulay weights. The first
    // update must enter the extrapolation along with the second.
    cycle.errors[0][0] = 1.;
    cycle.amplitudes[0][0] = 1.;
    cycle.mix();
    ASSERT_EQ(cycle.count, 1);
    cycle.errors[1][1] = 1.;
    cycle.amplitudes[1][0] = 1.;
    cycle.amplitudes[1][1] = 1.;
    cycle.mix();
    EXPECT_DOUBLE_EQ(cycle.solution.t1(0, 0), 1.);
    EXPECT_DOUBLE_EQ(cycle.solution.t1(1, 1), 0.5);
    EXPECT_EQ(cycle.amplitudes[1].size(), cycle.excitations.size());
    EXPECT_EQ(cycle.errors[1].size(), cycle.excitations.size());
}

TEST_F(UccsdCycle, MixDropsSingularHistory)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 8);
    EXPECT_EQ(cycle.count, 0);
    cycle.update();
    cycle.mix();
    EXPECT_EQ(cycle.count, 1);
    cycle.update();
    cycle.mix();
    EXPECT_EQ(cycle.count, 1);
    cycle.update();
    cycle.mix();
    EXPECT_DOUBLE_EQ(cycle.solution.t1(0, 0), 0.);
    EXPECT_DOUBLE_EQ(cycle.solution.t2(0, 1, 0, 1), 0.);
}
} // namespace
