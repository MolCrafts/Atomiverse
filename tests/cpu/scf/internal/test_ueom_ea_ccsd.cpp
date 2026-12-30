#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/ueom_ea_ccsd.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;
using Operator = internal::UeomEa;

struct UeomEa : testing::Test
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

TEST_F(UeomEa, SectorConservesSpinWithoutDoubleCounting)
{
    CCSDSolution s;
    s.no = 9;
    s.n_alpha = 5;
    s.n_beta = 4;
    s.nv = 3;
    s.n_vir_a = 1;
    s.n_vir_b = 2;
    // One alpha particle and 4*2 mixed pairs. Beta has two particles,
    // 5*2 mixed pairs and 4 equal-spin pairs. No alpha-alpha pair exists.
    const auto alpha = Operator::sector(s, false);
    const auto beta = Operator::sector(s, true);
    ASSERT_EQ(alpha.size(), 9u);
    ASSERT_EQ(beta.size(), 16u);
    for (const auto& [j, a, b] : alpha)
    {
        EXPECT_EQ(a, 0);
        if (j >= 0)
        {
            EXPECT_GE(j, 5);
            EXPECT_GT(b, 0);
        }
    }
    for (const auto& [j, a, b] : beta)
    {
        EXPECT_GT(a, 0);
        if (j >= 0)
        {
            EXPECT_EQ(b, j < 5 ? 0 : 1);
        }
        EXPECT_GT(a, b);
    }
    EXPECT_NO_THROW(Operator::check_count(s, 25));
    EXPECT_THROW(Operator::check_count(s, 26), std::invalid_argument);
    EXPECT_THROW(Operator::check_count(s, 0), std::invalid_argument);
}

TEST_F(UeomEa, CheckCountRejectsEmptyReferenceSpaces)
{
    CCSDSolution s;
    s.no = 1;
    EXPECT_THROW(Operator::check_count(s, 1), std::invalid_argument);
    s.no = 0;
    s.nv = 1;
    EXPECT_THROW(Operator::check_count(s, 1), std::invalid_argument);
}

TEST_F(UeomEa, ApplyCountsEachIndependentParticleOnce)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    cycle.update();
    const Operator op(cycle);
    // Independent-particle limit of Eqs. 30–31: epsilon_a and epsilon_a + epsilon_b - epsilon_j.
    for (bool beta : {false, true})
    {
        const auto space = Operator::sector(cycle.solution, beta);
        EXPECT_EQ(op.apply(space, {2., -3.}), (Operator::Vector{2., -9.}));
    }
}

TEST_F(UeomEa, ApplyRejectsMissingMixedPair)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    cycle.update();
    const Operator op(cycle);
    EXPECT_THROW(static_cast<void>(op.apply(Operator::sector(cycle.solution, true), {1.})), std::invalid_argument);
}

TEST_F(UeomEa, ApplyAntisymmetrizesMixedPair)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    auto& s = cycle.solution;
    // Bare <j c||a b> couples c to the mixed determinant with a minus
    // sign. Exchanging a and b cancels the 1/2 in the reverse contraction.
    s.ovvv(0, 1, 1, 0) = 0.25;
    s.ovvv(0, 1, 0, 1) = -0.25;
    cycle.update();
    const Operator op(cycle);
    const auto space = Operator::sector(s, true);
    EXPECT_EQ(op.apply(space, {2., 4.}), (Operator::Vector{1., 11.5}));
}

TEST_F(UeomEa, DiagonalAddsParticleRepulsionAndSubtractsHoleAttraction)
{
    internal::UccsdCycle cycle(ints.view(), det, 0., 0);
    auto& s = cycle.solution;
    s.vvvv(1, 0, 1, 0) = s.vvvv(0, 1, 0, 1) = 0.5;
    s.vvvv(1, 0, 0, 1) = s.vvvv(0, 1, 1, 0) = -0.5;
    s.ovov(0, 1, 0, 1) = 0.125;
    cycle.update();
    const Operator op(cycle);
    const auto space = Operator::sector(s, true);
    EXPECT_EQ(op.diagonal(space), (Operator::Vector{1., 3.375}));
    EXPECT_EQ(op.apply(space, {0., 1.}), (Operator::Vector{0., 3.375}));
}

TEST_F(UeomEa, DiagonalUsesBareFockForFullyPolarizedReference)
{
    SlaterDeterminant polarized{identity, {-1., 1.}, {1., 1.}, 2, identity, {-1., 1.}, {0., 0.}, 0};
    internal::UccsdCycle cycle(ints.view(), polarized, 0., 0);
    const Operator op(cycle);
    EXPECT_TRUE(Operator::sector(cycle.solution, false).empty());
    EXPECT_EQ(op.diagonal(Operator::sector(cycle.solution, true)), (Operator::Vector{-1., 1.}));
}
} // namespace
