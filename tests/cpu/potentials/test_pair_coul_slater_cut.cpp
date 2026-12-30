#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/pair_coul_slater_cut.h"
#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

#ifdef ATV_HAS_MD
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif

using namespace ATV;
using cpu::PairCoulSlaterCut;
namespace pot_test = atv_test::potentials;

TEST(PairCoulSlaterCut, DeclareGhostsReadsStableCharge)
{
    pot_test::expect_declares_ghost_charge_read_at_stable_freshness(PairCoulSlaterCut(1.2, 9));
}

TEST(PairCoulSlaterCut, LaunchHonorsForceAndStressRequests)
{
    pot_test::expect_force_and_stress_requests_independent(PairCoulSlaterCut(1.2, pot_test::kVirialCutoff));
}

TEST(PairCoulSlaterCut, SetSpecialBondsScalesScreenedPair)
{
    pot_test::expect_half_one_four_weight_halves_energy_and_force([] { return PairCoulSlaterCut(3, 9); });
}

TEST(PairCoulSlaterCut, ConstructorRejectsInvalidLengths)
{
    for (double value : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(PairCoulSlaterCut(value, 9), std::invalid_argument);
        EXPECT_THROW(PairCoulSlaterCut(1.2, value), std::invalid_argument);
    }
}

TEST(PairCoulSlaterCut, SetCoulombConstantRejectsInvalidValues)
{
    PairCoulSlaterCut pair(1.2, 9);
    for (double value : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(pair.set_coulomb_constant(value), std::invalid_argument);
}

TEST(PairCoulSlaterCut, SetSpecialBondsRejectsInvalidWeights)
{
    PairCoulSlaterCut pair(1.2, 9);
    for (double value : {-0.1, 1.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(pair.set_special_bonds(value, 1, 1), std::invalid_argument);
        EXPECT_THROW(pair.set_special_bonds(1, value, 1), std::invalid_argument);
        EXPECT_THROW(pair.set_special_bonds(1, 1, value), std::invalid_argument);
    }
}

#ifdef ATV_HAS_MD
TEST(PairCoulSlaterCut, SettersRejectChangesDuringContinuedMD)
{
    auto frame = pot_test::four_atom_chain();
    PairCoulSlaterCut pair(3, 9);
    {
        cpu::md::MD sim;
        sim.set_neighbor(cpu::NeighborList<>{9, 0.3});
        sim.set_evaluator_ref(pair);
        sim.set_integrator(cpu::md::VelocityVerlet{0.001});
        sim.run(frame, 1);
        EXPECT_THROW(pair.set_coulomb_constant(2), std::logic_error);
        EXPECT_THROW(pair.set_special_bonds(1, 1, 0), std::logic_error);
        EXPECT_FALSE(pair.coulomb_constant().has_value());
        EXPECT_EQ(pair.special_bonds(), (std::array<double, 3>{1, 1, 1}));
        sim.run(frame, 1);
        EXPECT_LT(frame.meta.get(kEnergyPair), 0);
    }
    EXPECT_NO_THROW(pair.set_coulomb_constant(2));
    EXPECT_NO_THROW(pair.set_special_bonds(1, 1, 0));
    EXPECT_EQ(pair.coulomb_constant(), 2);
    EXPECT_EQ(pair.special_bonds(), (std::array<double, 3>{1, 1, 0}));
}
#endif

TEST(PairCoulSlaterCut, BuildRejectsMissingBondShells)
{
    auto frame = pot_test::four_atom_chain();
    frame.span(kAtom_nspecial)(0, 0) = 0;
    cpu::Context ctx;
    PairCoulSlaterCut pair(1.2, 9);
    pair.set_special_bonds(0, 0, 0.5);
    EXPECT_THROW(pair.build({ctx, frame}), std::invalid_argument);
}

TEST(PairCoulSlaterCut, LaunchExcludesEntireWeightedShell)
{
    auto frame = pot_test::four_atom_chain();
    auto pairs = atv_test::all_pairs_half(4);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    PairCoulSlaterCut pair(3, 9);
    pair.set_special_bonds(1, 1, 0);
    pair.build({ctx, frame});
    pair.launch({ctx, frame, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 0);
}

TEST(PairCoulSlaterCut, LaunchResolvesOverlapAndSeriesBoundary)
{
    // González-Melchor et al., JCP 125, 224107. With lambda=2 and Q=-1,
    // U(0)=-1/2 and F_x on the left charge is r/6 - r^2/8 + O(r^3).
    // At the switch compare both branches to the closed form in long double.
    for (double r : {0., 0x1p-32, 0.124, 0.125, 0.126})
    {
        cpu::Frame frame(2);
        frame.box = cpu::Box::cubic(24);
        frame.span(kAtom_x)[1] = r;
        frame.span(kAtom_charge)[0] = 1;
        frame.span(kAtom_charge)[1] = -1;
        auto pairs = atv_test::all_pairs_half(2);
        cpu::Context ctx;
        ctx.md.pair_list = &pairs;
        PairCoulSlaterCut pair(2, 9);
        pair.build({ctx, frame});
        pair.launch({ctx, frame, 0, 0, true, true});
        const long double x = frame.span(kAtom_x)[1];
        const long double h = std::exp(-x);
        const auto energy = static_cast<double>(x < 1e-8L ? -0.5 : ((1 + x / 2) * h - 1) / x);
        const auto force = static_cast<double>(x < 1e-8L ? x / 6 - x * x / 8 : (1 - (1 + x + x * x / 2) * h) / (x * x));
        EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-13);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], force, 1e-10 * force);
        EXPECT_NEAR(frame.span(kAtom_fx)[1], -force, 1e-10 * force);
        EXPECT_NEAR(frame.meta.get(kStress)[0], -static_cast<double>(x) * force,
                    1e-10 * static_cast<double>(x) * force);
    }
}

TEST(PairCoulSlaterCut, LaunchScalesUncachedOneFourPair)
{
    auto frame = pot_test::four_atom_chain();
    auto pairs = pot_test::only_14();
    // Unused backing slots force the direct path without changing the single listed pair.
    pairs.neighbors.resize(static_cast<std::size_t>(frame.capacity()) * cpu::md::kPairChunk + 1);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    PairCoulSlaterCut pair(3, 9);
    pair.set_special_bonds(0, 0, 0.25);
    pair.set_coulomb_constant(4);
    pair.build({ctx, frame});
    pair.launch({ctx, frame, 0, 0, true, true});
    // At r=4.5, t=3 and k w q_i q_j=-1 in the analytic formula.
    const double h = std::exp(-3.);
    EXPECT_NEAR(frame.meta.get(kEnergy), -(1 - 2.5 * h) / 4.5, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], (1 - 8.5 * h) / (4.5 * 4.5), 1e-13);
}
