#include <gtest/gtest.h>

#include <limits>

#include "atomiverse/cpu/potentials/class2/pair_lj_class2_soft.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairLJClass2Soft;
namespace pt = atv_test::potentials;

TEST(PairLJClass2Soft, LaunchAllowsSoftOverlap)
{
    // LAMMPS 22 Jul 2025 update 4, lj/class2/soft 2 0.5 3, mix sixthpower.
    // Two coincident atoms, diagonal (epsilon, sigma, lambda, rc) below.
    // run 0, thermo_modify norm no, pe = epair = evdwl.
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    PairLJClass2Soft pair({{{0, 0}, {0.8, 1.05, 0.375, 2.75}}, {{1, 1}, {1.3, 0.95, 0.375, 3}}}, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_NEAR(energy, 1.0714403840893705, 1e-13);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.trace(), 0);
}

TEST(PairLJClass2Soft, ConstructorPreservesUnscaledWells)
{
    const PairLJClass2Soft uniform(2, 1.25, 3, 0.7, 1.5, 0, true, {0, 0, 0.5});
    EXPECT_EQ(uniform.epsilon(), 2);
    EXPECT_EQ(uniform.sigma(), 1.25);
    EXPECT_EQ(uniform.lambda(), 0);
    EXPECT_EQ(uniform.alpha(), 0.7);
    EXPECT_EQ(uniform.n(), 1.5);
    EXPECT_TRUE(uniform.shift());
    EXPECT_EQ(uniform.special()[2], 0.5);

    const PairLJClass2Soft::Coeffs rows{{{0, 0}, {2, 1.25, 0}}, {{1, 1}, {3, 1, 0, 4}}};
    const PairLJClass2Soft typed(rows, 3);
    EXPECT_EQ(typed.coeffs(), rows);
    EXPECT_EQ(typed.default_cutoff(), 3);
    EXPECT_EQ(typed.pair_cutoff(), 4);
    EXPECT_FALSE(typed.lambda().has_value());
}

TEST(PairLJClass2Soft, ConstructorRejectsInvalidInputs)
{
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairLJClass2Soft(-1, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft(1, 0, 3), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft(1, 1, inf), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft(1, 1, 3, 0), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft(1, 1, 3, 1, inf), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft(1, 1, 3, 1, 1, -0.1), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft(1, 1, 3, 1, 1, 1, false, {1, 1.1, 1}), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft({{{0, 0}, {1, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft({{{1, 1}, {1, 1, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairLJClass2Soft({{{0, 0}, {1, 1, 0}}, {{1, 1}, {1, 1, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(
        PairLJClass2Soft({{{0, 0}, {1, 1, 0}}, {{1, 1}, {1, 1, 1}}, {{1, 0}, {1, 1, 0.5}}, {{0, 1}, {1, 1, 0.5}}}, 3),
        std::invalid_argument);
}

TEST(PairLJClass2Soft, LaunchScalesSpecialPairsInBothWalks)
{
    // At r = sigma = 1, D = 4 and epsilon * lambda^n = 1.
    // U = 2/8 - 3/4, and -2 dU/dq = 18(1/32 - 1/16).
    for (bool direct : {false, true})
    {
        for (double weight : {0.0, 0.25})
        {
            auto f = pt::four_atom_chain();
            f.span(kAtom_x)[3] = 1;
            auto pairs = pt::only_14();
            if (direct)
                pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
            cpu::Context ctx;
            ctx.md.pair_list = &pairs;
            PairLJClass2Soft pair(4, 1, 3, 12, 2, 0.5, false, {1, 1, weight});
            pair.build({ctx, f});
            pair.launch({ctx, f, 0, 0});
            EXPECT_EQ(f.meta.get(kEnergyPair), -0.5 * weight);
            EXPECT_EQ(f.span(kAtom_fx)[0], 0.5625 * weight);
            EXPECT_EQ(f.span(kAtom_fx)[3], -0.5625 * weight);
            EXPECT_EQ(f.meta.get(kStress)[0], -0.5625 * weight);
        }
    }
}

TEST(PairLJClass2Soft, LaunchRejectsOnlyActiveHardCollisions)
{
    auto f = pt::four_atom_chain();
    f.span(kAtom_x)[3] = 0;
    auto pairs = pt::only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    PairLJClass2Soft hard(1, 1, 3);
    hard.build({ctx, f});
    EXPECT_THROW(hard.launch({ctx, f, 0, 0}), std::runtime_error);
    PairLJClass2Soft excluded(1, 1, 3, 0.5, 2, 1, false, {1, 1, 0});
    excluded.build({ctx, f});
    excluded.launch({ctx, f, 0, 0});
    PairLJClass2Soft inactive(0, 1, 3);
    inactive.build({ctx, f});
    inactive.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST(PairLJClass2Soft, LaunchExcludesExactCrossCutoff)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 2;
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    PairLJClass2Soft pair({{{0, 0}, {1, 1, 0}}, {{1, 1}, {1, 1, 1}}, {{1, 0}, {1, 1, 0.5, 2}}}, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.trace(), 0);
}

TEST(PairLJClass2Soft, LaunchRejectsUnknownTypes)
{
    auto f = pt::four_atom_chain();
    f.span(kAtom_type)[3] = 1;
    PairLJClass2Soft pair({{{0, 0}, {1, 1, 1}}}, 3);
    double energy = 0;
    pt::Voigt stress;
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
}
} // namespace
