#include <bit>
#include <cstdint>

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/pair_lj_cut_soft.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/force_determinism_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairLJCutSoft;
namespace pt = atv_test::potentials;

TEST(PairLJCutSoft, ConstructorRejectsAmbiguousOrIncompleteTables)
{
    EXPECT_THROW(PairLJCutSoft({}, 2), std::invalid_argument);
    EXPECT_THROW(PairLJCutSoft({{{-1, 0}, {1, 1, 1}}}, 2), std::invalid_argument);
    EXPECT_THROW(PairLJCutSoft({{{0, 0}, {1, 1, 1}}, {{1, 1}, {1, 1, 0}}}, 2), std::invalid_argument);
    EXPECT_THROW(PairLJCutSoft({{{0, 0}, {1, 1, 1}}, {{1, 0}, {1, 1, 0}}, {{0, 1}, {1, 1, 0}}}, 2),
                 std::invalid_argument);
}

TEST(PairLJCutSoft, CouplingMirrorsReversedKeys)
{
    PairLJCutSoft pair({{{0, 0}, {1, 1, 0}}, {{1, 0}, {1, 1, 0.25, 3}}, {{1, 1}, {1, 1, 1}}}, 2);
    EXPECT_EQ(pair.coupling(0, 1), 0.25);
    EXPECT_EQ(pair.coupling(1, 0), 0.25);
    EXPECT_THROW((void)pair.coupling(2, 0), std::out_of_range);
    EXPECT_EQ(pair.pair_cutoff(), 3);
    EXPECT_EQ(pair.declare_ghosts().size(), 1u);
}

TEST(PairLJCutSoft, ComputeWeightsDerivativeInCachedAndDirectRows)
{
    for (bool direct : {false, true})
    {
        auto f = pt::four_atom_chain();
        auto pairs = pt::only_14();
        if (direct)
            pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &pairs;
        // At r = 0, lambda = 1/2, alpha = 2: D = 1/2,
        // g = 2, h = -12, D' = -2. With weight 1/4, U = 1 and U' = 14.
        f.span(kAtom_x)[3] = 0;
        PairLJCutSoft pair({{{0, 0}, {1, 1, 0.5}}}, 5, 2, 1, false, {0, 0, 0.25});
        pair.build({ctx, f});
        for (int step = 0; step < 2; ++step)
        {
            pt::zero_forces_energy(f);
            pair.launch({ctx, f, 0, step});
            EXPECT_EQ(f.meta.get(kEnergy), 1);
            EXPECT_EQ(f.span(kAtom_fx)[0], 0);
            EXPECT_EQ(pair.dU_dlambda(0, 0), 14);
        }
    }
}

#ifdef _OPENMP
TEST(PairLJCutSoft, LaunchReproducesEveryDerivativeWithDynamicChunks)
{
    constexpr int n = pt::kThreadedAtoms;
    auto f = pt::threaded_molecule(n, 0);
    auto pairs = atv_test::all_pairs_half(n);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    for (int threads : pt::kDeterminismThreadCounts)
    {
        if (threads > 1)
        {
            EXPECT_GT(cpu::md::PairRowPartition::chunks_for(pairs.total_pairs, n, threads), threads);
        }
    }
    const auto make = [] {
        return PairLJCutSoft({{{0, 0}, {0.85, 0.96, 0.31}}, {{0, 1}, {1.13, 1.04, 0.62}}, {{1, 1}, {0.92, 1.01, 1}}},
                             60, 0.5, 2, true, {0.25, 0.35, 0.6});
    };
    const auto derivatives = [](const PairLJCutSoft& pair) {
        return std::array{std::bit_cast<std::uint64_t>(pair.dU_dlambda(0, 0)),
                          std::bit_cast<std::uint64_t>(pair.dU_dlambda(0, 1)),
                          std::bit_cast<std::uint64_t>(pair.dU_dlambda(1, 1))};
    };
    for (bool direct : {false, true})
    {
        SCOPED_TRACE(direct);
        if (direct)
            pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        pt::expect_launch_bit_reproducible(make, f, ctx, derivatives);
    }
}
#endif

TEST(PairLJCutSoft, ComputeRejectsUncoveredTypesAndInvalidatesResult)
{
    auto f = pt::four_atom_chain();
    auto pairs = pt::only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    PairLJCutSoft pair({{{0, 0}, {1, 1, 1}}}, 5);
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0});
    EXPECT_LT(pair.dU_dlambda(0, 0), 0);
    f.span(kAtom_type)[3] = 1;
    EXPECT_THROW(pair.launch({ctx, f, 0, 1}), std::invalid_argument);
    EXPECT_THROW((void)pair.dU_dlambda(0, 0), std::logic_error);
}

TEST(PairLJCutSoft, ComputeHardEndpointAndStrictCutoff)
{
    for (double r : {1., 2.})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_type)[0] = 1;
        f.span(kAtom_type)[1] = 0;
        f.span(kAtom_x)[1] = r;
        PairLJCutSoft pair({{{0, 0}, {1, 1, 0}}, {{1, 0}, {1, 1, 1, 2}}, {{1, 1}, {1, 1, 1}}}, 3);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        // Ordinary LJ has zero energy and radial force 24 at sigma = epsilon = 1.
        EXPECT_EQ(energy, 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], r == 1 ? -24 : 0);
        EXPECT_EQ(stress.v[0], r == 1 ? 24 : 0);
        EXPECT_EQ(pair.dU_dlambda(1, 0), 0);
    }
}
} // namespace
