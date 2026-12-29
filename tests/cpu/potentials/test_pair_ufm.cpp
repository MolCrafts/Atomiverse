#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>

#include "atomiverse/cpu/potentials/pair_ufm.h"
#include "cpu/potentials/force_determinism_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairUhlenbeckFord;
namespace pt = atv_test::potentials;

TEST(PairUhlenbeckFord, ConstructorRejectsInvalidCoefficients)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(PairUhlenbeckFord(-1, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord(inf, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord(1, 0, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord(1, nan, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord(1, 1, inf), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord(1, 1, 0), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord(1, 1e-200, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord(1, 1, 1e200), std::invalid_argument);
    for (double w : {-0.1, 1.1, nan})
        EXPECT_THROW(PairUhlenbeckFord(1, 1, 3, false, {1, w, 1}), std::invalid_argument);
}

TEST(PairUhlenbeckFord, ConstructorRejectsAmbiguousOrIncompleteRows)
{
    using Rows = PairUhlenbeckFord::Coeffs;
    EXPECT_THROW(PairUhlenbeckFord(Rows{}, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord({{{0, 0}, {1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord({{{0, 0}, {1, 1, 0}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord({{{-1, 0}, {1, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairUhlenbeckFord({{{1, 1}, {1, 1}}}, 3), std::invalid_argument);
    const Rows duplicate{{{0, 0}, {1, 1}}, {{1, 1}, {1, 1}}, {{0, 1}, {1, 1}}, {{1, 0}, {1, 1}}};
    EXPECT_THROW(PairUhlenbeckFord(duplicate, 3), std::invalid_argument);
}

TEST(PairUhlenbeckFord, DeclareGhostsRequestsTypesOnlyForTable)
{
    const PairUhlenbeckFord scalar(1, 1, 3);
    const PairUhlenbeckFord typed({{{0, 0}, {1, 1}}}, 3);
    EXPECT_TRUE(scalar.declare_ghosts().empty());
    EXPECT_EQ(typed.declare_ghosts().size(), 1u);
}

#ifdef _OPENMP
TEST(PairUhlenbeckFord, BuildReservesEveryChunkBeforeFirstLaunch)
{
    constexpr int threads = 2;
    constexpr int n = pt::kThreadedAtoms;
    auto frame = pt::threaded_molecule(n, 0);
    const auto pairs = atv_test::all_pairs_half(n);
    ASSERT_GT(cpu::md::PairRowPartition::chunks_for(pairs.total_pairs, n, threads), threads);
    cpu::md::ChunkForces arena;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    ctx.md.chunk_forces = &arena;
    PairUhlenbeckFord pair(1, 2, 30);

    const int saved = omp_get_max_threads();
    omp_set_num_threads(threads);
    pair.build({ctx, frame});
    const auto reserved = arena.memory_bytes();
    const auto first = pt::evaluate_with_arena(pair, ctx, arena, frame);
    omp_set_num_threads(saved);

    EXPECT_TRUE(first.threaded);
    EXPECT_GT(first.energy, 0);
    EXPECT_EQ(arena.memory_bytes(), reserved);
}
#endif

TEST(PairUhlenbeckFord, LaunchAtHalfGaussian)
{
    // At r²/σ² = ln 2, U = ε ln 2 and F/r = 2ε/σ².
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    const double r = 2 * std::sqrt(std::numbers::ln2);
    frame.span(kAtom_x)[1] = r;
    PairUhlenbeckFord pair(2, 2, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_NEAR(energy, 2 * std::numbers::ln2, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -r, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fx)[1], r, 1e-13);
    EXPECT_NEAR(stress.v[0], r * r, 1e-13);
}

TEST(PairUhlenbeckFord, LaunchResolvesTinyPositiveScaledDistance)
{
    // Here (r/σ)² underflows double. The omitted O((r/σ)²) terms in
    // U = 2ε log(σ/r) and rF = 2ε are far below machine precision.
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_x)[1] = static_cast<StorageReal>(1e-20);
    const double r = frame.span(kAtom_x)[1];
    PairUhlenbeckFord pair(1, 1e150, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_NEAR(energy, 2 * std::log(1e150 / r), 1e-12);
    EXPECT_NEAR(stress.v[0], 2, 1e-13);
}

TEST(PairUhlenbeckFord, LaunchWeightsOnlySurvivingBondedPairs)
{
    auto frame = pt::four_atom_chain();
    // Exclude all except the half-weight end pair at r = 4.5.
    PairUhlenbeckFord pair(2, 4.5 / std::sqrt(std::numbers::ln2), 5, false, {0, 0, 0.5});
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_NEAR(energy, std::numbers::ln2, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -2 * std::numbers::ln2 / 4.5, 1e-13);
    EXPECT_NEAR(stress.v[0], 2 * std::numbers::ln2, 1e-13);
}

TEST(PairUhlenbeckFord, LaunchRejectsActiveOverlap)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    PairUhlenbeckFord pair(1, 1, 3);
    double energy = 0;
    pt::Voigt stress;
    EXPECT_THROW(pt::run_style(pair, frame, energy, stress), std::runtime_error);
}

TEST(PairUhlenbeckFord, LaunchAllowsExcludedAndDisabledOverlaps)
{
    auto frame = pt::four_atom_chain();
    // All other pairs are outside the cutoff or excluded.
    frame.span(kAtom_x)[1] = 0;
    frame.span(kAtom_x)[3] = 0;
    frame.span(kAtom_type)[3] = 1;
    PairUhlenbeckFord pair({{{0, 0}, {1, 1}}, {{1, 1}, {0, 1}}}, 2, false, {0, 1, 1});
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(stress.trace(), 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0);
}

TEST(PairUhlenbeckFord, LaunchExcludesExactMixedCutoff)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20);
    frame.span(kAtom_type)[1] = 1;
    frame.span(kAtom_x)[1] = 4;
    PairUhlenbeckFord pair({{{0, 0}, {1, 1, 2}}, {{1, 1}, {1, 1, 8}}}, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.trace(), 0);
}
} // namespace
