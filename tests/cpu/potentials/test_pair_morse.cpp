/// @file tests/cpu/potentials/test_pair_morse.cpp
/// @brief Unit checks for `cpu::PairMorse` energy/force at fixed geometry.
///
/// Multi-step NVE is a regression property (`regressions/test_conservation.py`). This file only launches one force
/// evaluation — analytic Morse well \(V=D(1-e^{-\alpha(r-r_0)})^2\) — plus
/// the virial (`pair_virial_helpers.h`), the force/stress requests and the
/// bit-reproducibility of the threaded launch
/// (`force_determinism_helpers.h`).

#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_partition.h"

#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/force_determinism_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"

namespace pot_test = atv_test::potentials;

namespace
{

double morse_v(double D, double alpha, double r0, double r)
{
    const double e = std::exp(-alpha * (r - r0));
    return D * (1.0 - e) * (1.0 - e);
}

} // namespace

TEST(PairMorse, ConstructorRejectsNonpositiveCutoff)
{
    for (double cutoff : {0.0, -3.0})
        EXPECT_THROW(ATV::cpu::PairMorse(1.0, 2.0, 1.2, cutoff), std::invalid_argument);
}

TEST(PairMorse, LaunchGivesOnlyShiftAndNoForceAtEquilibrium)
{
    const double D = 0.5;
    const double alpha = 1.5;
    const double r0 = 2.0;
    const double rcut = 6.0;

    ATV::cpu::Frame frame(2);
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = r0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.0;
    frame.span(ATV::kAtom_mass)[0] = 12.0;
    frame.span(ATV::kAtom_mass)[1] = 12.0;
    frame.box = ATV::cpu::Box::cubic(50.0);

    ATV::cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(frame.nlocal());
    ctx.md.pair_list = &pairs;
    ATV::cpu::BuildContext bctx{ctx, frame};
    ATV::cpu::PairMorse morse{D, alpha, r0, rcut};
    morse.build(bctx);

    frame.meta.get(ATV::kEnergy) = 0;
    for (int i = 0; i < 2; ++i)
    {
        frame.span(ATV::kAtom_fx)[i] = 0;
        frame.span(ATV::kAtom_fy)[i] = 0;
        frame.span(ATV::kAtom_fz)[i] = 0;
    }
    ATV::cpu::LaunchContext lctx{ctx, frame, 0, 0};
    morse.launch(lctx);

    // Shifted Morse: V(r) = D(1−e^{−α(r−r₀)})² − V(rcut). At r = r₀ the
    // unshifted well is zero, so the reported energy is −V(rcut). Force = 0.
    const double want = -morse_v(D, alpha, r0, rcut);
    EXPECT_NEAR(frame.meta.get(ATV::kEnergy), want, 1e-12);
    EXPECT_NEAR(frame.span(ATV::kAtom_fx)[0], 0.0, 1e-12);
    EXPECT_NEAR(frame.span(ATV::kAtom_fx)[1], 0.0, 1e-12);

    morse.destroy({ctx, frame});
}

TEST(PairMorse, LaunchMatchesAnalyticShiftedEnergyAtDisplacement)
{
    const double D = 0.5;
    const double alpha = 1.5;
    const double r0 = 2.0;
    const double rcut = 6.0;
    const double r = 2.2;

    ATV::cpu::Frame frame(2);
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = r;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.0;
    frame.span(ATV::kAtom_mass)[0] = 12.0;
    frame.span(ATV::kAtom_mass)[1] = 12.0;
    frame.box = ATV::cpu::Box::cubic(50.0);

    ATV::cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(frame.nlocal());
    ctx.md.pair_list = &pairs;
    ATV::cpu::BuildContext bctx{ctx, frame};
    ATV::cpu::PairMorse morse{D, alpha, r0, rcut};
    morse.build(bctx);

    frame.meta.get(ATV::kEnergy) = 0;
    for (int i = 0; i < 2; ++i)
    {
        frame.span(ATV::kAtom_fx)[i] = 0;
        frame.span(ATV::kAtom_fy)[i] = 0;
        frame.span(ATV::kAtom_fz)[i] = 0;
    }
    ATV::cpu::LaunchContext lctx{ctx, frame, 0, 0};
    morse.launch(lctx);

    // Pair styles may apply a constant shift so V(rcut)=0; relative to r0
    // the unshifted Morse value is the closed form. Check against that with
    // the same shift the implementation uses: V_shift = V(rcut).
    const double v_unshifted = morse_v(D, alpha, r0, r);
    const double v_shift = morse_v(D, alpha, r0, rcut);
    const double want = v_unshifted - v_shift;
    EXPECT_NEAR(frame.meta.get(ATV::kEnergy), want, 1e-12);
    // Attractive when stretched: force on atom 0 points +x (toward atom 1).
    EXPECT_GT(frame.span(ATV::kAtom_fx)[0], 0.0);
    EXPECT_LT(frame.span(ATV::kAtom_fx)[1], 0.0);
    EXPECT_NEAR(frame.span(ATV::kAtom_fx)[0], -frame.span(ATV::kAtom_fx)[1], 1e-12);

    morse.destroy({ctx, frame});
}

TEST(PairMorse, AsNeighborConsumerReportsCutoff)
{
    // The covering half list is optional on one rank.
    ATV::cpu::PairMorse morse(1.0, 2.0, 1.2, /*cutoff=*/6.0);
    ASSERT_NE(morse.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(morse.as_neighbor_consumer()->neighbor_cutoff(), morse.pair_cutoff());
}

// ── Virial, requests and threading ───────────────────────────────────────

namespace
{
constexpr double kMorseD = 0.15;    // [eV]
constexpr double kMorseAlpha = 1.5; // [Å⁻¹]
constexpr double kMorseR0 = 3.0;    // [Å]
} // namespace

TEST(PairMorse, LaunchVirialMatchesPairSum)
{
    ATV::cpu::Frame f = pot_test::cluster(1.0);
    ATV::cpu::PairMorse morse{kMorseD, kMorseAlpha, kMorseR0, pot_test::kVirialCutoff};
    pot_test::expect_virial_matches_pair_sum(
        morse, f, pot_test::kVirialCutoff,
        [&](int, int, double r2) {
            const double r = std::sqrt(r2);
            const double x = std::exp(-kMorseAlpha * (r - kMorseR0));
            // dV/dr = 2 D α (1 − x) x
            const double dVdr = 2.0 * kMorseD * kMorseAlpha * (1.0 - x) * x;
            return -dVdr / r;
        },
        1.0);
}

TEST(PairMorse, LaunchVirialTraceIsMinusThreeVdEdV)
{
    pot_test::expect_virial_trace_is_minus_three_v_dedv(
        [] { return ATV::cpu::PairMorse{kMorseD, kMorseAlpha, kMorseR0, pot_test::kVirialCutoff}; },
        [](double l) { return pot_test::cluster(l); }, 1.0);
}

TEST(PairMorse, LaunchAppliesForceAndStressRequestsIndependently)
{
    pot_test::expect_force_and_stress_requests_independent(
        ATV::cpu::PairMorse{kMorseD, kMorseAlpha, kMorseR0, pot_test::kVirialCutoff});
}

TEST(PairMorse, LaunchIsBitReproduciblePerThreadCount)
{
    // 900 atoms, all pairs inside the cutoff: 404,550 pairs, enough to
    // thread (PairRowPartition::team_for).
    constexpr int kAtoms = 900;
    ATV::cpu::Frame f = pot_test::jittered_chain(kAtoms, 1.1, 500.0);
    const auto pairs = atv_test::all_pairs_half(kAtoms);
    ATV::cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    pot_test::expect_launch_bit_reproducible([] { return ATV::cpu::PairMorse(0.3, 1.2, 1.1, 60.0); }, f, ctx);
}

#ifdef _OPENMP
TEST(PairMorse, LaunchWithOneChunkPerThreadMatchesOneThread)
{
    // A partner far out in the ghost rows makes every chunk buffer span the
    // whole frame, so each of the four threads runs exactly one chunk (the
    // fixed chunk-per-thread path, not dynamic pickup).
    const int n = pot_test::kThreadedAtoms;
    const int ghosts = pot_test::kThreadedGhosts;
    auto pairs = atv_test::all_pairs_half(n);
    pairs.neighbors[static_cast<std::size_t>(pairs.firstneigh[0])] = n + ghosts - 1;
    ATV::cpu::md::PairRowPartition part;
    part.rebuild(pairs.inum, pairs.ilist.data(), pairs.numneigh.data(), pairs.firstneigh.data(),
                 pairs.neighbors.data());
    ASSERT_EQ(part.team(4), 4);
    ASSERT_EQ(part.chunks(4), 4);
    auto make = [] { return ATV::cpu::PairMorse(0.3, 1.2, 1.1, 60.0); };
    const auto one = pot_test::run_threaded(make, 1, pot_test::threaded_molecule(n, ghosts), pairs);
    const auto many = pot_test::run_threaded(make, 4, pot_test::threaded_molecule(n, ghosts), pairs);
    pot_test::expect_threaded_close(many, one);
    const auto again = pot_test::run_threaded(make, 4, pot_test::threaded_molecule(n, ghosts), pairs);
    EXPECT_EQ(again.energy, many.energy);
    EXPECT_EQ(again.fx, many.fx);
}
#endif
