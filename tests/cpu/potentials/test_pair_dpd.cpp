/// @file tests/cpu/potentials/test_pair_dpd.cpp
/// @brief Unit tests of `cpu::PairDpd` (cpu/potentials/pair_dpd.h): the
///        Groot-Warren conservative term, the random and dissipative terms,
///        the conservative-only virial (`pair_virial_helpers.h`), the
///        force/stress requests, the bit-reproducibility of the threaded
///        launch (`force_determinism_helpers.h`) and the ghost contract.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"

#include "cpu/potentials/force_determinism_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

TEST(PairDpd, LaunchMatchesGrootWarrenConservativeEnergyAndForce)
{
    // rc deliberately != 1: the Groot-Warren conservative energy is
    // U = ½ a r_c (1 − r/r_c)², and the shipped kernel dropped the r_c factor
    // for a long time without any gate noticing, because every DPD test and
    // regression in the tree used r_c = 1 Å, where the bug is invisible.
    // a is a force amplitude [eV/Å], so U must carry one power of length.
    const double a = 25.0;
    const double gamma = 0.0;
    const double T = 1.0;
    const double rc = 2.5;
    const double dt = 0.01;
    const double r = 1.25;
    // γ=0 → no D/R; w = 1 − r/rc = 0.5 → U = 0.5*25*2.5*0.25 = 7.8125 eV
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairDpd dpd(a, gamma, T, rc, dt, 1);
    dpd.set_step(0);
    dpd.build({ctx, f});
    dpd.launch({ctx, f, 0, 0});
    const double w = 1.0 - r / rc;
    EXPECT_NEAR(f.meta.get(kEnergy), 0.5 * a * rc * w * w, 1e-12);
    // Repulsive: F0x < 0
    EXPECT_LT(f.span(kAtom_fx)[0], 0.0);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -f.span(kAtom_fx)[1], 1e-12);
    // The force the same loop applies must be −dU/dr: F = a w. Pinning both
    // together is what makes the missing r_c impossible to reintroduce —
    // energy and force disagreed by exactly r_c while this test passed.
    EXPECT_NEAR(-f.span(kAtom_fx)[0], a * w, 1e-12);
    dpd.destroy({ctx, f});
}

namespace
{

// A DPD dimer with an OFF-AXIS separation and non-zero relative velocity, so
// every force component carries both the dissipative and the random term
// (an x-aligned pair at rest would put all the signal in one component).
constexpr double kA = 25.0;        // [eV/Å] soft repulsion amplitude
constexpr double kT = 300.0;       // [K] thermostat temperature
constexpr double kRc = 2.5;        // [Å] cutoff
constexpr double kDt = 0.01;       // [fs] timestep — F^R ∝ 1/√dt
constexpr std::uint64_t kSeed = 7; // stream seed

/// @brief Deterministic two-atom DPD frame; literals only, so two
///        constructions are bitwise identical.
cpu::Frame make_dpd_dimer()
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 1.0;
    f.span(kAtom_y)[1] = 0.6;
    f.span(kAtom_z)[1] = 0.4;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.span(kAtom_vx)[0] = 0.02;
    f.span(kAtom_vy)[0] = -0.01;
    f.span(kAtom_vz)[0] = 0.005;
    f.span(kAtom_vx)[1] = -0.015;
    f.span(kAtom_vy)[1] = 0.03;
    f.span(kAtom_vz)[1] = -0.02;
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// @brief Force on atom 0 after ONE launch at the given loop step.
///
/// `set_step` is deliberately NOT called: the step this style samples its
/// random stream at must come from the launch itself (`LaunchContext::step`),
/// which is the only step a component sees when a Driver owns the loop.
///
/// @param gamma Dissipative friction [eV·fs/Å²]; 0 switches both the
///              dissipative and the random term off (σ = √(2γk_BT)).
/// @param step  Loop step handed to `launch` [count].
/// @return `{fx, fy, fz}` on atom 0 [eV/Å].
std::array<double, 3> dpd_force_at_step(double gamma, int step, bool initializing = false)
{
    cpu::Frame f = make_dpd_dimer();
    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    ctx.exec.initializing_forces = initializing;
    cpu::PairDpd dpd(kA, gamma, kT, kRc, kDt, kSeed);
    dpd.build({ctx, f});
    dpd.launch({ctx, f, /*stage=*/0, step});
    const std::array<double, 3> force{f.span(kAtom_fx)[0], f.span(kAtom_fy)[0], f.span(kAtom_fz)[0]};
    dpd.destroy({ctx, f});
    return force;
}

} // namespace

// The DPD thermostat's random force must be redrawn every step: F^R is what
// injects the energy the dissipative term removes, and a stream frozen at one
// draw turns the thermostat into a constant, position-independent kick — the
// system heats or cools monotonically instead of sampling the target
// temperature. `set_step` is the direct/test entry point and nothing calls it
// under a Driver, so the step the stream is keyed on has to be the one the
// launch carries.
TEST(PairDpd, LaunchRedrawsRandomForceAtEachLaunchStep)
{
    constexpr double kGamma = 1.0; // [eV·fs/Å²] — σ = √(2γk_BT) ≈ 0.23
    const auto step0 = dpd_force_at_step(kGamma, 0);
    const auto step1 = dpd_force_at_step(kGamma, 1);

    // Identical positions, identical velocities, identical seed: the ONLY
    // difference between the two launches is the step, so every difference
    // below is the random draw and nothing else. The amplitude here is
    // σ·w/√dt ≈ 1 eV/Å, so a real redraw is many orders of magnitude above
    // this floor — the threshold exists to reject a difference that is only
    // rounding.
    EXPECT_GT(std::abs(step0[0] - step1[0]), 1e-9);
    EXPECT_GT(std::abs(step0[1] - step1[1]), 1e-9);
    EXPECT_GT(std::abs(step0[2] - step1[2]), 1e-9);

    // Non-vacuity, and the control that keeps the claim honest: with γ = 0
    // there is no random term at all (σ = 0) and no dissipative one, so the
    // two steps MUST agree exactly. A "fix" that perturbed the force with the
    // step number rather than redrawing the stream would break this.
    const auto quiet0 = dpd_force_at_step(0.0, 0);
    const auto quiet1 = dpd_force_at_step(0.0, 1);
    EXPECT_EQ(quiet0[0], quiet1[0]);
    EXPECT_EQ(quiet0[1], quiet1[1]);
    EXPECT_EQ(quiet0[2], quiet1[2]);
    // …and that control is itself non-vacuous: the conservative force is
    // live, so "equal" is not "both zero".
    EXPECT_GT(std::abs(quiet0[0]), 1e-9);
}

TEST(PairDpd, LaunchDrawsSetupNoiseFromPreviousCompletedStep)
{
    const auto setup = dpd_force_at_step(1.0, 0, true);
    EXPECT_EQ(setup, dpd_force_at_step(1.0, 0, true));
    EXPECT_NE(setup, dpd_force_at_step(1.0, 0));
    EXPECT_EQ(setup, dpd_force_at_step(1.0, -1));
    EXPECT_EQ(dpd_force_at_step(1.0, 7, true), dpd_force_at_step(1.0, 6));
    // With the thermostat disabled, setup cannot alter conservative forces.
    EXPECT_EQ(dpd_force_at_step(0.0, 0, true), dpd_force_at_step(0.0, 0));
}

TEST(PairDpd, LaunchDissipativeForceRemovesRelativeKineticEnergy)
{
    auto moving = make_dpd_dimer();
    auto stationary = moving;
    for (int i = 0; i < 2; ++i)
        stationary.span(kAtom_vx)[i] = stationary.span(kAtom_vy)[i] = stationary.span(kAtom_vz)[i] = 0;
    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(moving.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairDpd pair(0.0, 2.0, kT, kRc, kDt, kSeed);
    pair.build({ctx, moving});
    pair.launch({ctx, moving, 0, 3});
    pair.launch({ctx, stationary, 0, 3});
    // Same tags, geometry, step and seed cancel the random force exactly.
    double work = 0;
    for (int i = 0; i < 2; ++i)
    {
        work += (moving.span(kAtom_fx)[i] - stationary.span(kAtom_fx)[i]) * moving.span(kAtom_vx)[i];
        work += (moving.span(kAtom_fy)[i] - stationary.span(kAtom_fy)[i]) * moving.span(kAtom_vy)[i];
        work += (moving.span(kAtom_fz)[i] - stationary.span(kAtom_fz)[i]) * moving.span(kAtom_vz)[i];
    }
    EXPECT_LT(work, -1e-6);
    pair.destroy({ctx, moving});
}

TEST(PairDpd, LaunchIsRowPermutationInvariantWithConsumerTimestep)
{
    auto f = make_dpd_dimer();
    auto reversed = f;
    reversed.copy_row_from(f, 0, 1);
    reversed.copy_row_from(f, 1, 0);
    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairDpd pair(kA, 1.0, kT, kRc, kDt, kSeed);
    cpu::PairDpd reference(kA, 1.0, kT, kRc, 2 * kDt, kSeed);
    ASSERT_NE(pair.as_timestep_consumer(), nullptr);
    pair.as_timestep_consumer()->set_timestep(2 * kDt);
    pair.build({ctx, f});
    reference.build({ctx, reversed});
    pair.launch({ctx, f, 0, 11});
    reference.launch({ctx, reversed, 0, 11});
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[i], reversed.span(kAtom_fx)[1 - i]);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[i], reversed.span(kAtom_fy)[1 - i]);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[i], reversed.span(kAtom_fz)[1 - i]);
    }
    pair.destroy({ctx, f});
    reference.destroy({ctx, reversed});
}

// ── Virial and requests ──────────────────────────────────────────────────
//
// Only the conservative force has a virial. `F^D` and `F^R` are thermostat
// forces: both average to zero at equilibrium (`⟨r̂·v_ij⟩ = 0`, `⟨θ⟩ = 0`), the
// invariant measure of the DPD thermostat is the Gibbs measure of the
// conservative potential alone, and `F^R ∝ 1/√dt` diverges as the timestep
// shrinks. Tallying them would put unbounded noise into a barostat and break
// the only exact statement available here, `tr(σ) = −3V dE/dV` — the style
// reports the conservative energy and nothing else. Pinned by
// `LaunchVirialExcludesDissipativeAndRandomForces` below.

namespace
{
constexpr double kDpdA = 25.0;  // [eV/Å]
constexpr double kDpdRc = 6.0;  // [Å]
constexpr double kDpdT = 300.0; // [K]
constexpr double kDpdDt = 1.0;  // [fs]

/// @brief The virial cluster with a deterministic non-zero velocity field.
cpu::Frame moving_cluster(double lambda)
{
    cpu::Frame f = pot_test::cluster(lambda);
    for (int i = 0; i < pot_test::kVirialN; ++i)
    {
        const double a = 0.9 * i + 0.15;
        f.span(kAtom_vx)[i] = 0.02 * std::sin(a);
        f.span(kAtom_vy)[i] = 0.02 * std::cos(1.7 * a);
        f.span(kAtom_vz)[i] = 0.02 * std::sin(2.3 * a);
    }
    return f;
}
} // namespace

TEST(PairDpd, LaunchConservativeVirialMatchesPairSum)
{
    cpu::Frame f = pot_test::cluster(1.0);
    cpu::PairDpd dpd{kDpdA, /*gamma=*/0.0, kDpdT, kDpdRc, kDpdDt, 1};
    pot_test::expect_virial_matches_pair_sum(
        dpd, f, kDpdRc,
        [&](int, int, double r2) {
            const double r = std::sqrt(r2);
            // F^C = a w r̂, w = 1 − r/r_c ⇒ −U'/r = a w / r
            return kDpdA * (1.0 - r / kDpdRc) / r;
        },
        1.0);
}

TEST(PairDpd, LaunchVirialTraceIsMinusThreeVdEdV)
{
    pot_test::expect_virial_trace_is_minus_three_v_dedv(
        [] { return cpu::PairDpd{kDpdA, /*gamma=*/0.0, kDpdT, kDpdRc, kDpdDt, 1}; },
        [](double l) { return pot_test::cluster(l); }, 1.0);
}

TEST(PairDpd, LaunchVirialExcludesDissipativeAndRandomForces)
{
    cpu::Frame f_c = moving_cluster(1.0);
    cpu::Frame f_dr = moving_cluster(1.0);
    cpu::PairDpd conservative{kDpdA, /*gamma=*/0.0, kDpdT, kDpdRc, kDpdDt, 1};
    cpu::PairDpd thermostatted{kDpdA, /*gamma=*/2.0, kDpdT, kDpdRc, kDpdDt, 1};
    double e_c = 0;
    double e_dr = 0;
    pot_test::Voigt s_c;
    pot_test::Voigt s_dr;
    pot_test::run_style(conservative, f_c, e_c, s_c);
    pot_test::run_style(thermostatted, f_dr, e_dr, s_dr);

    // The thermostat must actually be doing something, or this proves nothing.
    double max_df = 0.0;
    for (int i = 0; i < pot_test::kVirialN; ++i)
        max_df = std::max(max_df, std::fabs(f_dr.span(kAtom_fx)[i] - f_c.span(kAtom_fx)[i]));
    EXPECT_GT(max_df, 1e-6);
    EXPECT_GT(std::fabs(s_c.trace()), 1.0);

    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(s_dr.v[k], s_c.v[k], 1e-12 * std::max(1.0, std::fabs(s_c.v[k]))) << "Voigt component " << k;
    EXPECT_NEAR(e_dr, e_c, 1e-12 * std::max(1.0, std::fabs(e_c)));
}

TEST(PairDpd, LaunchAppliesForceAndStressRequestsIndependently)
{
    pot_test::expect_force_and_stress_requests_independent(cpu::PairDpd{kDpdA, 1.0, kDpdT, kDpdRc, kDpdDt, 5});
}

// ── Threading ────────────────────────────────────────────────────────────

TEST(PairDpd, LaunchRandomForcesAreBitReproduciblePerThreadCount)
{
    // F^R is pair-seeded (seed, step, tags): thread order never enters it.
    constexpr int kAtoms = 900;
    cpu::Frame f = pot_test::jittered_chain(kAtoms, 1.1, 500.0);
    for (int i = 0; i < kAtoms; ++i)
    {
        f.span(kAtom_vx)[i] = 0.01 * std::sin(1.0 + i);
        f.span(kAtom_vy)[i] = 0.01 * std::cos(2.0 + i);
        f.span(kAtom_vz)[i] = 0.01 * std::sin(3.0 * i);
    }
    const auto pairs = pot_test::all_pairs_half_list(kAtoms);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    pot_test::expect_launch_bit_reproducible([] { return cpu::PairDpd(2.0, 4.5, 1.0, 60.0, 0.01, 7); }, f, ctx);
}

// ── Ghost contract ───────────────────────────────────────────────────────

/// `pair_dpd` is the only style in the tree that reads a neighbour's velocity
/// (`v[j] - v[i]`), and what it needs is not "send velocities once per
/// rebuild" but "\f$v_j\f$ is current when I compute \f$F^D\f$". That is
/// `step` freshness.
TEST(PairDpd, DeclareGhostsReadsVelocitiesAtStepFreshness)
{
    cpu::PairDpd dpd{/*a=*/25.0, /*gamma=*/4.5, /*temperature=*/1.0,
                     /*cutoff=*/1.0, /*dt=*/0.01};
    GhostContract c;
    c.declare(dpd.declare_ghosts());
    for (std::string_view v : {"vx", "vy", "vz"})
    {
        ASSERT_TRUE(c.contains(v)) << v;
        EXPECT_EQ(c.find(v)->freshness, Freshness::step) << v;
        EXPECT_EQ(c.find(v)->access, GhostAccess::read) << v;
    }
}

TEST(PairDpd, LaunchSkipsNearOverlapAndCutoffButIncludesEpsilon)
{
    for (double r : {0.0, std::nextafter(1e-10, 0.0), 1e-10, kRc})
    {
        auto f = make_dpd_dimer();
        f.span(kAtom_x)[1] = r;
        f.span(kAtom_y)[1] = f.span(kAtom_z)[1] = 0;
        cpu::Context ctx;
        const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
        ctx.md.pair_list = &pairs;
        cpu::PairDpd pair{kA, 0, kT, kRc, kDt};
        pair.build({ctx, f});
        pair.launch({ctx, f, 0, 0});
        const double w = r == 1e-10 ? 1 - r / kRc : 0;
        EXPECT_NEAR(f.meta.get(kEnergy), 0.5 * kA * kRc * w * w, 1e-12) << r;
        EXPECT_NEAR(f.span(kAtom_fx)[0], -kA * w, 1e-12) << r;
        EXPECT_EQ(f.span(kAtom_fx)[0], -f.span(kAtom_fx)[1]);
        pair.destroy({ctx, f});
    }
}

TEST(PairDpd, ConstructorRejectsInvalidAmplitudeTables)
{
    using Table = std::vector<std::vector<double>>;
    for (const Table& table :
         {Table{}, Table{{1, 2}, {2}}, Table{{1, 2}, {3, 4}}, Table{{std::numeric_limits<double>::infinity()}}})
        EXPECT_THROW((cpu::PairDpd{table, 1, kT, kRc, kDt}), std::invalid_argument);
}

TEST(PairDpd, LaunchUsesForceFieldTypesAndShiftedTagStream)
{
    auto f = make_dpd_dimer();
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_tag)[0] = 81;
    f.span(kAtom_tag)[1] = 13;
    auto reference = f;
    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairDpd table{{{2, kA}, {kA, 3}}, 1, kT, kRc, kDt, kSeed};
    cpu::PairDpd scalar{kA, 1, kT, kRc, kDt, kSeed};
    table.set_step(7);
    table.build({ctx, f});
    scalar.build({ctx, reference});
    table.launch({ctx, f, 0, 4});
    scalar.launch({ctx, reference, 0, 11});
    EXPECT_EQ(f.meta.get(kEnergy), reference.meta.get(kEnergy));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        EXPECT_EQ(f.span(key)[0], reference.span(key)[0]);
        EXPECT_EQ(f.span(key)[0], -f.span(key)[1]);
    }
    EXPECT_NE(f.span(kAtom_fx)[0], dpd_force_at_step(1, 11)[0]);
    table.destroy({ctx, f});
    scalar.destroy({ctx, reference});
}
