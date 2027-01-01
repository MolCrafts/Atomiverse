/// @file tests/cpu/potentials/test_pair_lj_cut_coul_long.cpp
/// @brief Unit tests of the fused lj/cut/coul/long style
///        `cpu::PairLJCutCoulLong` (cpu/potentials/pair_lj_cut_coul_long.h):
///        analytic real-space erfc, special weights, typed per-pair cutoffs,
///        the r⁻⁴ attraction and the tail correction (the typed checks are
///        shared with `cpu::PairLJCut` through `typed_lj_helpers.h`), the
///        ghost contract and the style name.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"

#include "core/typed_lj_cases.h"
#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include "cpu/potentials/typed_lj_helpers.h"

using namespace ATV;
using namespace typed_lj_cases;

namespace pot_test = atv_test::potentials;

namespace
{

constexpr double kAlpha = 0.3;
constexpr double kTol = pot_test::kTypedTol;

/// Mounts the k-space partner of the real-space Coulomb.
struct WithEwald
{
    void operator()(cpu::Evaluate& eval) const { eval.set_evaluator(cpu::KSpaceEwald{kAlpha, 1e-6}); }
};

/// One Evaluate pass of `pair` with its Ewald partner.
pot_test::TypedResult coul_long(cpu::Frame f, cpu::PairLJCutCoulLong pair)
{
    return pot_test::evaluate_typed(std::move(f), std::move(pair), WithEwald{});
}

/// The typed style of `typed_lj_helpers.h` at the global cutoff.
cpu::PairLJCutCoulLong typed_coul_long(std::vector<LJTypeCoeff> rows)
{
    return cpu::PairLJCutCoulLong{std::move(rows), kAlpha, kCutoff};
}

// erfc, e^{-x²} and the two pair factors in long double (glibc erfcl/expl).
struct Exact
{
    long double erfc, expm, e, f;
};
Exact exact(double r2, double alpha)
{
    const long double r = sqrtl(static_cast<long double>(r2));
    const long double x = alpha * r;
    const long double er = erfcl(x);
    const long double em = expl(-x * x);
    return {er, em, er / r, (er + 1.1283791670955125738961589031L * x * em) / (r * r * r)};
}

} // namespace

// ── Name, cutoffs, ghost contract ─────────────────────────────────────────

TEST(PairLJCutCoulLong, NameIsLammpsStyle)
{
    cpu::PairLJCutCoulLong p({{{0, 0, 0.01, 3.0}}, 0.25, 8.0});
    EXPECT_EQ(p.name(), "lj/cut/coul/long");
}

TEST(PairLJCutCoulLong, PairCutoffReportsLargestPairCutoffNotCoulombCutoff)
{
    cpu::PairLJCutCoulLong pair{{{0, 0, kEps0, kSig0, kCut0}}, kAlpha, kCutoff};
    EXPECT_NEAR(static_cast<double>(pair.pair_cutoff()), kCutoff, kTol);
    EXPECT_NEAR(static_cast<double>(pair.long_range_contract().real_cutoff), kCutoff, kTol);
    cpu::PairLJCutCoulLong wide{diagonal_rows(), kAlpha, kCutoff};
    EXPECT_NEAR(static_cast<double>(wide.pair_cutoff()), kCut1, kTol);
    EXPECT_NEAR(static_cast<double>(wide.long_range_contract().real_cutoff), kCutoff, kTol);
}

TEST(PairLJCutCoulLong, DeclareGhostsReadsChargeAtStableFreshness)
{
    const cpu::PairLJCutCoulLong lj_coul_long{{{0, 0, 0.0067, 3.1589}}, /*alpha=*/0.25, /*cutoff=*/9.0};
    pot_test::expect_declares_ghost_charge_read_at_stable_freshness(lj_coul_long);
}

// ── Real-space Coulomb ────────────────────────────────────────────────────

TEST(PairLJCutCoulLong, LaunchRealSpaceCoulombMatchesAnalyticErfc)
{
    // Two charges, ε = 0: the pair energy and force are exactly
    // k_e q_i q_j erfc(αr)/r and its derivative (no table, no polynomial).
    const double alpha = 0.35;
    const double cutoff = 9.0;
    for (double r : {0.9, 2.2, 3.6, 5.0, 8.2, 8.99})
    {
        cpu::Frame frame(2);
        frame.box = cpu::Box::cubic(40.0);
        frame.span(kAtom_x)[0] = 1.0;
        frame.span(kAtom_x)[1] = 1.0 + r;
        frame.span(kAtom_charge)[0] = 0.7;
        frame.span(kAtom_charge)[1] = -0.45;
        frame.span(kAtom_tag)[0] = 1;
        frame.span(kAtom_tag)[1] = 2;
        cpu::PairList pairs;
        pairs.inum = 2;
        pairs.ilist = {0, 1};
        pairs.numneigh = {1, 0};
        pairs.firstneigh = {0, 1};
        pairs.neighbors = {1};
        pairs.total_pairs = 1;
        cpu::Context context;
        context.md.pair_list = &pairs;
        cpu::PairLJCutCoulLong pair({{0, 0, 0.0, 1.0}}, alpha, cutoff);
        pair.set_special_bonds(1, 1, 1, 1, 1, 1);
        pair.build({context, frame});
        pair.launch({context, frame, 0, 0, true, true});
        const Exact ref = exact(r * r, alpha);
        const double qq = ATV::units::UnitSystem::lj().coulomb_constant() * 0.7 * -0.45;
        const double e_ref = qq * static_cast<double>(ref.e);
        const double f_ref = qq * static_cast<double>(ref.f) * (-r);
        EXPECT_NEAR(frame.meta.get(kEnergy), e_ref, 4e-15 * std::abs(e_ref)) << "r=" << r;
        EXPECT_NEAR(frame.span(kAtom_fx)[0], f_ref, 4e-15 * std::abs(f_ref)) << "r=" << r;
        EXPECT_NEAR(frame.span(kAtom_fx)[1], -f_ref, 4e-15 * std::abs(f_ref)) << "r=" << r;
        pair.destroy({context, frame});
    }
}

TEST(PairLJCutCoulLong, LaunchInitializesSpecialScaleCacheAtZeroListVersion)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20.0);
    frame.span(kAtom_x)[1] = 2.0;
    frame.span(kAtom_tag)[0] = 1;
    frame.span(kAtom_tag)[1] = 2;
    cpu::PairList pairs;
    pairs.inum = 2;
    pairs.ilist = {0, 1};
    pairs.numneigh = {1, 0};
    pairs.firstneigh = {0, 1};
    pairs.neighbors = {1};
    pairs.total_pairs = 1;
    ASSERT_EQ(pairs.version, 0u);
    cpu::Context context;
    context.md.pair_list = &pairs;
    cpu::PairLJCutCoulLong pair({{0, 0, 1.0, 1.0}}, 0.3, 8.0);
    pair.set_special_bonds_amber();
    pair.set_energy_shift(false);
    pair.build({context, frame});
    pair.launch({context, frame, 0, 0, true, true});
    const double invr6 = 1.0 / 64.0;
    EXPECT_NEAR(frame.meta.get(kEnergy), 4.0 * (invr6 * invr6 - invr6), 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -12.0 * (2.0 * invr6 * invr6 - invr6), 1e-14);
    pair.destroy({context, frame});
}

TEST(PairLJCutCoulLong, LaunchPreservesPublishedSpecialEntriesAcrossRebuilds)
{
    auto f = pot_test::four_atom_chain();
    f.box = cpu::Box::cubic(20);
    const double xyz[][3] = {{0, 0, 0}, {1.25, 0.5, 0.375}, {1.75, 1.625, 1.25}, {2.25, 2.25, 2.125}};
    const double q[] = {0.7, -0.2, 0.1, -0.6};
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_charge)[i] = q[i];
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
    }

    // Only the first row is published. All six pairs lie inside the style cutoff.
    cpu::PairList pairs;
    pairs.cutoff = 1;
    pairs.inum = 4;
    pairs.ilist = {0, 1, 2, 3};
    pairs.numneigh = {3, 0, 0, 0};
    pairs.firstneigh = {0, 3, 3, 3};
    pairs.neighbors = {3, 1, 2};
    pairs.total_pairs = 3;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    const double lj[] = {0.25, 0.5, 0.75};
    const double coul[] = {0.875, 0.625, 0.375};
    cpu::PairLJCutCoulLong pair({{0, 0, 1, 1}}, kAlpha, 8);
    pair.set_special_bonds(lj[0], lj[1], lj[2], coul[0], coul[1], coul[2]);
    pair.set_energy_shift(false);
    pair.build({ctx, f});

    // For the chain's first atom, partner index equals bond distance.
    double energy = 0;
    double force[4][3]{};
    double virial[6]{};
    for (int j = 1; j < 4; ++j)
    {
        const auto& [x, y, z] = xyz[j];
        const double r2 = x * x + y * y + z * z;
        const double r = std::sqrt(r2);
        const double u6 = 1 / (r2 * r2 * r2);
        const double qq = q[0] * q[j];
        const Exact ref = exact(r2, kAlpha);
        const double correction = (1 - coul[j - 1]) / r;
        energy += 4 * lj[j - 1] * u6 * (u6 - 1) + qq * (static_cast<double>(ref.e) - correction);
        const double scalar =
            24 * lj[j - 1] * u6 * (2 * u6 - 1) / r2 + qq * (static_cast<double>(ref.f) - correction / r2);
        for (int d = 0; d < 3; ++d)
        {
            force[j][d] = scalar * xyz[j][d];
            force[0][d] -= force[j][d];
        }
        const double tensor[] = {x * x, y * y, z * z, x * y, x * z, y * z};
        for (int d = 0; d < 6; ++d)
            virial[d] += scalar * tensor[d];
    }
    for (int version = 0; version < 2; ++version)
    {
        if (version == 1)
        {
            std::swap(pairs.neighbors[0], pairs.neighbors[1]);
            ++pairs.version;
        }
        for (bool stress : {true, false})
        {
            pot_test::zero_forces_energy(f);
            f.meta.get(kStress).fill(17);
            pair.launch({ctx, f, 0, 0, true, stress});
            EXPECT_NEAR(f.meta.get(kEnergy), energy, 1e-13);
            EXPECT_NEAR(f.meta.get(kEnergyPair), energy, 1e-13);
            for (int i = 0; i < 4; ++i)
            {
                EXPECT_NEAR(f.span(kAtom_fx)[i], force[i][0], 1e-13);
                EXPECT_NEAR(f.span(kAtom_fy)[i], force[i][1], 1e-13);
                EXPECT_NEAR(f.span(kAtom_fz)[i], force[i][2], 1e-13);
            }
            for (int d = 0; d < 6; ++d)
                EXPECT_NEAR(f.meta.get(kStress)[d], 17 + (stress ? virial[d] : 0), 1e-13);
        }
    }
    pair.destroy({ctx, f});
}

// ── Typed per-pair cutoffs (shared with PairLJCut) ────────────────────────

TEST(PairLJCutCoulLong, LaunchInteractsInsideMixedCutoff)
{
    pot_test::expect_mixed_pair_inside_mixed_cutoff(typed_coul_long, WithEwald{});
}

TEST(PairLJCutCoulLong, LaunchSkipsMixedPairBeyondMixedCutoff)
{
    pot_test::expect_mixed_pair_outside_mixed_cutoff(typed_coul_long, WithEwald{});
}

TEST(PairLJCutCoulLong, LaunchExtendsDiagonalBeyondCoulombCutoff)
{
    pot_test::expect_diagonal_cutoff_beyond_global(typed_coul_long, WithEwald{});
}

TEST(PairLJCutCoulLong, LaunchUsesExplicitCrossRowOverMix)
{
    pot_test::expect_explicit_cross_row_overrides_mix(typed_coul_long, WithEwald{});
}

TEST(PairLJCutCoulLong, LaunchShiftsLorentzBerthelotTableAtGlobalCutoff)
{
    const double r = 5.0;
    pot_test::expect_pair(
        coul_long(pot_test::typed_dimer(0, 1, r), {{{0, 0, kEps0, kSig0}, {1, 1, kEps1, kSig1}}, kAlpha, kCutoff}),
        lj_shifted(kEps01, kSig01, kCutoff, r), lj_force(kEps01, kSig01, kCutoff, r), r);
}

TEST(PairLJCutCoulLong, LaunchIgnoresZeroEpsilonRowCutoffForCoulombAndLJ)
{
    // An epsilon = 0 row with a cutoff beyond the Coulomb one raises the
    // reported (neighbor) cutoff but must not move the Coulomb cutoff or an
    // interacting LJ pair's cutoff: the table is still Lorentz-Berthelot at
    // the global cutoff (the CUDA per-atom tile path).
    const double r = 9.5;
    const double q = 0.5;
    const std::vector<LJTypeCoeff> wide = {{0, 0, 0.0, 1.0, 10.0}, {1, 1, kEps0, kSig0}};
    const std::vector<LJTypeCoeff> plain = {{0, 0, 0.0, 1.0}, {1, 1, kEps0, kSig0}};
    cpu::PairLJCutCoulLong probe{wide, kAlpha, kCutoff};
    EXPECT_NEAR(static_cast<double>(probe.pair_cutoff()), 10.0, kTol);
    // Charged type-0 pair beyond the Coulomb cutoff: k-space only, as with
    // the plain row.
    const pot_test::TypedResult a = coul_long(pot_test::typed_dimer(0, 0, r, false, q, -q), {wide, kAlpha, kCutoff});
    const pot_test::TypedResult b = coul_long(pot_test::typed_dimer(0, 0, r, false, q, -q), {plain, kAlpha, kCutoff});
    ASSERT_NE(b.energy, 0.0);
    EXPECT_NEAR(a.energy, b.energy, kTol);
    EXPECT_NEAR(a.fx[1], b.fx[1], kTol);
    EXPECT_NEAR(a.w[0], b.w[0], kTol);
    // Interacting LJ pair (1, 1) beyond its cutoff (the global one): zero.
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(1, 1, r), {wide, kAlpha, kCutoff}), 0.0, 0.0, r);
}

TEST(PairLJCutCoulLong, LaunchAddsNothingForBondedPairBeyondCutoffs)
{
    // LAMMPS lj/cut/coul/long: an excluded (Amber 1-2) pair beyond the LJ
    // and Coulomb cutoffs gets no LJ and no -(1 - factor_coul) qq/r term, so
    // the bonded and unbonded runs agree (k-space only).
    const double r = 9.5;
    const double q = 0.5;
    auto run = [&](bool bonded) {
        return coul_long(pot_test::typed_dimer(0, 0, r, bonded, q, -q), {diagonal_rows(), kAlpha, kCutoff});
    };
    const pot_test::TypedResult bonded = run(true);
    const pot_test::TypedResult free = run(false);
    ASSERT_NE(free.energy, 0.0);
    EXPECT_NEAR(bonded.energy, free.energy, kTol);
    EXPECT_NEAR(bonded.fx[1], free.fx[1], kTol);
    EXPECT_NEAR(bonded.fx[0], free.fx[0], kTol);
    EXPECT_NEAR(bonded.w[0], free.w[0], kTol);
}

TEST(PairLJCutCoulLong, SetTypeCoeffOverridesAndExtendsTable)
{
    const double r = 7.2;
    cpu::PairLJCutCoulLong pair{diagonal_rows(), kAlpha, kCutoff};
    pair.set_type_coeff({0, 1, 0.3, 3.2, 7.5});
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 1, r), std::move(pair)), lj_shifted(0.3, 3.2, 7.5, r),
                          lj_force(0.3, 3.2, 7.5, r), r);
    // A wider row raises the neighbor cutoff, never the Coulomb one.
    cpu::PairLJCutCoulLong wide{diagonal_rows(), kAlpha, kCutoff};
    wide.set_type_coeff({2, 2, 0.01, 3.0, 12.0});
    EXPECT_NEAR(static_cast<double>(wide.pair_cutoff()), 12.0, kTol);
    EXPECT_NEAR(static_cast<double>(wide.long_range_contract().real_cutoff), kCutoff, kTol);
    EXPECT_THROW(wide.set_type_coeff({0, 0, -1.0, 3.0}), std::invalid_argument);
}

TEST(PairLJCutCoulLong, SetEnergyShiftOffGivesPlainLJ)
{
    const double r = 7.0;
    auto shifted = cpu::PairLJCutCoulLong{diagonal_rows(), kAlpha, kCutoff};
    shifted.set_energy_shift(false);
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 1, r), std::move(shifted)), lj(kEps01, kSig01, r),
                          lj_force(kEps01, kSig01, kCut01, r), r);
}

// ── r⁻⁴ attraction ────────────────────────────────────────────────────────

TEST(PairLJCutCoulLong, SetR4AttractionAddsToLJ)
{
    pot_test::expect_r4_attraction_adds_to_lj(typed_coul_long, WithEwald{});
}

TEST(PairLJCutCoulLong, SetR4AttractionAloneIsContinuousAtItsCutoff)
{
    pot_test::expect_r4_alone_continuous_at_cutoff(typed_coul_long, WithEwald{});
}

// ── GROMACS force switch ──────────────────────────────────────────────────

namespace
{
constexpr double kSwitchInner = 5.0; // below every diagonal and mixed cutoff

cpu::PairLJCutCoulLong switched_coul_long()
{
    auto switched = cpu::PairLJCutCoulLong{diagonal_rows(), kAlpha, kCutoff};
    switched.set_force_switch(kSwitchInner);
    return switched;
}
} // namespace

TEST(PairLJCutCoulLong, SetForceSwitchZeroesForceAndEnergyAtCutoff)
{
    for (double r : {kCut01, kCut01 + 1e-6})
    {
        const auto at = coul_long(pot_test::typed_dimer(0, 1, r), switched_coul_long());
        EXPECT_EQ(at.energy, 0);
        EXPECT_EQ(at.fx[1], 0);
        EXPECT_EQ(at.w[0], 0);
    }
    const double r = kCut01 - 1e-6;
    const auto got = coul_long(pot_test::typed_dimer(0, 1, r), switched_coul_long());
    EXPECT_NEAR(got.energy, 0.0, 1e-12);
    EXPECT_NEAR(got.fx[1], 0.0, 1e-12);
}

TEST(PairLJCutCoulLong, SetForceSwitchKeepsForceBelowInnerAndEnergyIntegral)
{
    // Below r1 the force is plain LJ and the energy is LJ plus one constant.
    const auto at4 = coul_long(pot_test::typed_dimer(0, 1, 4.0), switched_coul_long());
    const auto at45 = coul_long(pot_test::typed_dimer(0, 1, 4.5), switched_coul_long());
    EXPECT_NEAR(at4.fx[1], lj_force(kEps01, kSig01, kCut01, 4.0), kTol);
    EXPECT_NEAR(at4.energy - lj(kEps01, kSig01, 4.0), at45.energy - lj(kEps01, kSig01, 4.5), kTol);
    // Inside the switch the force is -dU/dr of the switched energy.
    const double r = 7.0;
    const double h = 1e-4;
    const auto mid = coul_long(pot_test::typed_dimer(0, 1, r), switched_coul_long());
    const double up = coul_long(pot_test::typed_dimer(0, 1, r + h), switched_coul_long()).energy;
    const double down = coul_long(pot_test::typed_dimer(0, 1, r - h), switched_coul_long()).energy;
    EXPECT_NEAR(mid.fx[1], -(up - down) / (2 * h), 1e-9);
    EXPECT_GT(std::abs(mid.fx[1] - lj_force(kEps01, kSig01, kCut01, r)), 1e-6);
}

TEST(PairLJCutCoulLong, SetForceSwitchUsesResolvedCutoffs)
{
    // Closed-form Hermite integrals.
    // The x force in the off-axis record for tag 1 is one third of F.
    const std::vector<LJTypeCoeff> rows{{0, 0, 1, 1, 3}, {1, 1, 1, 2, 5}};
    auto run = [&](int type, double r) {
        auto switched = typed_coul_long(rows);
        switched.set_type_coeff({0, 1, 1, 1, 4.5});
        switched.set_energy_shift(type == 0);
        switched.set_force_switch(2);
        return coul_long(pot_test::typed_dimer(0, type, r), std::move(switched));
    };
    pot_test::expect_pair(run(0, 1.9375), -0.06111158315465779, -0.2253103599489765, 1.9375);
    pot_test::expect_pair(run(0, 2), -0.04844913156157556, -0.181640625, 2);
    pot_test::expect_pair(run(0, 2.0625), -0.03821845683168106, -0.1470220674836132, 2.0625);
    pot_test::expect_pair(run(0, 2.5), -0.004931990878440313, -0.03034313868079458, 2.5);
    pot_test::expect_pair(run(1, 2.5), -0.014538158494990106, -0.03885280424984718, 2.5);
}

TEST(PairLJCutCoulLong, SetForceSwitchIgnoresInactiveShortCutoffs)
{
    const std::vector<LJTypeCoeff> rows{{0, 0, 1, 1, 3}, {1, 1, 0, 1, 1}};
    auto switched = typed_coul_long(rows);
    switched.set_force_switch(2);
    const auto got = coul_long(pot_test::typed_dimer(0, 0, 2.5), std::move(switched));
    pot_test::expect_pair(got, -0.004931990878440313, -0.03034313868079458, 2.5);
}

TEST(PairLJCutCoulLong, SetForceSwitchLeavesOtherTermsIndependent)
{
    // Inactive LJ row with a shorter cutoff than the switch. Compare the
    // same charged dimer with and without a longer-ranged attraction.
    const std::vector<LJTypeCoeff> rows{{0, 0, 0, 1, 1}};
    const double r = 3;
    auto frame = [=] { return pot_test::typed_dimer(0, 0, r, false, 0.1, -0.1); };
    const auto plain = coul_long(frame(), typed_coul_long(rows));
    auto switched = typed_coul_long(rows);
    switched.set_r4_attraction({{0, 0, 1, 1, 4}});
    switched.set_force_switch(2);
    const auto got = coul_long(frame(), std::move(switched));
    EXPECT_NEAR(got.energy, plain.energy + r4(1, 1, 4, r), kTol);
    EXPECT_NEAR(got.fx[1], plain.fx[1] + r4_force(1, 1, 4, r), kTol);
}

TEST(PairLJCutCoulLong, SetForceSwitchZeroRestoresEnergyShift)
{
    const double r = 7;
    auto switched = switched_coul_long();
    switched.set_force_switch(0);
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 1, r), std::move(switched)),
                          lj_shifted(kEps01, kSig01, kCut01, r), lj_force(kEps01, kSig01, kCut01, r), r);
}

TEST(PairLJCutCoulLong, SetForceSwitchLeavesBondedPairUnswitched)
{
    const double r = 7.0;
    auto scaled = switched_coul_long();
    scaled.set_special_bonds(1, 1, 1, 1, 1, 1);
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 1, r, true), std::move(scaled)), lj(kEps01, kSig01, r),
                          lj_force(kEps01, kSig01, kCut01, r), r);
}

TEST(PairLJCutCoulLong, SetForceSwitchDistinguishesAdjacentOrdinaryAndListedPairs)
{
    // Only the first of two equal-length interactions is listed.
    auto f = pot_test::typed_line({0, 0, 0}, {10, 12.5, 15}, false);
    f.add_bond(0, 1, 0);
    f.build_special_list();
    auto switched = typed_coul_long({{0, 0, 1, 1, 3}});
    switched.set_special_bonds(1, 1, 1, 1, 1, 1);
    switched.set_force_switch(2);
    const auto got = coul_long(std::move(f), std::move(switched));
    const double listed = lj_force(1, 1, 3, 2.5);
    constexpr double ordinary = -0.03034313868079458;
    EXPECT_NEAR(got.energy, lj(1, 1, 2.5) - 0.004931990878440313, kTol);
    EXPECT_NEAR(got.fx[0], -listed, kTol);
    EXPECT_NEAR(got.fx[1], listed - ordinary, kTol);
    EXPECT_NEAR(got.fx[2], ordinary, kTol);
    EXPECT_NEAR(got.w[0], 2.5 * (listed + ordinary), kTol);
}

TEST(PairLJCutCoulLong, SetForceSwitchRejectsNegativeRadius)
{
    cpu::PairLJCutCoulLong pair{diagonal_rows(), kAlpha, kCutoff};
    EXPECT_THROW(pair.set_force_switch(-1.0), std::invalid_argument);
    EXPECT_THROW(pair.set_force_switch(INFINITY), std::invalid_argument);
    EXPECT_THROW(pair.set_force_switch(std::nan("")), std::invalid_argument);
}

TEST(PairLJCutCoulLong, BuildRejectsForceSwitchWithTailOrPastCutoff)
{
    auto with_tail = switched_coul_long();
    with_tail.set_tail_correction(true);
    EXPECT_THROW(coul_long(pot_test::typed_dimer(0, 1, 4.0), std::move(with_tail)), std::invalid_argument);
    auto switched = typed_coul_long(diagonal_rows());
    switched.set_tail_correction(true);
    switched.set_force_switch(kSwitchInner);
    EXPECT_THROW(coul_long(pot_test::typed_dimer(0, 1, 4.0), std::move(switched)), std::invalid_argument);
    // kCut0 = 6 is the smallest active cutoff.
    auto switched2 = cpu::PairLJCutCoulLong{diagonal_rows(), kAlpha, kCutoff};
    switched2.set_force_switch(kCut0);
    EXPECT_THROW(coul_long(pot_test::typed_dimer(0, 1, 4.0), std::move(switched2)), std::invalid_argument);
}

// ── Potential switch ──────────────────────────────────────────────────────

namespace
{
// U = 4(r⁻¹² − r⁻⁶), r₁ = 2, r_c = 3: x = 1/2, S = 1/2 and S' = −15/8 at r = 2.5.
cpu::PairLJCutCoulLong potential_switched_coul_long()
{
    auto switched = cpu::PairLJCutCoulLong{{{0, 0, 1, 1, 3}}, kAlpha, kCutoff};
    switched.set_potential_switch(2);
    return switched;
}
} // namespace

TEST(PairLJCutCoulLong, SetPotentialSwitchMultipliesEnergyAndDerivesForce)
{
    const double r = 2.5;
    const double u = 4 * (std::pow(r, -12) - std::pow(r, -6));
    const double f = 24 * (2 * std::pow(r, -13) - std::pow(r, -7));
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 0, r), potential_switched_coul_long()), u / 2,
                          f / 2 + 15.0 / 8.0 * u, r);
    // Plain LJ without an energy shift below r1, nothing at the cutoff.
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 0, 1.5), potential_switched_coul_long()), lj(1, 1, 1.5),
                          lj_force(1, 1, 3, 1.5), 1.5);
    const auto at = coul_long(pot_test::typed_dimer(0, 0, 3.0), potential_switched_coul_long());
    EXPECT_EQ(at.energy, 0);
    EXPECT_EQ(at.fx[1], 0);
}

TEST(PairLJCutCoulLong, SetPotentialSwitchLeavesBondedPairUnswitched)
{
    auto scaled = potential_switched_coul_long();
    scaled.set_special_bonds(1, 1, 1, 1, 1, 1);
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 0, 2.5, true), std::move(scaled)), lj(1, 1, 2.5),
                          lj_force(1, 1, 3, 2.5), 2.5);
}

TEST(PairLJCutCoulLong, SetPotentialSwitchRejectsBadRadiusTailAndForceSwitch)
{
    auto pair = potential_switched_coul_long();
    EXPECT_THROW(pair.set_potential_switch(-1.0), std::invalid_argument);
    EXPECT_THROW(pair.set_potential_switch(std::nan("")), std::invalid_argument);
    auto past = potential_switched_coul_long();
    past.set_potential_switch(3);
    EXPECT_THROW(coul_long(pot_test::typed_dimer(0, 0, 2.5), std::move(past)), std::invalid_argument);
    auto both = potential_switched_coul_long();
    both.set_force_switch(2);
    EXPECT_THROW(coul_long(pot_test::typed_dimer(0, 0, 2.5), std::move(both)), std::invalid_argument);
    auto tail = potential_switched_coul_long();
    tail.set_tail_correction(true);
    EXPECT_THROW(coul_long(pot_test::typed_dimer(0, 0, 2.5), std::move(tail)), std::invalid_argument);
}

// ── Special weights ───────────────────────────────────────────────────────

TEST(PairLJCutCoulLong, SetSpecialBondsScalesLJAndR4)
{
    const double r = 5.0;
    auto make = [] {
        auto with_r4 = cpu::PairLJCutCoulLong{diagonal_rows(), kAlpha, kCutoff};
        with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
        return with_r4;
    };
    auto scaled = make();
    scaled.set_special_bonds(1, 1, 1, 1, 1, 1);
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 1, r, true), std::move(scaled)),
                          lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r),
                          lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r), r);
    auto scaled2 = make();
    scaled2.set_special_bonds(0, 1, 1, 1, 1, 1);
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 1, r, true), std::move(scaled2)), 0.0, 0.0, r);
    // Partial weight: factor_lj * (LJ - offset + r4).
    auto scaled3 = make();
    scaled3.set_special_bonds(0.5, 1, 1, 1, 1, 1);
    pot_test::expect_pair(coul_long(pot_test::typed_dimer(0, 1, r, true), std::move(scaled3)),
                          0.5 * (lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r)),
                          0.5 * (lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r)), r);
}

TEST(PairLJCutCoulLong, SetSpecialBondsCoulombWeightRemovesPlainShare)
{
    // E(c12 = 1) − E(c12 = 0) of a bonded pair is the plain q_i q_j / r
    // (reciprocal part identical in both runs).
    const double r = 3.0;
    const double q = 0.5;
    auto make = [](double c12) {
        auto scaled = cpu::PairLJCutCoulLong{{{0, 0, 0.0, 1.0}}, kAlpha, kCutoff};
        scaled.set_special_bonds(1, 1, 1, c12, 1, 1);
        return scaled;
    };
    const pot_test::TypedResult on = coul_long(pot_test::typed_dimer(0, 0, r, true, q, -q), make(1.0));
    const pot_test::TypedResult off = coul_long(pot_test::typed_dimer(0, 0, r, true, q, -q), make(0.0));
    const double qq = units::UnitSystem::lj().coulomb_constant() * q * -q;
    EXPECT_NEAR(on.energy - off.energy, qq / r, 1e-10);
    // d/dr of qq/r along x on atom 1: F = qq / r^2.
    EXPECT_NEAR(on.fx[1] - off.fx[1], qq / (r * r), 1e-10);
}

// ── Tail correction ───────────────────────────────────────────────────────

TEST(PairLJCutCoulLong, SetTailCorrectionAddsTypedTailIntegral)
{
    pot_test::expect_typed_tail_is_integral_beyond_each_pair_cutoff(typed_coul_long, WithEwald{});
}
