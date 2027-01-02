/// @file tests/cuda/potentials/test_pair_lj_cut_coul_long.cu
/// @brief Unit tests of `cuda::PairLJCutCoulLong`
///        (cuda/potentials/pair_lj_cut_coul_long.cuh): typed LJ with LAMMPS
///        init_one per-pair cutoffs on a dimer against closed forms, the
///        typed / per-atom tile selection, the energy shift, the r⁻⁴
///        attraction, the LJ and Coulomb special-bond weights, the tail
///        correction, `set_type_coeff`, the cutoffs it reports, and the pair
///        energy term against the same-settings CPU run under PPPM, and one
///        MD step on a charged LJ lattice (with Ewald or PME) against the CPU
///        style in every units style. The analytic references live in
///        `core/typed_lj_cases.h`.
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "core/typed_lj_cases.h"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/potentials/pair_energy_term_helpers.h"
#include "cuda/potentials/typed_lj_helpers.h"
#include "cuda/precision_helpers.h"
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cuda/longrange/pme.cuh"
#endif

using namespace ATV;
using namespace typed_lj_cases;
using namespace atv_test::potentials;

// ── Construction and cutoffs ───────────────────────────────────────────────

TEST(PairLJCutCoulLong, PairCutoffReportsLargestPairCutoff)
{
    cuda::PairLJCutCoulLong pair{{{0, 0, kEps0, kSig0, kCut0}}, kTypedAlpha, kCutoff};
    EXPECT_NEAR(pair.pair_cutoff(), kCutoff, kTypedTol);
    cuda::PairLJCutCoulLong wide{diagonal_rows(), kTypedAlpha, kCutoff};
    EXPECT_NEAR(wide.pair_cutoff(), kCut1, kTypedTol);
}

TEST(PairLJCutCoulLong, LongRangeContractKeepsTheCoulombCutoff)
{
    cuda::PairLJCutCoulLong pair{{{0, 0, kEps0, kSig0, kCut0}}, kTypedAlpha, kCutoff};
    EXPECT_NEAR(static_cast<double>(pair.long_range_contract().real_cutoff), kCutoff, kTypedTol);
    cuda::PairLJCutCoulLong wide{diagonal_rows(), kTypedAlpha, kCutoff};
    EXPECT_NEAR(static_cast<double>(wide.long_range_contract().real_cutoff), kCutoff, kTypedTol);
}

// A per-type table needs the force-field type column; a Frame that left it
// out (species only) is refused with the how-to, never read as zeros.
TEST(PairLJCutCoulLong, BuildRejectsTypedTableWithoutTypeColumn)
{
    cpu::Frame f = dimer(0, 1, 7.0);
    f.block("atoms").erase(kAtom_type.key);
    try
    {
        (void)coul_long(f, {diagonal_rows(), kTypedAlpha, kCutoff});
        FAIL() << "cuda::PairLJCutCoulLong ran without types";
    }
    catch (const std::exception& e)
    {
        EXPECT_NE(std::string(e.what()).find("type_id"), std::string::npos) << e.what();
    }
}

TEST(PairLJCutCoulLong, LaunchMatchesMixedPairInsideMixedCutoffOnTypedTile)
{
    const double r = 7.0;
    const TypedResult got = coul_long(dimer(0, 1, r), {diagonal_rows(), kTypedAlpha, kCutoff});
    EXPECT_TRUE(got.typed);
    expect_pair(got, lj_shifted(kEps01, kSig01, kCut01, r), lj_force(kEps01, kSig01, kCut01, r), r);
}

TEST(PairLJCutCoulLong, LaunchDropsMixedPairBeyondMixedCutoff)
{
    expect_pair(coul_long(dimer(0, 1, 8.5), {diagonal_rows(), kTypedAlpha, kCutoff}), 0.0, 0.0, 8.5);
}

TEST(PairLJCutCoulLong, LaunchUsesDiagonalCutoffBeyondCoulombCutoff)
{
    const double r = 9.5;
    expect_pair(coul_long(dimer(1, 1, r), {diagonal_rows(), kTypedAlpha, kCutoff}), lj_shifted(kEps1, kSig1, kCut1, r),
                lj_force(kEps1, kSig1, kCut1, r), r);
}

TEST(PairLJCutCoulLong, ConstructorCrossRowOverridesMixedPair)
{
    auto rows = diagonal_rows();
    rows.push_back({0, 1, 0.3, 3.2, 7.5});
    const double r = 7.2;
    expect_pair(coul_long(dimer(0, 1, r), {rows, kTypedAlpha, kCutoff}), lj_shifted(0.3, 3.2, 7.5, r),
                lj_force(0.3, 3.2, 7.5, r), r);
}

TEST(PairLJCutCoulLong, ConstructorLorentzBerthelotTableShiftsAtGlobalCutoff)
{
    // Pure LB diagonals at the global cutoff select the per-atom fast tile.
    const double r = 5.0;
    const TypedResult got =
        coul_long(dimer(0, 1, r), {{{0, 0, kEps0, kSig0}, {1, 1, kEps1, kSig1}}, kTypedAlpha, kCutoff});
    EXPECT_FALSE(got.typed);
    expect_pair(got, lj_shifted(kEps01, kSig01, kCutoff, r), lj_force(kEps01, kSig01, kCutoff, r), r);
}

TEST(PairLJCutCoulLong, ConstructorZeroEpsilonRowCutoffExtendsNeitherCoulombNorLJ)
{
    // An epsilon = 0 row with a cutoff beyond the Coulomb one raises the
    // reported (neighbor) cutoff but must not move the Coulomb cutoff or an
    // interacting LJ pair's cutoff: the table is still Lorentz-Berthelot at
    // the global cutoff (the CUDA per-atom tile path).
    const double r = 9.5;
    const double q = 0.5;
    const std::vector<LJTypeCoeff> wide = {{0, 0, 0.0, 1.0, 10.0}, {1, 1, kEps0, kSig0}};
    const std::vector<LJTypeCoeff> plain = {{0, 0, 0.0, 1.0}, {1, 1, kEps0, kSig0}};
    cuda::PairLJCutCoulLong probe{wide, kTypedAlpha, kCutoff};
    EXPECT_NEAR(static_cast<double>(probe.pair_cutoff()), 10.0, kTypedTol);
    // Charged type-0 pair beyond the Coulomb cutoff: k-space only, as with
    // the plain row.
    const TypedResult a = coul_long(dimer(0, 0, r, false, q, -q), {wide, kTypedAlpha, kCutoff});
    const TypedResult b = coul_long(dimer(0, 0, r, false, q, -q), {plain, kTypedAlpha, kCutoff});
    ASSERT_NE(b.energy, 0.0);
    EXPECT_FALSE(a.typed); // the per-atom Lorentz-Berthelot tile ran
    EXPECT_NEAR(a.energy, b.energy, kTypedTol);
    EXPECT_NEAR(a.fx1, b.fx1, kTypedTol);
    EXPECT_NEAR(a.wxx, b.wxx, kTypedTol);
    // Interacting LJ pair (1, 1) beyond its cutoff (the global one): zero.
    expect_pair(coul_long(dimer(1, 1, r), {wide, kTypedAlpha, kCutoff}), 0.0, 0.0, r);
}

TEST(PairLJCutCoulLong, LaunchAddsNothingForBondedPairBeyondCutoffs)
{
    // LAMMPS lj/cut/coul/long: an excluded (Amber 1-2) pair beyond the LJ
    // and Coulomb cutoffs gets no LJ and no -(1 - factor_coul) qq/r term, so
    // the bonded (exception-pass) and unbonded runs agree (k-space only).
    const double r = 9.5;
    const double q = 0.5;
    auto run = [&](bool bonded) {
        return coul_long(dimer(0, 0, r, bonded, q, -q), {diagonal_rows(), kTypedAlpha, kCutoff});
    };
    const TypedResult bonded = run(true);
    const TypedResult free = run(false);
    ASSERT_NE(free.energy, 0.0);
    EXPECT_NEAR(bonded.energy, free.energy, kTypedTol);
    EXPECT_NEAR(bonded.fx1, free.fx1, kTypedTol);
    EXPECT_NEAR(bonded.fx0, free.fx0, kTypedTol);
    EXPECT_NEAR(bonded.wxx, free.wxx, kTypedTol);
}

TEST(PairLJCutCoulLong, SetEnergyShiftOffGivesUnshiftedLJ)
{
    const double r = 7.0;
    auto shifted = cuda::PairLJCutCoulLong{diagonal_rows(), kTypedAlpha, kCutoff};
    shifted.set_energy_shift(false);
    expect_pair(coul_long(dimer(0, 1, r), std::move(shifted)), lj(kEps01, kSig01, r),
                lj_force(kEps01, kSig01, kCut01, r), r);
}

// ── set_r4_attraction / set_special_bonds ─────────────────────────────────

TEST(PairLJCutCoulLong, SetR4AttractionAddsToLJ)
{
    const double r = 5.0;
    auto with_r4 = cuda::PairLJCutCoulLong{diagonal_rows(), kTypedAlpha, kCutoff};
    with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
    expect_pair(coul_long(dimer(0, 1, r), std::move(with_r4)),
                lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r),
                lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r), r);
}

TEST(PairLJCutCoulLong, SetR4AttractionIsContinuousAtR4Cutoff)
{
    auto make = [] {
        auto with_r4 = cuda::PairLJCutCoulLong{{{0, 0, 0.0, 1.0}, {1, 1, 0.0, 1.0}}, kTypedAlpha, kCutoff};
        with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
        return with_r4;
    };
    const double r = 4.0;
    expect_pair(coul_long(dimer(0, 1, r), make()), r4(kS, kSigR4, kCutR4, r), r4_force(kS, kSigR4, kCutR4, r), r);
    const TypedResult in = coul_long(dimer(0, 1, kCutR4 - 1e-4), make());
    EXPECT_LT(std::fabs(in.energy), 1e-9);
    EXPECT_LT(std::fabs(in.fx1), 1e-6);
    expect_pair(coul_long(dimer(0, 1, kCutR4 + 1e-3), make()), 0.0, 0.0, kCutR4 + 1e-3);
}

TEST(PairLJCutCoulLong, SetSpecialBondsScalesLJAndR4ByLJWeight)
{
    const double r = 5.0;
    auto make = [] {
        auto with_r4 = cuda::PairLJCutCoulLong{diagonal_rows(), kTypedAlpha, kCutoff};
        with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
        return with_r4;
    };
    auto scaled2 = make();
    scaled2.set_special_bonds(1, 1, 1, 1, 1, 1);
    expect_pair(coul_long(dimer(0, 1, r, true), std::move(scaled2)),
                lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r),
                lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r), r);
    // 1-2 LJ weight 0: an exception pass pair with LJ and r^-4 scaled away.
    auto scaled3 = make();
    scaled3.set_special_bonds(0, 1, 1, 1, 1, 1);
    expect_pair(coul_long(dimer(0, 1, r, true), std::move(scaled3)), 0.0, 0.0, r);
    // Partial weight: exception pass applies factor_lj * (LJ - offset + r4).
    auto scaled4 = make();
    scaled4.set_special_bonds(0.5, 1, 1, 1, 1, 1);
    expect_pair(coul_long(dimer(0, 1, r, true), std::move(scaled4)),
                0.5 * (lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r)),
                0.5 * (lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r)), r);
}

TEST(PairLJCutCoulLong, SetSpecialBondsCoulombWeightRemovesPlainCoulombShare)
{
    const double r = 3.0;
    const double q = 0.5;
    auto make = [](double c12) {
        auto scaled = cuda::PairLJCutCoulLong{{{0, 0, 0.0, 1.0}}, kTypedAlpha, kCutoff};
        scaled.set_special_bonds(1, 1, 1, c12, 1, 1);
        return scaled;
    };
    const TypedResult on = coul_long(dimer(0, 0, r, true, q, -q), make(1.0));
    const TypedResult off = coul_long(dimer(0, 0, r, true, q, -q), make(0.0));
    const double qq = units::UnitSystem::lj().coulomb_constant() * q * -q;
    // The reciprocal, pair products and subtraction each round at the Coulomb
    // scale.
    EXPECT_NEAR(on.energy - off.energy, qq / r, atv_test::tolerance<cuda::force_t>(1e-10, 8 * std::abs(qq / r)));
    EXPECT_NEAR(on.fx1 - off.fx1, qq / (r * r), atv_test::tolerance<cuda::force_t>(1e-10, 8 * std::abs(qq / (r * r))));
}

// ── set_type_coeff / set_tail_correction ──────────────────────────────────

TEST(PairLJCutCoulLong, SetTypeCoeffOverridesRowAndExtendsCutoff)
{
    const double r = 7.2;
    cuda::PairLJCutCoulLong pair{diagonal_rows(), kTypedAlpha, kCutoff};
    pair.set_type_coeff({0, 1, 0.3, 3.2, 7.5});
    expect_pair(coul_long(dimer(0, 1, r), std::move(pair)), lj_shifted(0.3, 3.2, 7.5, r), lj_force(0.3, 3.2, 7.5, r),
                r);
    cuda::PairLJCutCoulLong wide{diagonal_rows(), kTypedAlpha, kCutoff};
    wide.set_type_coeff({2, 2, 0.01, 3.0, 12.0});
    EXPECT_NEAR(wide.pair_cutoff(), 12.0, kTypedTol);
    EXPECT_NEAR(wide.long_range_contract().real_cutoff, kCutoff, kTypedTol);
}

TEST(PairLJCutCoulLong, SetTypeCoeffRejectsNegativeEpsilon)
{
    cuda::PairLJCutCoulLong wide{diagonal_rows(), kTypedAlpha, kCutoff};
    EXPECT_THROW(wide.set_type_coeff({0, 0, -1.0, 3.0}), std::invalid_argument);
}

TEST(PairLJCutCoulLong, SetTailCorrectionAddsTypedTailBeyondEachPairCutoff)
{
    const double v = 40.0 * 40.0 * 40.0;
    auto with_tail = cuda::PairLJCutCoulLong{diagonal_rows(), kTypedAlpha, kCutoff};
    with_tail.set_tail_correction(true);
    expect_tail(evaluate_full(far_triplet(), std::move(with_tail)), triplet_tail_energy() / v,
                triplet_tail_virial() / v);
}

TEST(PairLJCutCoulLong, SetForceSwitchRejectsInvalidRadiusAndTail)
{
    cuda::PairLJCutCoulLong pair{diagonal_rows(), kTypedAlpha, kCutoff};
    EXPECT_THROW(pair.set_force_switch(-1), std::invalid_argument);
    auto switched = std::move(pair);
    switched.set_force_switch(kCut0);
    EXPECT_THROW(coul_long(dimer(0, 1, 7), std::move(switched)), std::invalid_argument);
    auto with_tail = cuda::PairLJCutCoulLong(diagonal_rows(), kTypedAlpha, kCutoff);
    with_tail.set_force_switch(1);
    with_tail.set_tail_correction(true);
    EXPECT_THROW(coul_long(dimer(0, 1, 7), std::move(with_tail)), std::invalid_argument);
}

TEST(PairLJCutCoulLong, SetForceSwitchMatchesCpuAndPreservesUnitWeightBonds)
{
    const std::vector<LJTypeCoeff> rows{{0, 0, 1, 2, 3}};
    for (bool bonded : {false, true})
    {
        auto switched = cpu::PairLJCutCoulLong(rows, kAlpha, kCut);
        switched.set_special_bonds(1, 1, 1, 1, 1, 1);
        switched.set_force_switch(2);
        const auto c = run_cpu(dimer(0, 0, 2.5, bonded), std::move(switched), cpu::KSpaceEwald(kAlpha, 1e-6));
        auto switched2 = cuda::PairLJCutCoulLong(rows, kAlpha, kCut);
        switched2.set_special_bonds(1, 1, 1, 1, 1, 1);
        switched2.set_force_switch(2);
        const auto g = run_cuda(dimer(0, 0, 2.5, bonded), std::move(switched2), cuda::KSpaceEwald(kAlpha, 1e-6));
        expect_pair({g.meta.get(kEnergy), g.span(kAtom_fx)[0], g.span(kAtom_fx)[1], g.meta.get(kStress)[0]},
                    c.meta.get(kEnergy), c.span(kAtom_fx)[1], 2.5);
    }
}

TEST(PairLJCutCoulLong, SetForceSwitchPreservesScreenedUnitWeightEnergy)
{
    // The reciprocal energy would hide erfc(6) in the total. Leave it out
    // and place the charged pair beyond the LJ cutoff but inside kCut.
    struct ZeroReciprocal final : cuda::KSpace
    {
        [[nodiscard]] std::string name() const override { return "zero-reciprocal"; }
        [[nodiscard]] cuda::LongRangeContract long_range_contract() const override
        {
            return {cuda::LongRangeRole::ReciprocalSpace, 1.5};
        }
        void compute(const cuda::LaunchContext& /*ctx*/) override {}
    };
    auto energy = [](bool bonded) {
        auto switched = cuda::PairLJCutCoulLong({{0, 0, 1, 1, 3}}, 1.5, kCut);
        switched.set_special_bonds(1, 1, 1, 1, 1, 1);
        switched.set_force_switch(2);
        const auto f = run_cuda(dimer(0, 0, 4, bonded, 1, -1), std::move(switched), ZeroReciprocal{});
        return f.meta.get(kEnergy);
    };
    const double ordinary = energy(false);
    ASSERT_LT(ordinary, 0);
    EXPECT_NEAR(energy(true) / ordinary, 1, atv_test::tolerance<cuda::force_t>(1e-12, 8));
    if constexpr (std::is_same_v<cuda::force_t, double>)
        EXPECT_NEAR(ordinary / (-std::erfc(6.) / 4), 1, 1e-12);
}

TEST(PairLJCutCoulLong, SetForceSwitchSeparatesTypedChainTiersFromOrdinaryPair)
{
    // Only the end-to-end pair uses the switched cross row. The 1-4
    // separation also tests both sides of the type-dependent cutoff.
    const std::vector<LJTypeCoeff> rows{{0, 0, 1, 1, 3}, {1, 1, 2, 1, 3}, {0, 1, 4, 0.875, 5}};
    auto chain = [] { return line({0, 1, 0, 1, 1}, {4, 5, 6, 7, 8}, true); };
    auto switched2 = cpu::PairLJCutCoulLong(rows, kAlpha, 3);
    switched2.set_special_bonds(0.25, 0.5, 0.75, 1, 1, 1);
    switched2.set_force_switch(2);
    const auto c = run_cpu(chain(), std::move(switched2), cpu::KSpaceEwald(kAlpha, 1e-6));
    auto switched3 = cuda::PairLJCutCoulLong(rows, kAlpha, 3);
    switched3.set_special_bonds(0.25, 0.5, 0.75, 1, 1, 1);
    switched3.set_force_switch(2);
    const auto g = run_cuda(chain(), std::move(switched3), cuda::KSpaceEwald(kAlpha, 1e-6));
    EXPECT_NEAR(g.meta.get(kEnergy), c.meta.get(kEnergy), pair_tolerance(c.meta.get(kEnergy)));
    for (int i = 0; i < 5; ++i)
    {
        EXPECT_EQ(g.span(kAtom_tag)[i], c.span(kAtom_tag)[i]);
        EXPECT_NEAR(g.span(kAtom_fx)[i], c.span(kAtom_fx)[i], pair_tolerance(c.span(kAtom_fx)[i]));
    }
    EXPECT_NEAR(g.meta.get(kStress)[0], c.meta.get(kStress)[0], pair_tolerance(c.meta.get(kStress)[0]));
}

TEST(PairLJCutCoulLong, SetPotentialSwitchMatchesCpuOnOrdinaryAndListedPairs)
{
    const std::vector<LJTypeCoeff> rows{{0, 0, 1, 1, 3}, {1, 1, 2, 1, 3}, {0, 1, 4, 0.875, 5}};
    for (bool bonded : {false, true})
    {
        for (double r : {1.5, 2.5, 4.0})
        {
            auto on_cpu = cpu::PairLJCutCoulLong(rows, kAlpha, kCut);
            on_cpu.set_special_bonds(1, 1, 1, 1, 1, 1);
            on_cpu.set_potential_switch(2);
            const auto c = run_cpu(dimer(0, 1, r, bonded), std::move(on_cpu), cpu::KSpaceEwald(kAlpha, 1e-6));
            auto on_cuda = cuda::PairLJCutCoulLong(rows, kAlpha, kCut);
            on_cuda.set_special_bonds(1, 1, 1, 1, 1, 1);
            on_cuda.set_potential_switch(2);
            const auto g = run_cuda(dimer(0, 1, r, bonded), std::move(on_cuda), cuda::KSpaceEwald(kAlpha, 1e-6));
            expect_pair({g.meta.get(kEnergy), g.span(kAtom_fx)[0], g.span(kAtom_fx)[1], g.meta.get(kStress)[0]},
                        c.meta.get(kEnergy), c.span(kAtom_fx)[1], r);
        }
    }
}

TEST(PairLJCutCoulLong, SetPotentialSwitchRejectsBadRadiusTailAndForceSwitch)
{
    cuda::PairLJCutCoulLong pair{diagonal_rows(), kTypedAlpha, kCutoff};
    EXPECT_THROW(pair.set_potential_switch(-1), std::invalid_argument);
    pair.set_potential_switch(1);
    pair.set_force_switch(1);
    EXPECT_THROW(coul_long(dimer(0, 1, 7), std::move(pair)), std::invalid_argument);
    cuda::PairLJCutCoulLong with_tail{diagonal_rows(), kTypedAlpha, kCutoff};
    with_tail.set_potential_switch(1);
    with_tail.set_tail_correction(true);
    EXPECT_THROW(coul_long(dimer(0, 1, 7), std::move(with_tail)), std::invalid_argument);
}

#ifdef ATV_HAS_KSPACE
// The fused LJ + real-space Coulomb style with a tail, under PPPM.
TEST(PairLJCutCoulLong, LaunchReportsEnergyAndTailInPairTermLikeCpuUnderPppm)
{
    auto with_tail = cpu::PairLJCutCoulLong(lj_rows(), kAlpha, kCut);
    with_tail.set_tail_correction(true);
    const cpu::Frame c = run_cpu(lattice_frame(), std::move(with_tail), cpu::KSpacePPPM(kAlpha, 0.5, 5));
    auto with_tail2 = cuda::PairLJCutCoulLong(lj_rows(), kAlpha, kCut);
    with_tail2.set_tail_correction(true);
    const cpu::Frame g = run_cuda(lattice_frame(), std::move(with_tail2), cuda::KSpacePPPM(kAlpha, 0.5, 5));
    expect_only_term(g, c, kEnergyPair, kMeshParity);
}
#endif

// ── One MD step against the CPU style ──────────────────────────────────────

TEST(PairLJCutCoulLong, LaunchWithEwaldMatchesCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("LJCutCoulLongEwald");
}

#ifdef ATV_HAS_KSPACE
TEST(PairLJCutCoulLong, LaunchWithPmeMatchesCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("LJCutCoulLongPME");
}
#endif
