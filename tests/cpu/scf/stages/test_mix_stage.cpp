/// @file tests/cpu/scf/stages/test_mix_stage.cpp
/// @brief Unit tests of `cpu::scf::MixStage` (cpu/scf/stages/mix_stage.h):
///        DIIS error + extrapolation (bit-identical to `DIISMixer::error` +
///        `DIISMixer`), level shift above / at the threshold, and reset() of
///        the internal DIIS history, and the SOSCF activation latch (skips
///        extrapolation and level shift once active). Fixed synthetic 2×2
///        single steps.

#ifdef ATV_HAS_HF

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/linalg/pulay.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/scf/internal/level_shift.h"
#include "atomiverse/cpu/scf/internal/scf_types.h"

#include "atomiverse/cpu/scf/stages/mix_stage.h"

#include "../../linalg/internal/cdiis_threads.h"
#include "cpu/driver/driver_test_helpers.h"
#include "cpu/scf/stages/scf_stage_test_helpers.h"

using namespace ATV;
using atv_test::scf::at_stage;
using atv_test::scf::MatBitEqual;
using atv_test::scf::sample_S;
using atv_test::scf::sample_X;
using atv_test::scf::ScalarBitEqual;
using atv_test::scf::sym2;
using atv_test::scf::VecBitEqual;
using cpu::linalg::diis_error;
using cpu::linalg::internal::DIISMixer;
using cpu::scf::RealMatrix;
using cpu::scf::RealVector;
using cpu::scf::internal::apply_level_shift;

// Structural contract of the stage under test.
static_assert(std::is_base_of_v<cpu::Component, cpu::scf::MixStage>, "MixStage is a Component");

namespace
{

// SOSCF wiring stand-in: the latch stays false (soscf disabled), keeping every
// path bit-identical to the plain DIIS mixer.
bool soscf_latch = false;

/// @brief H2 at 0.74 Å along z (Z = 1, box 20 Å).
cpu::Frame make_h2_frame()
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = 0.74;
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_mass)[0] = 1.008;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

double max_abs(const RealMatrix& M)
{
    double m = 0.0;
    for (std::size_t i = 0; i < M.shape()[0]; ++i)
    {
        for (std::size_t j = 0; j < M.shape()[1]; ++j)
            m = std::max(m, std::abs(M(i, j)));
    }
    return m;
}

} // namespace

TEST(MixStage, LaunchReproducesDiisErrorAndExtrapolationRestricted)
{
    const cdiis_test::Threads threads;
    RealMatrix S = sample_S();
    RealMatrix X = sample_X();
    RealMatrix P = sym2(1.0, 0.3, 0.8);

    // A sequence of distinct Fock matrices — one "built" F per iteration.
    RealMatrix F_seq[4] = {sym2(-0.7, 0.1, -0.3), sym2(-1.0, 0.4, -0.6), sym2(-1.1, 0.35, -0.55),
                           sym2(-1.15, 0.33, -0.52)};

    // Cover immediate activation and a delayed history that must evict
    // the first stored pair on cycle 3.
    for (auto [start, depth] : {std::pair{0, 6}, std::pair{1, 2}})
    {
        int iter = 0;
        double e_tot = 0.0;
        RealMatrix F_a;
        RealMatrix F_b;
        RealMatrix err_a;
        RealMatrix err_b;
        cpu::scf::MixStage mix(/*restricted=*/true, /*use_diis=*/true, start, depth,
                               /*level_shift=*/0.0, cpu::scf::MixerKind::CDIIS,
                               /*mixer_switch_tol=*/1e-2, /*soscf=*/false,
                               /*soscf_start=*/0.25, S, X, P, P, iter, e_tot, F_a, F_b, err_a, err_b, soscf_latch);
        cpu::Context rt;
        cpu::Frame fr = atv_test::make_trivial_frame();
        cpu::BuildContext bc{rt, fr};
        mix.build(bc);

        DIISMixer oracle_diis(depth, 0, 0);
        for (iter = 0; iter < 4; ++iter)
        {
            F_a = F_seq[iter]; // fresh Fock into the wired in/out reference
            F_b = F_seq[iter];
            auto lc = at_stage(rt, fr, scf::Phase::mix, iter);
            mix.launch(lc);

            RealMatrix err_ref = DIISMixer::error(F_seq[iter], P, S, &X);
            RealMatrix F_ref = iter < start ? F_seq[iter] : oracle_diis.step(F_seq[iter], err_ref);

            EXPECT_TRUE(MatBitEqual(err_a, err_ref)) << "iter " << iter;
            EXPECT_TRUE(MatBitEqual(F_a, F_ref)) << "iter " << iter;
            EXPECT_TRUE(MatBitEqual(F_b, F_ref)) << "restricted β mirrors α, iter " << iter;
        }
    }
}

TEST(MixStage, LaunchReproducesDiisErrorAndExtrapolationUnrestricted)
{
    const cdiis_test::Threads threads;
    RealMatrix S = sample_S();
    RealMatrix X = sample_X();
    RealMatrix Pa = sym2(0.9, 0.2, 0.7);
    RealMatrix Pb = sym2(0.6, 0.1, 0.5);
    RealMatrix Fa_seq[2] = {sym2(-1.0, 0.4, -0.6), sym2(-1.05, 0.38, -0.58)};
    RealMatrix Fb_seq[2] = {sym2(-0.8, 0.2, -0.5), sym2(-0.82, 0.19, -0.49)};

    int iter = 0;
    double e_tot = 0.0;
    RealMatrix F_a;
    RealMatrix F_b;
    RealMatrix err_a;
    RealMatrix err_b;
    cpu::scf::MixStage mix(/*restricted=*/false, /*use_diis=*/true,
                           /*diis_start_iter=*/0, /*diis_max_vectors=*/6,
                           /*level_shift=*/0.0, cpu::scf::MixerKind::CDIIS,
                           /*mixer_switch_tol=*/1e-2, /*soscf=*/false,
                           /*soscf_start=*/0.25, S, X, Pa, Pb, iter, e_tot, F_a, F_b, err_a, err_b, soscf_latch);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    mix.build(bc);

    DIISMixer oracle_diis(6, 0, 0);
    for (iter = 0; iter < 2; ++iter)
    {
        F_a = Fa_seq[iter];
        F_b = Fb_seq[iter];
        auto lc = at_stage(rt, fr, scf::Phase::mix, iter);
        mix.launch(lc);

        RealMatrix ea_ref = DIISMixer::error(Fa_seq[iter], Pa, S, &X);
        RealMatrix eb_ref = DIISMixer::error(Fb_seq[iter], Pb, S, &X);
        auto [Fa_ref, Fb_ref] = oracle_diis.step(Fa_seq[iter], ea_ref, Fb_seq[iter], eb_ref);

        EXPECT_TRUE(MatBitEqual(err_a, ea_ref)) << "iter " << iter;
        EXPECT_TRUE(MatBitEqual(err_b, eb_ref)) << "iter " << iter;
        EXPECT_TRUE(MatBitEqual(F_a, Fa_ref)) << "iter " << iter;
        EXPECT_TRUE(MatBitEqual(F_b, Fb_ref)) << "iter " << iter;
    }
}

TEST(MixStage, LaunchMatchesRestrictedPyScfCoreGuessUpdate)
{
    // HeH+ at 0.8 Angstrom, STO-3G. See rhf_level_shift_pyscf.jsonl.
    const cdiis_test::Threads threads;
    auto S = sym2(1.0000000000000002, 0.5190687731963756, 1.0000000000000002);
    auto X = sym2(1., 0., 1.); // Compare the error directly in AO space.
    auto P = sym2(1.917392889031248, 0.07662289590580397, 0.003062005815593692);
    auto F = sym2(-1.5327654185045683, -0.963811991789701, -0.7617651454320478);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    int iter = 0;
    double energy = 0.;
    for (const auto& [lambda, expected] :
         {std::pair{0., F}, std::pair{0.5, sym2(-1.5322061679379433, -0.9778065432479488, -0.4115688609662003)},
          std::pair{2., sym2(-1.5305284162380683, -1.019790197622692, 0.639019992431342)}})
    {
        RealMatrix a = F;
        RealMatrix b = F;
        RealMatrix err;
        RealMatrix unused;
        cpu::scf::MixStage mix(true, true, 1, 8, lambda, cpu::scf::MixerKind::CDIIS, 1e-2, false, 0.25, S, X, P, P,
                               iter, energy, a, b, err, unused, soscf_latch);
        mix.build(bc);
        auto lc = at_stage(rt, fr, scf::Phase::mix, iter);
        mix.launch(lc);
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                EXPECT_NEAR(a(i, j), expected(i, j), 1e-10);
                EXPECT_NEAR(b(i, j), expected(i, j), 1e-10);
                EXPECT_NEAR(err(i, j), (j - i) * 0.2616912987157092, 1e-10);
            }
        }
    }
}

TEST(MixStage, LaunchAppliesLevelShiftAboveThreshold)
{
    const cdiis_test::Threads threads;
    RealMatrix S = sample_S();
    RealMatrix X = sample_X();
    RealMatrix P = sym2(1.0, 0.3, 0.8);
    RealMatrix F_in = sym2(-1.0, 0.4, -0.6);

    int iter = 0;
    double e_tot = 0.0;
    RealMatrix F_a = F_in;
    RealMatrix F_b = F_in;
    RealMatrix err_a;
    RealMatrix err_b;
    const double lambda = 0.5;
    cpu::scf::MixStage mix(/*restricted=*/true, /*use_diis=*/false,
                           /*diis_start_iter=*/0, /*diis_max_vectors=*/6,
                           /*level_shift=*/lambda, cpu::scf::MixerKind::CDIIS,
                           /*mixer_switch_tol=*/1e-2, /*soscf=*/false,
                           /*soscf_start=*/0.25, S, X, P, P, iter, e_tot, F_a, F_b, err_a, err_b, soscf_latch);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    mix.build(bc);
    auto lc = at_stage(rt, fr, scf::Phase::mix, iter);
    mix.launch(lc);

    // Oracle: no DIIS, then F' = F + λ(S − S·D_occ·S) with D_occ = 0.5·P.
    RealMatrix err_ref = DIISMixer::error(F_in, P, S, &X);
    RealMatrix D_occ = 0.5 * P;
    RealMatrix F_ref = apply_level_shift(F_in, S, D_occ, lambda);

    EXPECT_TRUE(MatBitEqual(err_a, err_ref));
    EXPECT_TRUE(MatBitEqual(F_a, F_ref));
    EXPECT_TRUE(MatBitEqual(F_b, F_ref)) << "restricted β mirrors α";
}

// Unrestricted shift gate is the source UHF joint 2*|lambda| threshold;
// occupied alpha stays fixed, empty beta has two virtuals, and the physical
// errors never see the shift.
TEST(MixStage, LaunchCoupledSpinShiftUsesJointThreshold)
{
    const cdiis_test::Threads threads;
    const RealMatrix S = {{1., 0.}, {0., 1.}};
    const RealMatrix X = S;
    const RealMatrix Pa = {{1., 0.}, {0., 0.}};
    const RealMatrix Pb = {{0., 0.}, {0., 0.}};
    const RealMatrix physical_a = {{-1., .4}, {.4, -.6}};
    const RealMatrix physical_b = {{-.8, .2}, {.2, -.5}};
    const RealMatrix error_a = {{0., -.4}, {.4, 0.}};
    for (double shift : {5e-5, 6e-5, -6e-5})
    {
        int iter = 0;
        double energy = 0.;
        bool active = false;
        RealMatrix a = physical_a;
        RealMatrix b = physical_b;
        RealMatrix ea;
        RealMatrix eb;
        cpu::scf::MixStage mix(false, false, 0, 2, shift, cpu::scf::MixerKind::CDIIS, 1e-2, false, .25, S, X, Pa, Pb,
                               iter, energy, a, b, ea, eb, active);
        cpu::Context rt;
        cpu::Frame fr = atv_test::make_trivial_frame();
        cpu::BuildContext bc{rt, fr};
        mix.build(bc);
        mix.launch(at_stage(rt, fr, scf::Phase::mix, iter));
        const double expected = std::abs(shift) > 5e-5 ? shift : 0.;
        EXPECT_NEAR(a(0, 0), -1., 1e-14);
        EXPECT_NEAR(a(1, 1), -.6 + expected, 1e-14);
        EXPECT_NEAR(b(0, 0), -.8 + expected, 1e-14);
        EXPECT_NEAR(b(1, 1), -.5 + expected, 1e-14);
        EXPECT_TRUE(MatBitEqual(ea, error_a));
        EXPECT_TRUE(MatBitEqual(eb, Pb));
        EXPECT_DOUBLE_EQ(a(0, 1), .4);
        EXPECT_DOUBLE_EQ(b(0, 1), .2);
    }
}

TEST(MixStage, LaunchSkipsLevelShiftAtOrBelowThreshold)
{
    const cdiis_test::Threads threads;
    RealMatrix S = sample_S();
    RealMatrix X = sample_X();
    RealMatrix P = sym2(1.0, 0.3, 0.8);
    RealMatrix F_in = sym2(-1.0, 0.4, -0.6);

    int iter = 0;
    double e_tot = 0.0;
    RealMatrix F_a = F_in;
    RealMatrix F_b = F_in;
    RealMatrix err_a;
    RealMatrix err_b;
    cpu::scf::MixStage mix(true, /*use_diis=*/false, 0, 6,
                           /*level_shift=*/1e-5, cpu::scf::MixerKind::CDIIS,
                           /*mixer_switch_tol=*/1e-2, /*soscf=*/false,
                           /*soscf_start=*/0.25, S, X, P, P, iter, e_tot, F_a, F_b, err_a, err_b, soscf_latch);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    mix.build(bc);
    auto lc = at_stage(rt, fr, scf::Phase::mix, iter);
    mix.launch(lc);

    // |λ| ≤ 1e-4 is a strict no-op (PySCF skip rule): F unchanged element-wise.
    EXPECT_TRUE(MatBitEqual(F_a, F_in));
}

TEST(MixStage, ResetClearsDiisHistory)
{
    const cdiis_test::Threads threads;
    RealMatrix S = sample_S();
    RealMatrix X = sample_X();
    RealMatrix P = sym2(1.0, 0.3, 0.8);
    RealMatrix F0 = sym2(-1.0, 0.4, -0.6);
    RealMatrix F1 = sym2(-1.1, 0.35, -0.55);
    RealMatrix F2 = sym2(-1.2, 0.30, -0.50);

    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();

    // Fresh mixer, single step on F0.
    int iterA = 0;
    double e_totA = 0.0;
    RealMatrix Fa_A = F0;
    RealMatrix Fb_A = F0;
    RealMatrix ea_A;
    RealMatrix eb_A;
    cpu::scf::MixStage fresh(true, true, 0, 6, 0.0, cpu::scf::MixerKind::CDIIS, 1e-2, false, 0.25, S, X, P, P, iterA,
                             e_totA, Fa_A, Fb_A, ea_A, eb_A, soscf_latch);
    cpu::BuildContext bcA{rt, fr};
    fresh.build(bcA);
    Fa_A = F0;
    auto lcA = at_stage(rt, fr, scf::Phase::mix, iterA);
    fresh.launch(lcA);
    RealMatrix fresh_out = Fa_A;

    // Grown mixer: two steps (history size 2), reset(), then the same F0 step.
    int iterB = 0;
    double e_totB = 0.0;
    RealMatrix Fa_B;
    RealMatrix Fb_B;
    RealMatrix ea_B;
    RealMatrix eb_B;
    cpu::scf::MixStage grown(true, true, 0, 6, 0.0, cpu::scf::MixerKind::CDIIS, 1e-2, false, 0.25, S, X, P, P, iterB,
                             e_totB, Fa_B, Fb_B, ea_B, eb_B, soscf_latch);
    cpu::BuildContext bcB{rt, fr};
    grown.build(bcB);
    for (iterB = 0; iterB < 2; ++iterB)
    {
        Fa_B = (iterB == 0) ? F1 : F2;
        auto lc = at_stage(rt, fr, scf::Phase::mix, iterB);
        grown.launch(lc);
    }
    grown.reset();
    iterB = 0;
    Fa_B = F0;
    auto lcB = at_stage(rt, fr, scf::Phase::mix, iterB);
    grown.launch(lcB);

    // After reset the grown mixer behaves as if it had no history at all.
    EXPECT_TRUE(MatBitEqual(Fa_B, fresh_out));
}

TEST(MixStage, LaunchActivatesSoscfAtFirstEligibleIterationWhenStartNonPositive)
{
    const cdiis_test::Threads threads;
    RealMatrix S = xt::eye<double>(2);
    RealMatrix X = xt::eye<double>(2);
    RealMatrix P = xt::eye<double>(2);
    RealMatrix F_in = xt::zeros<double>({2, 2});
    F_in(0, 0) = -1.0;
    F_in(0, 1) = 0.4;
    F_in(1, 0) = 0.4;
    F_in(1, 1) = -0.6;

    int iter = 0;
    double e_tot = 0.0;
    bool latch = false;
    RealMatrix F_a = F_in;
    RealMatrix F_b = F_in;
    RealMatrix err_a;
    RealMatrix err_b;
    cpu::scf::MixStage mix(/*restricted=*/true, /*use_diis=*/true,
                           /*diis_start_iter=*/0, /*diis_max_vectors=*/6,
                           /*level_shift=*/0.5, cpu::scf::MixerKind::CDIIS,
                           /*mixer_switch_tol=*/1e-2, /*soscf=*/true,
                           /*soscf_start=*/0.0, S, X, P, P, iter, e_tot, F_a, F_b, err_a, err_b, latch);
    cpu::Context rt;
    cpu::Frame fr = make_h2_frame();
    cpu::BuildContext bc{rt, fr};
    mix.build(bc);

    // Iteration 0 never activates: the Roothaan diagonalization must first
    // synchronize C with a density-only guess (MINAO divergence guard).
    cpu::LaunchContext lc0{rt, fr, slot_of(ATV::scf::Phase::mix), 0};
    mix.launch(lc0);
    EXPECT_FALSE(latch) << "iteration 0 must stay on the Roothaan path";

    iter = 1;
    F_a = F_in;
    F_b = F_in;
    cpu::LaunchContext lc1{rt, fr, slot_of(ATV::scf::Phase::mix), 1};
    mix.launch(lc1);
    EXPECT_TRUE(latch) << "soscf_start <= 0 must activate at the first eligible iteration";
    // Extrapolation AND level shift skipped: F bitwise unchanged.
    EXPECT_EQ(std::memcmp(F_a.data(), F_in.data(), F_in.size() * sizeof(double)), 0);
    // The DIIS error is still produced (the criterion reads it).
    EXPECT_EQ(err_a.shape()[0], 2u);
}

TEST(MixStage, LaunchLatchesSoscfOnlyBelowStartThreshold)
{
    const cdiis_test::Threads threads;
    RealMatrix S = xt::eye<double>(2);
    RealMatrix X = xt::eye<double>(2);
    // Non-commuting F, P ⇒ a large DIIS error above the threshold.
    RealMatrix P = xt::zeros<double>({2, 2});
    P(0, 0) = 2.0;
    RealMatrix F_big = xt::zeros<double>({2, 2});
    F_big(0, 0) = -1.0;
    F_big(0, 1) = 0.9;
    F_big(1, 0) = 0.9;
    F_big(1, 1) = -0.5;

    int iter = 1; // >= 1: past the guess-synchronization gate
    double e_tot = 0.0;
    bool latch = false;
    RealMatrix F_a = F_big;
    RealMatrix F_b = F_big;
    RealMatrix err_a;
    RealMatrix err_b;
    cpu::scf::MixStage mix(true, /*use_diis=*/false, 0, 6, 0.0, cpu::scf::MixerKind::CDIIS, 1e-2, /*soscf=*/true,
                           /*soscf_start=*/0.25, S, X, P, P, iter, e_tot, F_a, F_b, err_a, err_b, latch);
    cpu::Context rt;
    cpu::Frame fr = make_h2_frame();
    cpu::BuildContext bc{rt, fr};
    mix.build(bc);
    cpu::LaunchContext lc{rt, fr, slot_of(ATV::scf::Phase::mix), 1};
    mix.launch(lc);
    ASSERT_GT(max_abs(err_a), 0.25);
    EXPECT_FALSE(latch) << "error above soscf_start must not activate";

    // Commuting F, P ⇒ zero DIIS error ⇒ the latch fires.
    F_a = xt::eye<double>(2);
    F_b = F_a;
    mix.launch(lc);
    EXPECT_TRUE(latch);
}

#endif // ATV_HAS_HF
