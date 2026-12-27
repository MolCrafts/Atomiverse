/// @file tests/cpu/scf/stages/test_scf_converged.cpp
/// @brief Unit tests of `cpu::scf::ScfConverged`
///        (cpu/scf/stages/scf_converged.h): one Criterion whose launch()
///        measures ΔE and the DIIS error and whose verdict() judges them —
///        default binding, first-iteration and dual-criterion verdicts,
///        reset(), and bit parity with `internal::DualConvergenceCheck`.

#ifdef ATV_HAS_HF

#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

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

#include "atomiverse/cpu/scf/internal/dual_convergence_check.h"
#include "atomiverse/cpu/scf/internal/scf_types.h"

#include "atomiverse/cpu/scf/stages/scf_converged.h"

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
using cpu::scf::RealMatrix;
using cpu::scf::RealVector;
using cpu::scf::internal::DualConvergenceCheck;

// Structural contract of the stage under test.
static_assert(std::is_base_of_v<cpu::Criterion, cpu::scf::ScfConverged>,
              "ScfConverged is a Criterion (measure + judge in one component)");
static_assert(std::is_base_of_v<cpu::Component, cpu::scf::ScfConverged>,
              "Criterion is itself a Component kind");

namespace {

/// @brief A LoopState carrying sentinel metrics — ScfConverged must ignore it
///        (it judges its own members, never ConvergenceMetrics).
cpu::LoopState garbage_state(cpu::Frame& fr, cpu::Context& rt,
                             ConvergenceMetrics& metrics) {
    metrics.energy = 1e300; // sentinel: a metrics-reader would trip on this
    metrics.max_force = 1e300;
    return cpu::LoopState{/*iteration=*/7, fr, rt, metrics};
}

} // namespace

TEST(ScfConverged, DefaultBindingsDeclareCheckPhaseOnly) {
    double e_total = -1.0;
    RealMatrix err_a = xt::zeros<double>({2, 2});
    RealMatrix err_b = xt::zeros<double>({2, 2});

    cpu::scf::ScfConverged crit(/*tol_energy=*/1e-9, /*tol_grad=*/1e-4,
                                /*restricted=*/true, e_total, err_a, err_b);

    auto bindings = crit.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, slot_of(scf::Phase::check));
}

TEST(ScfConverged, VerdictContinuesOnFirstIteration) {
    double e_total = -1.0;
    RealMatrix err_a = xt::zeros<double>({2, 2}); // tiny error
    RealMatrix err_b = xt::zeros<double>({2, 2});

    cpu::scf::ScfConverged crit(/*tol_energy=*/1e-9, /*tol_grad=*/1e-4,
                                /*restricted=*/true, e_total, err_a, err_b);

    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    ConvergenceMetrics m;
    crit.reset();
    auto lc = at_stage(rt, fr, scf::Phase::check);
    crit.launch(lc); // measures: ΔE = +∞ on the first iteration

    EXPECT_TRUE(std::isinf(crit.delta_energy()));
    auto state = garbage_state(fr, rt, m);
    EXPECT_EQ(crit.verdict(state), Verdict::Continue)
        << "iter 0 has no prior energy ⇒ never converged, whatever the error";
}

TEST(ScfConverged, VerdictConvergesOnlyWhenBothCriteriaMet) {
    double e_total = -1.0;
    RealMatrix err_a = xt::ones<double>({2, 2}); // ‖err‖ = 2 (large)
    RealMatrix err_b = xt::zeros<double>({2, 2});

    cpu::scf::ScfConverged crit(1e-9, 1e-4, /*restricted=*/true, e_total, err_a,
                                err_b);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    ConvergenceMetrics m;
    crit.reset();

    auto lc = at_stage(rt, fr, scf::Phase::check);

    // Iter 0: prime prev_energy.
    crit.launch(lc);
    auto s0 = garbage_state(fr, rt, m);
    EXPECT_EQ(crit.verdict(s0), Verdict::Continue);

    // Iter 1: ΔE ≈ 0 < tol, but the error is large ⇒ Continue.
    e_total = -1.0;
    crit.launch(lc);
    auto s1 = garbage_state(fr, rt, m);
    EXPECT_EQ(crit.verdict(s1), Verdict::Continue);

    // Iter 2: ΔE ≈ 0 and the error collapses to 0 ⇒ Converged.
    err_a = xt::zeros<double>({2, 2});
    crit.launch(lc);
    auto s2 = garbage_state(fr, rt, m);
    EXPECT_EQ(crit.verdict(s2), Verdict::Converged);
}

TEST(ScfConverged, VerdictRejectsEqualityAndNonfiniteRestrictedMetrics) {
    double energy = -1.;
    RealMatrix error = {{0.}};
    RealMatrix density = {{0.}};
    cpu::scf::ScfConverged crit(0.5, 0.5, true, energy, error, error);
    cpu::Context rt;
    cpu::Frame frame = atv_test::make_trivial_frame();
    auto check = at_stage(rt, frame, scf::Phase::check);
    ConvergenceMetrics metrics;
    auto state = garbage_state(frame, rt, metrics);

    for (double limit : {0.5, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        for (double* metric : {&energy, &error(0, 0), &density(0, 0)}) {
            crit.reset(&density, 0.5);
            crit.launch(check);
            const double original = *metric;
            *metric -= limit;
            crit.launch(check);
            EXPECT_EQ(crit.verdict(state), Verdict::Continue);
            *metric = original;
        }
    }
}

TEST(ScfConverged, ResetEnablesDensityChangeForOneRun) {
    double energy = -1.;
    RealMatrix err = xt::zeros<double>({2, 2});
    RealMatrix density = err;
    cpu::scf::ScfConverged crit(1e-9, 1e-4, true, energy, err, err);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    ConvergenceMetrics metrics;
    auto state = garbage_state(fr, rt, metrics);
    auto lc = at_stage(rt, fr, scf::Phase::check);
    EXPECT_THROW(crit.reset(&density, -1.), std::invalid_argument);
    crit.reset(&density, 1e-5);
    crit.launch(lc);
    density(1, 0) = density(0, 1) = 8e-6;
    crit.launch(lc);
    EXPECT_EQ(crit.verdict(state), Verdict::Continue);
    crit.launch(lc);
    EXPECT_EQ(crit.verdict(state), Verdict::Converged);
    crit.reset();
    crit.launch(lc);
    density(0, 0) = 1.;
    crit.launch(lc);
    EXPECT_EQ(crit.verdict(state), Verdict::Converged);
}

TEST(ScfConverged, ResetClearsPrevEnergy) {
    double e_total = -1.0;
    RealMatrix err_a = xt::zeros<double>({2, 2});
    RealMatrix err_b = xt::zeros<double>({2, 2});
    cpu::scf::ScfConverged crit(1e-9, 1e-4, true, e_total, err_a, err_b);

    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    auto lc = at_stage(rt, fr, scf::Phase::check);

    crit.reset();
    crit.launch(lc); // primes prev_energy
    crit.reset();
    crit.launch(lc); // fresh again ⇒ ΔE = +∞
    EXPECT_TRUE(std::isinf(crit.delta_energy()));
}

TEST(ScfConverged, VerdictMatchesDualConvergenceCheckRestricted) {
    double e_total = 0.0;
    RealMatrix err_a = xt::zeros<double>({2, 2});
    RealMatrix err_b = xt::zeros<double>({2, 2});

    cpu::scf::ScfConverged crit(1e-9, 1e-4, /*restricted=*/true, e_total, err_a,
                                err_b);
    DualConvergenceCheck oracle(1e-9, 1e-4);
    crit.reset();
    oracle.reset();

    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    ConvergenceMetrics m;
    auto lc = at_stage(rt, fr, scf::Phase::check);

    const double energies[4] = {-1.0, -1.0000001, -1.0000001, -1.0000001};
    const double err_scales[4] = {1.0, 0.5, 0.0, 0.0};
    for (int i = 0; i < 4; ++i) {
        e_total = energies[i];
        err_a = err_scales[i] * xt::ones<double>({2, 2});

        crit.launch(lc);
        auto v_ref = oracle.step(energies[i], err_a); // restricted ⇒ no β

        EXPECT_TRUE(ScalarBitEqual(crit.diis_error(), v_ref.err_norm))
            << "i=" << i;
        auto state = garbage_state(fr, rt, m);
        Verdict expected =
            v_ref.converged ? Verdict::Converged : Verdict::Continue;
        EXPECT_EQ(crit.verdict(state), expected) << "i=" << i;
    }
}

TEST(ScfConverged, VerdictRequiresCombinedSpinErrorStrictlyBelowLimit) {
    double energy = -1.;
    RealMatrix alpha = {{3.}};
    RealMatrix beta = {{4.}};
    cpu::scf::ScfConverged crit(1e-9, 5., false, energy, alpha, beta);
    cpu::Context rt;
    cpu::Frame frame = atv_test::make_trivial_frame();
    auto check = at_stage(rt, frame, scf::Phase::check);
    ConvergenceMetrics metrics;
    auto state = garbage_state(frame, rt, metrics);

    crit.launch(check);
    crit.launch(check); // stationary energy, both channels individually below 5
    EXPECT_EQ(crit.verdict(state), Verdict::Continue);
    beta(0, 0) = 3.;
    crit.launch(check);
    EXPECT_EQ(crit.verdict(state), Verdict::Converged);
}

TEST(ScfConverged, DiisErrorCombinesAlphaBetaFrobeniusNormUnrestricted) {
    double e_total = 0.0;
    RealMatrix err_a = xt::zeros<double>({2, 2});
    RealMatrix err_b = xt::zeros<double>({2, 2});

    cpu::scf::ScfConverged crit(1e-9, 1e-4, /*restricted=*/false, e_total,
                                err_a, err_b);
    DualConvergenceCheck oracle(1e-9, 1e-4);
    crit.reset();
    oracle.reset();

    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    auto lc = at_stage(rt, fr, scf::Phase::check);

    const double ea_scales[3] = {0.3, 0.1, 0.0};
    const double eb_scales[3] = {0.4, 0.2, 0.0};
    for (int i = 0; i < 3; ++i) {
        e_total = -1.0;
        err_a = ea_scales[i] * xt::ones<double>({2, 2});
        err_b = eb_scales[i] * xt::ones<double>({2, 2});

        crit.launch(lc);
        auto v_ref = oracle.step(-1.0, err_a, &err_b); // combined α/β Frobenius
        EXPECT_TRUE(ScalarBitEqual(crit.diis_error(), v_ref.err_norm))
            << "i=" << i;
    }
}

#endif // ATV_HAS_HF
