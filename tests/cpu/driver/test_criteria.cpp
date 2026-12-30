/// @file tests/cpu/driver/test_criteria.cpp
/// @brief Unit tests of the built-in termination criteria of
///        `cpu/driver/criteria.h`: `ForceConverged`, `PressureConverged`,
///        `StressConverged`, `AllReplicasConverged` and `StopOnNaN`.
///
/// Each test calls `verdict()` (or the constructor) directly on a hand-built
/// `LoopState`. How the driver composes the verdicts of several criteria is
/// `Driver::poll_criteria_`'s business and is tested in `test_driver.cpp`.

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

/// Minimal LoopState plumbing — a criterion needs nothing but these four
/// references.
struct Harness
{
    cpu::Frame frame{1};
    cpu::Context ctx;
    ConvergenceMetrics metrics;

    // NOLINTNEXTLINE(readability-make-member-function-const): the state refers to the members for writing
    cpu::LoopState state(int iteration) { return cpu::LoopState{iteration, frame, ctx, metrics}; }
};

} // namespace

// ── ForceConverged ──────────────────────────────────────────────────────────

/// ForceConverged judges the METRICS, never the iteration counter.
TEST(ForceConverged, VerdictRequiresEveryTolerance)
{
    Harness h;
    cpu::ForceConverged crit{/*ftol=*/0.05, /*rms_ftol=*/0.03,
                             /*max_dtol=*/0.002,
                             /*rms_dtol=*/0.001, /*etol=*/1e-5};

    // Everything satisfied.
    h.metrics = ConvergenceMetrics{};
    h.metrics.max_force = 0.01;
    h.metrics.rms_force = 0.005;
    h.metrics.max_displacement = 0.001;
    h.metrics.rms_displacement = 0.0005;
    h.metrics.energy_change = 1e-6;
    h.metrics.has_displacement = true;
    EXPECT_EQ(crit.verdict(h.state(7)), Verdict::Converged);

    // ONE criterion violated — the force is fine but the geometry is still
    // sliding. All five must hold; this is the case a force-only test would
    // wave through.
    h.metrics.max_displacement = 0.5;
    EXPECT_EQ(crit.verdict(h.state(7)), Verdict::Continue);
}

/// Before the optimizer has a previous geometry, the displacement criteria are
/// skipped — but ONLY because the component said so (`has_displacement`), never
/// because the criterion counted iterations. Driver-iteration 0 is not the
/// optimizer's first step; skipping the displacement test there once declared
/// an untouched lattice converged, having moved nothing.
TEST(ForceConverged, VerdictSkipsDisplacementOnlyWhenNotMeaningful)
{
    Harness h;
    cpu::ForceConverged crit{};

    h.metrics = ConvergenceMetrics{};
    h.metrics.max_force = 0.01;
    h.metrics.rms_force = 0.005;
    h.metrics.energy_change = 1e-9;
    h.metrics.max_displacement = 999.0; // garbage — and it must be IGNORED
    h.metrics.rms_displacement = 999.0;
    h.metrics.has_displacement = false; // ... because the component says it is meaningless

    EXPECT_EQ(crit.verdict(h.state(0)), Verdict::Converged);

    // The same garbage, now declared meaningful, must block convergence.
    h.metrics.has_displacement = true;
    EXPECT_EQ(crit.verdict(h.state(0)), Verdict::Continue);
}

// ── PressureConverged ───────────────────────────────────────────────────────

TEST(PressureConverged, ConstructorRejectsNonfiniteParameters)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (double invalid : {nan, inf, -inf})
    {
        EXPECT_THROW((void)cpu::PressureConverged{invalid}, std::invalid_argument);
        EXPECT_THROW(cpu::PressureConverged(0, invalid), std::invalid_argument);
    }
}

TEST(PressureConverged, VerdictStopsOnNonfiniteStress)
{
    Harness h;
    h.frame.box = cpu::Box::cubic(10);
    cpu::PressureConverged pressure;
    auto& virial = h.frame.meta.get(kStress);
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        virial = {};
        virial[1] = invalid;
        EXPECT_EQ(pressure.verdict(h.state(0)), Verdict::Stop);
    }
    // A finite virial over an overflowing volume is no observable either.
    virial = {};
    h.frame.box = cpu::Box::cubic(1e200);
    EXPECT_EQ(pressure.verdict(h.state(0)), Verdict::Stop);
}

// ── StressConverged ─────────────────────────────────────────────────────────

/// The name is the stop reason the driver reports for this criterion.
TEST(StressConverged, NameIsStressConverged)
{
    cpu::StressConverged sc(0.0, 1e-4);
    EXPECT_EQ(sc.name(), "stress_converged");
}

TEST(StressConverged, ConstructorRejectsInvalidParameters)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (double invalid : {nan, inf, -inf})
    {
        EXPECT_THROW((void)cpu::StressConverged{invalid}, std::invalid_argument);
        EXPECT_THROW(cpu::StressConverged(0, invalid), std::invalid_argument);
    }
    // A zero tolerance, and a criterion that judges no axis at all.
    EXPECT_THROW(cpu::StressConverged(0.0, 0.0), std::invalid_argument);
    EXPECT_THROW(cpu::StressConverged(0.0, 1e-4, false, false, false), std::invalid_argument);
}

TEST(StressConverged, VerdictIgnoresMaskedAxes)
{
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10.0);
    const double V = frame.box.volume(); // 1000 Å³
    // kStress is the extensive Voigt virial [eV]; the criterion judges the
    // intensive W_dd/V [eV/Å³] against its tolerance, so the stresses under
    // test are published as σ·V.
    auto& st = frame.meta.get(kStress);
    st[0] = 5e-5 * V; // σ_xx under tol
    st[1] = 0.5 * V;  // way out — but masked below
    st[2] = -0.5 * V; // way out — masked
    cpu::Context rt;
    ConvergenceMetrics metrics;
    cpu::LoopState s{/*iteration=*/0, frame, rt, metrics};

    cpu::StressConverged x_only(0.0, 1e-4, true, false, false);
    EXPECT_EQ(x_only.verdict(s), Verdict::Converged);

    cpu::StressConverged all(0.0, 1e-4);
    EXPECT_EQ(all.verdict(s), Verdict::Continue);

    st[0] = 2e-4 * V; // σ_xx now out of tol
    EXPECT_EQ(x_only.verdict(s), Verdict::Continue);
}

TEST(StressConverged, VerdictStopsOnNonfiniteStress)
{
    Harness h;
    h.frame.box = cpu::Box::cubic(10);
    cpu::StressConverged stress;
    cpu::StressConverged x_only(0, 1e-4, true, false, false);
    auto& virial = h.frame.meta.get(kStress);
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        virial = {};
        virial[1] = invalid;
        EXPECT_EQ(stress.verdict(h.state(0)), Verdict::Stop);
        // A non-finite component on a masked axis is not judged.
        EXPECT_EQ(x_only.verdict(h.state(0)), Verdict::Converged);
    }
    virial = {};
    h.frame.box = cpu::Box::cubic(1e200);
    EXPECT_EQ(stress.verdict(h.state(0)), Verdict::Stop);
}

// ── AllReplicasConverged ────────────────────────────────────────────────────

/// A chain is converged when EVERY replica is — never when the first one is.
TEST(AllReplicasConverged, VerdictRequiresEveryReplica)
{
    Harness h;
    cpu::AllReplicasConverged crit;

    h.metrics.replicas_converged = 0.0;
    EXPECT_EQ(crit.verdict(h.state(0)), Verdict::Continue);

    // 12 of 13 images converged. The band is NOT converged, however happy
    // image 0 is — and the tangent that defines the saddle is computed FROM the
    // image still sliding.
    h.metrics.replicas_converged = 12.0 / 13.0;
    EXPECT_EQ(crit.verdict(h.state(0)), Verdict::Continue);

    h.metrics.replicas_converged = 1.0;
    EXPECT_EQ(crit.verdict(h.state(0)), Verdict::Converged);
}

// ── StopOnNaN ───────────────────────────────────────────────────────────────

/// A blown-up run Stops. It does NOT converge.
TEST(StopOnNaN, VerdictStopsOnNonfiniteEnergy)
{
    Harness h;
    cpu::StopOnNaN crit;

    h.metrics.energy = -28.8;
    EXPECT_EQ(crit.verdict(h.state(3)), Verdict::Continue);

    h.metrics.energy = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(crit.verdict(h.state(3)), Verdict::Stop);

    h.metrics.energy = std::numeric_limits<double>::infinity();
    EXPECT_EQ(crit.verdict(h.state(3)), Verdict::Stop);
}

TEST(StressConverged, VerdictTestsEachSelectedComponentStrictlyAtCurrentVolume)
{
    Harness h;
    for (std::size_t k = 0; k < 6; ++k)
    {
        cpu::StressTarget::Components values{};
        values[k] = 1;
        cpu::StressConverged stress(cpu::StressTarget(values), 0.25);
        auto& w = h.frame.meta.get(kStress);
        w.fill(800);
        h.frame.box = cpu::Box::cubic(2);
        w[k] = 10;
        EXPECT_EQ(stress.verdict(h.state(0)), Verdict::Continue);
        w[k] = 9;
        EXPECT_EQ(stress.verdict(h.state(0)), Verdict::Converged);
        h.frame.box = cpu::Box::cubic(4);
        EXPECT_EQ(stress.verdict(h.state(0)), Verdict::Continue);
        w[k] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_EQ(stress.verdict(h.state(0)), Verdict::Stop);
    }
}
