/// @file tests/cpu/gpw/stages/test_gpw_converged.cpp
/// @brief Unit tests of `cpu::gpw::GpwConverged` (cpu/gpw/stages/gpw_converged.h):
///        it binds to the `gpw::Phase::check` slot and holds the published
///        energies and residual against the thresholds.

#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/stages/gpw_converged.h"

using ATV::cpu::gpw::GpwConverged;

namespace {

/// The values the KS stage publishes [Ha], one step from convergence.
struct Published {
    double previous = -1.0;
    double energy = -1.0 - 1e-9;
    double residual = 1e-6;
    double tol = 1e-8;
    double residual_tol = 1e-5;
    GpwConverged criterion{previous, energy,       residual,
                           tol,      residual_tol, /*respect_nostop=*/false};

    ATV::Verdict verdict() {
        ATV::cpu::Frame frame(1);
        ATV::cpu::Context context;
        ATV::ConvergenceMetrics metrics;
        return criterion.verdict({0, frame, context, metrics});
    }
};

} // namespace

TEST(GpwConverged, DefaultBindingsTargetCheckPhase) {
    Published loop;
    const auto bindings = loop.criterion.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::gpw::Phase::check));
}

TEST(GpwConverged, VerdictRequiresBothThresholdsOnEveryPoll) {
    Published loop;
    EXPECT_EQ(loop.verdict(), ATV::Verdict::Converged);
    EXPECT_TRUE(loop.criterion.accepts());
    loop.energy = -1.1;
    EXPECT_EQ(loop.verdict(), ATV::Verdict::Continue);
    loop.energy = loop.previous;
    loop.residual = 1e-4;
    EXPECT_EQ(loop.verdict(), ATV::Verdict::Continue);
    EXPECT_FALSE(loop.criterion.accepts());
}

TEST(GpwConverged, VerdictNeverAcceptsFirstIteration) {
    Published loop;
    loop.previous = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(loop.verdict(), ATV::Verdict::Continue);
}

TEST(GpwConverged, VerdictJudgesEnergyAloneAtInfiniteResidualLimit) {
    Published loop;
    loop.residual = 1.0;
    loop.residual_tol = std::numeric_limits<double>::infinity();
    EXPECT_EQ(loop.verdict(), ATV::Verdict::Converged);
    loop.energy = -1.1;
    EXPECT_EQ(loop.verdict(), ATV::Verdict::Continue);
}
