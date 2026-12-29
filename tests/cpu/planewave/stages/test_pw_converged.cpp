/// @file tests/cpu/planewave/stages/test_pw_converged.cpp
/// @brief Unit tests of `cpu::pw::PwConverged` (cpu/planewave/stages/pw_converged.h).

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/stages/pw_converged.h"

using ATV::Verdict;
using ATV::cpu::pw::PwConverged;
using ATV::cpu::pw::PwSweep;

namespace
{
constexpr double kDensityTolerance = 1e-6; // [Bohr^-3]
constexpr double kBandTolerance = 1e-7;    // [Ha]

/// One published sweep after another, as the SCF loop polls the criterion.
struct Loop
{
    ATV::cpu::Frame frame{1};
    ATV::cpu::Context context;
    ATV::ConvergenceMetrics metrics;
    PwSweep sweep;
    PwConverged stage{sweep, kDensityTolerance, kBandTolerance};
    int iteration = 0;

    Verdict poll(double residual, PwSweep published)
    {
        metrics.residual = residual;
        sweep = published;
        return stage.verdict({iteration++, frame, context, metrics});
    }
};
constexpr PwSweep kSolved{kBandTolerance, false};
} // namespace

// The default binding targets the matching pw::Phase slot of the SCF loop.
TEST(PwConverged, DefaultBindingsTargetCheckSlot)
{
    const Loop loop;
    const auto bindings = loop.stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::pw::Phase::check));
}

TEST(PwConverged, VerdictSkipsWarmupThenAcceptsSmallResidual)
{
    Loop loop;
    EXPECT_EQ(loop.poll(0, kSolved), Verdict::Continue);
    EXPECT_EQ(loop.poll(0, kSolved), Verdict::Continue);
    EXPECT_EQ(loop.poll(2 * kDensityTolerance, kSolved), Verdict::Continue);
    EXPECT_EQ(loop.poll(0.5 * kDensityTolerance, kSolved), Verdict::Converged);
}

TEST(PwConverged, VerdictRejectsPredictorAndLooseBands)
{
    Loop loop;
    for (int i = 0; i < 3; ++i)
        loop.poll(1, kSolved);
    EXPECT_EQ(loop.poll(0, {kBandTolerance, true}), Verdict::Continue);
    EXPECT_EQ(loop.poll(0, {10 * kBandTolerance, false}), Verdict::Continue);
    EXPECT_EQ(loop.poll(0, kSolved), Verdict::Converged);
}

TEST(PwConverged, VerdictRejectsUnpublishedSweep)
{
    Loop loop;
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(loop.poll(0, {}), Verdict::Continue);
}
