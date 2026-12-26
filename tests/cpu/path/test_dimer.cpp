#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/dimer.h"
#include "atomiverse/cpu/path/internal/dimer.h"

namespace {
using namespace ATV;
using cpu::path::Dimer;
using namespace cpu::path::internal;

TEST(Dimer, ConstructorRejectsInvalidSearchParameters) {
    EXPECT_THROW(Dimer(0), std::invalid_argument);
    EXPECT_THROW(Dimer(.01, -1), std::invalid_argument);
    EXPECT_THROW(Dimer(.01, .03, 0), std::invalid_argument);
    EXPECT_THROW(Dimer(.01, .03, 1, NAN), std::invalid_argument);
    EXPECT_THROW(
        Dimer(.01, .03, 1, .01, std::numeric_limits<double>::infinity()),
        std::invalid_argument);
}

TEST(DimerRotation, ConstructorProjectsFullEndpointDifference) {
    std::array mode{.6, .8, 0.};
    std::array d{-.024, .032, 0.};
    DimerRotation r(mode, d, .01);
    EXPECT_NEAR(r.curvature, -.56, 1e-14);
    EXPECT_NEAR(r.residual, .0384, 1e-14);
    EXPECT_NEAR(d[0], -.03072, 1e-14);
    EXPECT_NEAR(d[1], .02304, 1e-14);
    EXPECT_NEAR(r.derivative, -3.84, 1e-14);
}

TEST(DimerRotation, TrialAngleHandlesFlatAndUnresolvableDirections) {
    const std::array mode{1., 0., 0.};
    std::array flat{0., 1., 0.}, tiny{1., 1e-10, 0.};
    EXPECT_DOUBLE_EQ(DimerRotation(mode, flat, .01).trial_angle(),
                     std::atan(1.0));
    EXPECT_EQ(DimerRotation(mode, tiny, .01).trial_angle(), 0);
}

TEST(DimerRotation, MinimumAngleSelectsNegativeModeFromEitherSide) {
    for (double x : {.6, .8}) {
        const double y = std::sqrt(1 - x * x);
        std::array mode{x, y, 0.}, d{-.04 * x, .04 * y, 0.}, trial{0., 0., 0.};
        DimerRotation r(mode, d, .01);
        const double angle = r.trial_angle();
        rotate_mode(trial, mode, d, angle, r.residual);
        const double c1 = 2 * (trial[0] * trial[0] - trial[1] * trial[1]);
        const double minimum = r.minimum_angle(angle, c1);
        EXPECT_NEAR(minimum, std::atan(x / y), 1e-12);
        rotate_mode(mode, mode, d, minimum, r.residual);
        EXPECT_NEAR(mode[0], 0, 1e-12);
        EXPECT_NEAR(mode[1], 1, 1e-12);
    }
}

TEST(DimerRotation, AtSaddleRequiresBothStrictThresholdsAndNegativeCurvature) {
    const std::array mode{1., 0., 0.};
    std::array d{.04, .001, 0.};
    DimerRotation r(mode, d, .01);
    EXPECT_TRUE(r.at_saddle(0, .02, .002));
    EXPECT_FALSE(r.at_saddle(.02, .02, .002));
    EXPECT_FALSE(r.at_saddle(0, .02, .001));
    r.curvature = 0;
    EXPECT_FALSE(r.at_saddle(0, .02, .002));
    r.curvature = 2;
    EXPECT_FALSE(r.at_saddle(0, .02, .002));
}

TEST(Dimer, ReflectForceIsInvariantUnderModeReversalAcrossAtoms) {
    for (double sign : {1., -1.}) {
        const std::array mode{.6 * sign, 0., 0., .8 * sign, 0., 0.};
        std::array f{-.3, 0., 0., .4, 0., 0.};
        EXPECT_NEAR(reflect_force(f, mode), .5, 1e-14);
        EXPECT_NEAR(f[0], -.468, 1e-14);
        EXPECT_NEAR(f[3], .176, 1e-14);
    }
}

TEST(Dimer, RunRechecksLastRotationBeforeAcceptingStationaryPoint) {
    cpu::Frame f(1);
    Dimer d(.01, .03, 1, 1e-10, .02, 42);
    int calls = 0;
    d.set_force_fn([&](cpu::Frame& p) {
        ++calls;
        p.span(kAtom_fx)[0] = -2 * p.span(kAtom_x)[0];
        p.span(kAtom_fy)[0] = 2 * p.span(kAtom_y)[0];
        p.span(kAtom_fz)[0] = -2 * p.span(kAtom_z)[0];
    });
    d.run(f, 1);
    EXPECT_TRUE(d.converged());
    EXPECT_EQ(calls, 7);
}

TEST(Dimer, RunDoesNotTranslateAtZeroForceWithUnresolvedRotation) {
    cpu::Frame f(1);
    Dimer d(.01, .03, 1, 1e-10, .02, 42);
    d.set_force_fn([](cpu::Frame& p) {
        p.span(kAtom_fx)[0] = -2 * p.span(kAtom_x)[0];
        p.span(kAtom_fy)[0] = 2 * p.span(kAtom_y)[0];
        p.span(kAtom_fz)[0] = -3 * p.span(kAtom_z)[0];
    });
    d.run(f, 1);
    EXPECT_FALSE(d.converged());
    EXPECT_EQ(f.span(kAtom_x)[0], 0);
    EXPECT_EQ(f.span(kAtom_y)[0], 0);
    EXPECT_EQ(f.span(kAtom_z)[0], 0);
}

TEST(Dimer, RunReturnsPhysicalForceAfterCappedTranslation) {
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = .15;
    f.span(kAtom_y)[0] = .2;
    f.span(kAtom_z)[0] = .7;
    Dimer d(.01, .03);
    d.use_inverted_harmonic(2, 2);
    d.run(f, 1);
    EXPECT_FALSE(d.converged());
    EXPECT_NEAR(f.span(kAtom_x)[0], .132, 1e-14);
    EXPECT_NEAR(f.span(kAtom_y)[0], .176, 1e-14);
    EXPECT_EQ(f.span(kAtom_z)[0], .7);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -.264, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fy)[0], .352, 1e-14);
    EXPECT_NEAR(f.meta.get(kEnergy), -.013552, 1e-14);
    EXPECT_NEAR(d.max_force(), .44, 1e-14);
}

TEST(Dimer, RunRejectsNonfinitePositionOrForce) {
    cpu::Frame f(1);
    Dimer d;
    d.set_force_fn([](cpu::Frame& p) { p.span(kAtom_fz)[0] = NAN; });
    EXPECT_THROW(d.run(f, 1), std::domain_error);
    d.use_inverted_harmonic();
    f.span(kAtom_y)[0] = NAN;
    EXPECT_THROW(d.run(f, 1), std::domain_error);
}
TEST(Dimer, RunPreservesIdentityWhenEvaluatorReordersRows) {
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_x)[0] = .1;
    f.span(kAtom_x)[1] = .2;
    Dimer d;
    d.set_force_fn([](cpu::Frame& p) {
        for (int i = 0; i < 2; ++i)
            p.span(kAtom_fx)[i] = -p.span(kAtom_x)[i];
        const TagInt reverse[]{2, 1};
        ASSERT_TRUE(p.restore_import_order(reverse, 2));
    });
    d.run(f, 1);
    EXPECT_EQ(f.span(kAtom_tag)[0], 1);
    EXPECT_EQ(f.span(kAtom_tag)[1], 2);
    for (int i = 0; i < 2; ++i)
        EXPECT_EQ(f.span(kAtom_fx)[i], -f.span(kAtom_x)[i]);
}
} // namespace
