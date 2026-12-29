#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/minimize/internal/search_axes.h"
#include "atomiverse/cpu/path/dimer.h"
#include "atomiverse/cpu/path/internal/dimer.h"

#include "../../support/model_surfaces.h"

namespace
{
using namespace ATV;
using cpu::minimizer::internal::axis_columns;
using cpu::path::Dimer;
using namespace cpu::path::internal;
using atv_test::FrameFunction;

TEST(Dimer, ConstructorRejectsInvalidSearchParameters)
{
    EXPECT_THROW(Dimer(0), std::invalid_argument);
    EXPECT_THROW(Dimer(.01, -1), std::invalid_argument);
    EXPECT_THROW(Dimer(.01, .03, 0), std::invalid_argument);
    EXPECT_THROW(Dimer(.01, .03, 1, NAN), std::invalid_argument);
    EXPECT_THROW(Dimer(.01, .03, 1, .01, std::numeric_limits<double>::infinity()), std::invalid_argument);
}

TEST(DimerRotation, ConstructorProjectsFullEndpointDifference)
{
    std::array mode{.6, .8, 0.};
    std::array d{-.024, .032, 0.};
    DimerRotation r(mode, d, .01);
    EXPECT_NEAR(r.curvature, -.56, 1e-14);
    EXPECT_NEAR(r.residual, .0384, 1e-14);
    EXPECT_NEAR(d[0], -.03072, 1e-14);
    EXPECT_NEAR(d[1], .02304, 1e-14);
    EXPECT_NEAR(r.derivative, -3.84, 1e-14);
}

TEST(DimerRotation, TrialAngleHandlesFlatAndUnresolvableDirections)
{
    const std::array mode{1., 0., 0.};
    std::array flat{0., 1., 0.};
    std::array tiny{1., 1e-10, 0.};
    EXPECT_DOUBLE_EQ(DimerRotation(mode, flat, .01).trial_angle(), std::atan(1.0));
    EXPECT_EQ(DimerRotation(mode, tiny, .01).trial_angle(), 0);
}

TEST(DimerRotation, MinimumAngleSelectsNegativeModeFromEitherSide)
{
    for (double x : {.6, .8})
    {
        const double y = std::sqrt(1 - x * x);
        std::array mode{x, y, 0.};
        std::array d{-.04 * x, .04 * y, 0.};
        std::array trial{0., 0., 0.};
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

TEST(DimerRotation, AtSaddleRequiresBothStrictThresholdsAndNegativeCurvature)
{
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

TEST(Dimer, ReflectForceIsInvariantUnderModeReversalAcrossAtoms)
{
    for (double sign : {1., -1.})
    {
        const std::array mode{.6 * sign, 0., 0., .8 * sign, 0., 0.};
        std::array f{-.3, 0., 0., .4, 0., 0.};
        EXPECT_NEAR(reflect_force(f, mode), .5, 1e-14);
        EXPECT_NEAR(f[0], -.468, 1e-14);
        EXPECT_NEAR(f[3], .176, 1e-14);
    }
}

TEST(Dimer, RunRechecksLastRotationBeforeAcceptingStationaryPoint)
{
    cpu::Frame f(1);
    Dimer d(.01, .03, 1, 1e-10, .02, 42);
    int calls = 0;
    d.set_evaluator(FrameFunction{[&](cpu::Frame& p) {
        ++calls;
        p.span(kAtom_fx)[0] = -2 * p.span(kAtom_x)[0];
        p.span(kAtom_fy)[0] = 2 * p.span(kAtom_y)[0];
        p.span(kAtom_fz)[0] = -2 * p.span(kAtom_z)[0];
    }});
    d.run(f, 1);
    EXPECT_TRUE(d.converged());
    EXPECT_EQ(calls, 7);
}

TEST(Dimer, RunDoesNotTranslateAtZeroForceWithUnresolvedRotation)
{
    cpu::Frame f(1);
    Dimer d(.01, .03, 1, 1e-10, .02, 42);
    d.set_evaluator(FrameFunction{[](cpu::Frame& p) {
        p.span(kAtom_fx)[0] = -2 * p.span(kAtom_x)[0];
        p.span(kAtom_fy)[0] = 2 * p.span(kAtom_y)[0];
        p.span(kAtom_fz)[0] = -3 * p.span(kAtom_z)[0];
    }});
    d.run(f, 1);
    EXPECT_FALSE(d.converged());
    EXPECT_EQ(f.span(kAtom_x)[0], 0);
    EXPECT_EQ(f.span(kAtom_y)[0], 0);
    EXPECT_EQ(f.span(kAtom_z)[0], 0);
}

TEST(Dimer, RunResolvesTightRotationBeforeCoupledTranslation)
{
    // H = I - 3uuᵀ + 2wwᵀ, u=(1,2,2)/3 and w=(-2,2,-1)/3.
    // In the eigenbasis (-2,1,3), reflecting the force of norm .25
    // moves (.06,.16,.05) to (.048,.144,.035) at the .025 cap.
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = .28 / 3;
    f.span(kAtom_y)[0] = .38 / 3;
    f.span(kAtom_z)[0] = -.25 / 3;
    Dimer d(.01, .025, 64, 1e-12, 1e-13, 42);
    d.set_evaluator(FrameFunction{[](cpu::Frame& p) {
        const double x = p.span(kAtom_x)[0];
        const double y = p.span(kAtom_y)[0];
        const double z = p.span(kAtom_z)[0];
        const double u = (x + 2 * y + 2 * z) / 3;
        const double w = (-2 * x + 2 * y - z) / 3;
        p.meta.get(kEnergy) = .5 * (x * x + y * y + z * z - 3 * u * u + 2 * w * w);
        p.span(kAtom_fx)[0] = u + 4 * w / 3 - x;
        p.span(kAtom_fy)[0] = 2 * u - 4 * w / 3 - y;
        p.span(kAtom_fz)[0] = 2 * u + 2 * w / 3 - z;
    }});
    EXPECT_EQ(d.run(f, 1), 1);
    EXPECT_FALSE(d.converged());
    EXPECT_NEAR(f.span(kAtom_x)[0], .266 / 3, 1e-11);
    EXPECT_NEAR(f.span(kAtom_y)[0], .310 / 3, 1e-11);
    EXPECT_NEAR(f.span(kAtom_z)[0], -.227 / 3, 1e-11);
    EXPECT_NEAR(f.meta.get(kEnergy), .0099015, 1e-11);
    EXPECT_NEAR(f.span(kAtom_fx)[0], .006, 1e-11);
    EXPECT_NEAR(f.span(kAtom_fy)[0], -.054, 1e-11);
    EXPECT_NEAR(f.span(kAtom_fz)[0], .195, 1e-11);
}

TEST(Dimer, RunReturnsPhysicalForceAfterCappedTranslation)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = .15;
    f.span(kAtom_y)[0] = .2;
    f.span(kAtom_z)[0] = .7;
    // V = x^2 - y^2: the rotations have to find the unstable y axis.
    Dimer d(.01, .03, 200, 1e-12);
    d.set_evaluator(FrameFunction{[](cpu::Frame& p) {
        const double x = p.span(kAtom_x)[0];
        const double y = p.span(kAtom_y)[0];
        p.meta.get(kEnergy) = x * x - y * y;
        p.span(kAtom_fx)[0] = -2 * x;
        p.span(kAtom_fy)[0] = 2 * y;
    }});
    d.run(f, 1);
    EXPECT_FALSE(d.converged());
    // The step is as exact as the mode, the forces belong to the new point.
    const double x = f.span(kAtom_x)[0];
    const double y = f.span(kAtom_y)[0];
    EXPECT_NEAR(x, .132, 1e-9);
    EXPECT_NEAR(y, .176, 1e-9);
    EXPECT_NEAR(f.span(kAtom_z)[0], .7, 1e-9);
    EXPECT_EQ(f.span(kAtom_fx)[0], -2 * x);
    EXPECT_EQ(f.span(kAtom_fy)[0], 2 * y);
    EXPECT_EQ(f.meta.get(kEnergy), x * x - y * y);
    EXPECT_NEAR(d.max_force(), 2 * std::hypot(x, y), 1e-14);
}

TEST(Dimer, RunRequiresAgreementWithAddedCriterion)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = .02;
    auto saddle = FrameFunction{[](cpu::Frame& p) {
        p.span(kAtom_fx)[0] = -p.span(kAtom_x)[0];
        p.span(kAtom_fy)[0] = p.span(kAtom_y)[0];
        p.span(kAtom_fz)[0] = -p.span(kAtom_z)[0];
    }};
    Dimer alone(.01, .03, 50);
    Dimer strict(.01, .03, 50);
    alone.set_evaluator_ref(saddle);
    strict.set_evaluator_ref(saddle);
    strict.add_criterion(cpu::ForceConverged{.01, 1, 1, 1, 1});
    cpu::Frame g = f;
    EXPECT_EQ(alone.run(g, 1), 1);
    EXPECT_TRUE(alone.converged());
    EXPECT_EQ(alone.stop_reason(), "dimer_saddle");
    EXPECT_EQ(strict.run(f, 1), 1);
    EXPECT_FALSE(strict.converged());
}

// V = -x² + y² - 3z² + 3z + coupling*x*z. On z = 0 the free
// Hessian is diag(-2,2), even when the reaction depends on x.
void lock_z(cpu::Frame& f)
{
    f.span(kAtom_tag)[0] = 7;
    f.blocks.emplace("fixed_axes", cpu::Block(1));
    for (auto key : axis_columns)
        f.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
    f.span(axis_columns[0])[0] = 7;
    f.span(axis_columns[1])[0] = 0;
    f.span(axis_columns[2])[0] = 0;
    f.span(axis_columns[3])[0] = 1;
}

void quadratic(cpu::Frame& p, double coupling = 0)
{
    const double x = p.span(kAtom_x)[0];
    const double y = p.span(kAtom_y)[0];
    const double z = p.span(kAtom_z)[0];
    EXPECT_EQ(z, 0);
    p.meta.get(kEnergy) = -x * x + y * y - 3 * z * z + 3 * z + coupling * x * z;
    p.span(kAtom_fx)[0] = 2 * x - coupling * z;
    p.span(kAtom_fy)[0] = -2 * y;
    p.span(kAtom_fz)[0] = 6 * z - 3 - coupling * x;
}

TEST(Dimer, RunCapsTheFreeStepAndKeepsPhysicalReaction)
{
    cpu::Frame f(1);
    lock_z(f);
    f.span(kAtom_x)[0] = .15;
    f.span(kAtom_y)[0] = .20;
    Dimer d(.01, .05, 8, 1e-10, 1e-10, 42);
    d.set_evaluator(FrameFunction{[](cpu::Frame& p) { quadratic(p); }});
    EXPECT_EQ(d.run(f, 1), 1);
    EXPECT_FALSE(d.converged());
    // Reflected force (-.3,-.4) gives a capped step (-.03,-.04).
    EXPECT_NEAR(f.span(kAtom_x)[0], .12, 1e-12);
    EXPECT_NEAR(f.span(kAtom_y)[0], .16, 1e-12);
    EXPECT_EQ(f.span(kAtom_z)[0], 0);
    EXPECT_NEAR(f.meta.get(kEnergy), .0112, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], .24, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fy)[0], -.32, 1e-12);
    EXPECT_EQ(f.span(kAtom_fz)[0], -3);
    EXPECT_NEAR(d.max_force(), .4, 1e-12);
}

TEST(Dimer, RunProjectsVaryingReactionOutOfRotationAndForceCriterion)
{
    cpu::Frame f(1);
    lock_z(f);
    Dimer d(.01, .05, 8, 1e-10, 1e-10, 42);
    d.set_evaluator(FrameFunction{[](cpu::Frame& p) { quadratic(p, 5); }});
    // Disable only the energy change check at the first midpoint.
    d.add_criterion(cpu::ForceConverged{1e-10, 1e-10, 1, 1, std::numeric_limits<double>::infinity()});
    EXPECT_EQ(d.run(f, 1), 1);
    EXPECT_TRUE(d.converged());
    EXPECT_EQ(f.span(kAtom_fz)[0], -3);
}

TEST(Dimer, RunRejectsStationaryPointWithOnlyPositiveFreeCurvature)
{
    cpu::Frame f(1);
    lock_z(f);
    f.span(axis_columns[1])[0] = 1;
    f.span(kAtom_x)[0] = .15;
    Dimer d(.01, .05, 8, 1e-10, 1e-10, 42);
    d.set_evaluator(FrameFunction{[](cpu::Frame& p) {
        EXPECT_EQ(p.span(kAtom_x)[0], .15);
        quadratic(p);
    }});
    EXPECT_EQ(d.run(f, 1), 1);
    EXPECT_FALSE(d.converged());
    EXPECT_EQ(d.max_force(), 0);
    EXPECT_EQ(f.span(kAtom_y)[0], 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), -.0225);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], .3);
    EXPECT_EQ(f.span(kAtom_fz)[0], -3);
}
TEST(Dimer, RunRejectsMissingEvaluatorNonfinitePositionAndNoFreeAxes)
{
    cpu::Frame f(1);
    Dimer d;
    EXPECT_THROW(d.run(f, 1), std::runtime_error);
    d.set_evaluator(FrameFunction{[](cpu::Frame&) {}});
    f.span(kAtom_y)[0] = NAN;
    EXPECT_THROW(d.run(f, 1), std::domain_error);
    f.span(kAtom_y)[0] = 0;
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    EXPECT_THROW(d.run(f, 1), std::invalid_argument);
}
} // namespace
