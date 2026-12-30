#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

using namespace ATV;
namespace
{
struct ProjectedGradient : testing::Test
{
    cpu::Frame f{4};
    cpu::Context ctx;
    cpu::minimizer::ProjectedGradient opt{{{1, 2}}};
    void SetUp() override
    {
        f.box = cpu::Box::cubic(20);
        for (int i = 0; i < 4; ++i)
        {
            f.span(kAtom_tag)[i] = 3 * i + 1;
            f.span(kAtom_x)[i] = 1 + 3 * i;
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, 4);
        f.add_bond(1, 4, 1);
    }
};
} // namespace
TEST_F(ProjectedGradient, BuildProjectsDisconnectedPeriodicBonds)
{
    f.add_bond(7, 10, 1);
    f.span(kAtom_x)[1] = 18;
    opt.build({ctx, f});
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 0.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[1], 18.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[2], 7.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[3], 9.5);
}

TEST_F(ProjectedGradient, ConstructorRejectsInvalidTargetsAndBounds)
{
    using Method = cpu::minimizer::ProjectedGradient;
    for (double d : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((Method({{1, d}}, 0.5)), std::invalid_argument);
    EXPECT_THROW((Method({{1, 2}}, 0.5, 0.1, 1.)), std::invalid_argument);
    EXPECT_THROW((Method({{1, 2}}, 0.5, 0.1, 1e-10, 0)), std::invalid_argument);
}

TEST_F(ProjectedGradient, BuildRejectsMissingOrContradictoryBonds)
{
    cpu::Frame empty(1);
    EXPECT_THROW(opt.build({ctx, empty}), std::invalid_argument);
    f.span(kAtom_bond_atom)(0, 0) = 99;
    EXPECT_THROW(opt.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_bond_atom)(0, 0) = 4;
    f.add_bond(4, 7, 1);
    f.add_bond(1, 7, 2);
    cpu::minimizer::ProjectedGradient impossible{{{1, 2}, {2, 5}}};
    EXPECT_THROW(impossible.build({ctx, f}), std::invalid_argument);
    f.add_bond(4, 1, 1);
    EXPECT_THROW(opt.build({ctx, f}), std::invalid_argument);
}

TEST_F(ProjectedGradient, BuildRejectsSingularRowsAndExhaustionWithoutMoving)
{
    f.span(kAtom_x)[1] = 1;
    EXPECT_THROW(opt.build({ctx, f}), std::domain_error);
    f.span(kAtom_x)[1] = 4;
    f.add_bond(4, 7, 1);
    cpu::minimizer::ProjectedGradient limited({{1, 2}}, 1, 1, 1e-12, 1);
    EXPECT_THROW(limited.build({ctx, f}), std::runtime_error);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 1);
    f.add_bond(1, 7, 1);
    EXPECT_THROW(opt.build({ctx, f}), std::domain_error);
}

TEST_F(ProjectedGradient, BuildRespectsFixedEndpointsAndRejectsInconsistency)
{
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    f.span(minimizer::kAtomFixed)[1] = 1;
    EXPECT_THROW(opt.build({ctx, f}), std::invalid_argument);
    f.span(minimizer::kAtomFixed)[1] = 0;
    opt.build({ctx, f});
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[1], 3);
    f.span(kAtom_fx)[1] = 4;
    opt.launch({ctx, f, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_DOUBLE_EQ(f.span(minimizer::kDistanceReaction)(0, 0), 4);
    EXPECT_DOUBLE_EQ(f.span(minimizer::kDistanceReaction)(1, 0), -4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 4);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -8);
}

TEST_F(ProjectedGradient, BuildAllowsCollinearTriangleOnlyForSatisfiedFixedRows)
{
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    auto fixed = f.span(minimizer::kAtomFixed);
    fixed[0] = fixed[1] = fixed[2] = 1;
    f.add_bond(4, 7, 1);
    f.add_bond(1, 7, 2);
    cpu::minimizer::ProjectedGradient triangle{{{1, 3}, {2, 6}}};
    EXPECT_NO_THROW(triangle.build({ctx, f}));
    f.span(kAtom_x)[1] += 0.01;
    EXPECT_THROW(triangle.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_x)[1] = 4;
    f.span(minimizer::kAtomFixed)[2] = 0;
    EXPECT_THROW(triangle.build({ctx, f}), std::invalid_argument);
}

TEST_F(ProjectedGradient, LaunchMeasuresCommittedMotionAcrossPeriodicBoundary)
{
    ConvergenceMetrics metrics;
    ctx.loop.metrics = &metrics;
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[3] = 1;
    opt.build({ctx, f});
    const cpu::LaunchContext pass{ctx, f, slot_of(minimizer::Phase::convergence_check), 0};
    f.meta.get(kEnergy) = 3;
    opt.launch(pass);
    EXPECT_FALSE(metrics.has_displacement);
    f.span(kAtom_y)[2] = 19.75;
    f.span(kAtom_image)(2, 1) = -1;
    f.meta.get(kEnergy) = 2.5;
    opt.launch(pass);
    EXPECT_TRUE(metrics.has_displacement);
    EXPECT_DOUBLE_EQ(metrics.energy_change, 0.5);
    EXPECT_DOUBLE_EQ(metrics.max_displacement, 0.25);
    EXPECT_DOUBLE_EQ(metrics.rms_displacement, 0.25 / 3);
    opt.launch(pass);
    EXPECT_DOUBLE_EQ(metrics.energy_change, 0);
    EXPECT_DOUBLE_EQ(metrics.max_displacement, 0);
    EXPECT_DOUBLE_EQ(metrics.rms_displacement, 0);
}

TEST_F(ProjectedGradient, LaunchSolvesSharedEndpointAndLongTreeTangents)
{
    for (int n : {3, 32})
    {
        cpu::Frame chain(n);
        chain.box = cpu::Box::cubic(100);
        for (int i = 0; i < n; ++i)
        {
            chain.span(kAtom_tag)[i] = i + 1;
            chain.span(kAtom_x)[i] = 2.1 * i + 1;
        }
        chain.clear_tag_index();
        chain.rebuild_tag_index(0, n);
        for (int i = 1; i < n; ++i)
            chain.add_bond(i, i + 1, 1);
        opt.build({ctx, chain});
        chain.span(kAtom_fx)[0] = n;
        chain.span(kAtom_fy)[1] = 3;
        opt.launch({ctx, chain, slot_of(minimizer::Phase::convergence_check), 0});
        for (int i = 0; i < n; ++i)
        {
            EXPECT_NEAR(chain.span(kAtom_x)[i], 1 + 2 * i + 0.05 * (n - 1), 1e-11);
            EXPECT_NEAR(chain.span(minimizer::kProjectedGradient)(i, 0), -1, 1e-11);
            EXPECT_NEAR(chain.span(minimizer::kProjectedGradient)(i, 1), i == 1 ? -3 : 0, 1e-11);
        }
    }
}

TEST_F(ProjectedGradient, LaunchRestoresOriginOnRejectedOrThrowingTrials)
{
    IterationStatus status;
    ctx.loop.status = &status;
    opt.build({ctx, f});
    f.span(kAtom_fy)[0] = 2;
    f.span(kAtom_image)(1, 2) = 3;
    opt.launch({ctx, f, slot_of(minimizer::Phase::convergence_check), 0});
    bool fail = false;
    ctx.opt.reeval_forces = [&](bool) {
        EXPECT_TRUE(ctx.exec.trial_evaluation);
        f.span(kAtom_image)(1, 2) = 9;
        f.span(kAtom_fy)[0] = 0;
        f.meta.get(kEnergy) = 1;
        f.meta.get(kEnergyAngle) = 1;
        f.meta.get(kStress)[0] = 9;
        if (fail)
            throw std::runtime_error("trial");
    };
    const cpu::LaunchContext search{ctx, f, slot_of(minimizer::Phase::line_search), 0};
    opt.launch(search);
    EXPECT_TRUE(status.stop_requested);
    EXPECT_FALSE(status.converged);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[0], 0);
    fail = true;
    EXPECT_THROW(opt.launch(search), std::runtime_error);
    EXPECT_FALSE(ctx.exec.trial_evaluation);
    EXPECT_FALSE(ctx.opt.line_search_trial);
    EXPECT_EQ(f.span(kAtom_image)(1, 2), 3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 0);
}

TEST_F(ProjectedGradient, LaunchRejectsCellChangesAndNonfiniteForces)
{
    opt.build({ctx, f});
    const cpu::LaunchContext pass{ctx, f, slot_of(minimizer::Phase::convergence_check), 0};
    f.span(kAtom_fx)[1] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(opt.launch(pass), std::runtime_error);
    f.box.scale_isotropic(1.01);
    EXPECT_THROW(opt.launch(pass), std::invalid_argument);
}

TEST(DistanceConverged, VerdictRequiresFeasibilityAndStationarity)
{
    cpu::minimizer::DistanceConverged criterion{1e-10};
    cpu::Frame f(1);
    cpu::Context ctx;
    ConvergenceMetrics metrics;
    cpu::LoopState s{0, f, ctx, metrics};
    metrics.max_force = 1e-9;
    EXPECT_EQ(criterion.verdict(s), Verdict::Continue);
    metrics.max_force = 1e-11;
    metrics.residual = 1e-11;
    EXPECT_EQ(criterion.verdict(s), Verdict::Continue);
    metrics.residual = 1e-13;
    EXPECT_EQ(criterion.verdict(s), Verdict::Converged);
}

namespace
{
constexpr double kRightAngle = std::numbers::pi / 2;
using Method = cpu::minimizer::ProjectedGradient;
using cpu::minimizer::kAngleReaction;
} // namespace

TEST_F(ProjectedGradient, BuildRejectsInvalidBendTopology)
{
    Method bend({}, 0.1, 0.2, 1e-12, 32, 32, {{1, kRightAngle}});
    f.add_angle(1, 4, 7, 2);
    EXPECT_THROW(bend.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_angle_type)(1, 0) = 1;
    for (int tag : {1, 4, 99})
    {
        f.span(kAtom_angle_atom)(1, 1) = tag;
        EXPECT_THROW(bend.build({ctx, f}), std::invalid_argument);
    }
    f.span(kAtom_angle_atom)(1, 1) = 7;
    f.add_angle(7, 4, 1, 1);
    EXPECT_THROW(bend.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_num_angle)[1] = -1;
    EXPECT_THROW(bend.build({ctx, f}), std::invalid_argument);
}

TEST_F(ProjectedGradient, BuildRejectsSingularAndConflictingFrozenBendsBeforeMoving)
{
    Method bend({}, 0.1, 0.2, 1e-12, 32, 32, {{1, kRightAngle}});
    f.add_angle(1, 4, 7, 1);
    EXPECT_THROW(bend.build({ctx, f}), std::domain_error);
    f.span(kAtom_x)[0] = 4;
    EXPECT_THROW(bend.build({ctx, f}), std::domain_error);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    auto fixed = f.span(minimizer::kAtomFixed);
    fixed[0] = fixed[1] = fixed[2] = 1;
    EXPECT_THROW(bend.build({ctx, f}), std::domain_error);
    f.span(kAtom_y)[0] = 1;
    EXPECT_NO_THROW(bend.build({ctx, f}));
    f.span(kAtom_x)[0] = 3;
    EXPECT_THROW(bend.build({ctx, f}), std::invalid_argument);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 3);
}

TEST_F(ProjectedGradient, BuildRejectsDependentFeasibleAngle)
{
    // The three sides fix the included angle by the cosine rule.
    f.span(kAtom_x)[0] = 4;
    f.span(kAtom_y)[0] = 4;
    f.add_bond(4, 7, 2);
    f.add_bond(1, 7, 3);
    f.add_angle(1, 4, 7, 1);
    Method triangle({{1, 4}, {2, 3}, {3, 5}}, 0.1, 0.2, 1e-12, 32, 32, {{1, kRightAngle}});
    EXPECT_THROW(triangle.build({ctx, f}), std::domain_error);
}

TEST_F(ProjectedGradient, LaunchUsesImagedLegsAndReactionOnAnchor)
{
    // Wrapped legs (0,1) and (2,0). With A fixed, JWF=-1.5 and JWJ^T=1.5.
    f.span(kAtom_x)[0] = f.span(kAtom_x)[1] = 19;
    f.span(kAtom_x)[2] = 1;
    f.span(kAtom_y)[0] = 1;
    f.add_angle(1, 4, 7, 1);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    Method bend({}, 0.1, 0.2, 1e-12, 32, 32, {{1, kRightAngle}});
    bend.build({ctx, f});
    f.span(kAtom_fx)[1] = -1.5;
    bend.launch({ctx, f, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_DOUBLE_EQ(f.span(kAngleReaction)(0, 0), -1);
    EXPECT_DOUBLE_EQ(f.span(kAngleReaction)(2, 1), -0.5);
    EXPECT_DOUBLE_EQ(f.span(minimizer::kProjectedGradient)(0, 0), 0);
    EXPECT_DOUBLE_EQ(f.span(minimizer::kProjectedGradient)(1, 0), 0.5);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], -1);
}

TEST_F(ProjectedGradient, LaunchSeparatesCoupledReactionsFromTangentTranslation)
{
    // Right-angle virtual work at A=(0,1), B=(0,0), C=(2,0), D=(2,1.5).
    // dV/dtheta=(1/2,-1/2), dV/dr_BC=1. Add a unit x translation
    // in ker J to the negative reaction. The bend rows have dot product -1/2.
    f.span(kAtom_x)[0] = f.span(kAtom_x)[1] = 0;
    f.span(kAtom_x)[2] = f.span(kAtom_x)[3] = 2;
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_y)[3] = 1.5;
    f.add_bond(4, 7, 2);
    f.add_angle(1, 4, 7, 1);
    f.add_angle(4, 7, 10, 1);
    Method mixed({{2, 2}}, 0.1, 0.2, 1e-12, 32, 32, {{1, kRightAngle}});
    mixed.build({ctx, f});
    const double force[][2] = {{0.5, 0}, {0.5, -0.5}, {-4. / 3, 0.5}, {1. / 3, 0}};
    const double bond[] = {0, -1, 1, 0};
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_fx)[i] = 1 + force[i][0];
        f.span(kAtom_fy)[i] = force[i][1];
    }
    ConvergenceMetrics metrics;
    ctx.loop.metrics = &metrics;
    mixed.launch({ctx, f, slot_of(minimizer::Phase::convergence_check), 0});
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(f.span(minimizer::kDistanceReaction)(i, 0), bond[i], 1e-12);
        EXPECT_NEAR(f.span(kAngleReaction)(i, 0), -force[i][0] - bond[i], 1e-12);
        EXPECT_NEAR(f.span(kAngleReaction)(i, 1), -force[i][1], 1e-12);
        EXPECT_NEAR(f.span(minimizer::kProjectedGradient)(i, 0), -1, 1e-12);
        EXPECT_NEAR(f.span(minimizer::kProjectedGradient)(i, 1), 0, 1e-12);
    }
    EXPECT_NEAR(metrics.max_force, 1, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[0], 2, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[3], -1, 1e-12);
}

TEST_F(ProjectedGradient, BuildProjectsBondAndBendSharingMobileVertex)
{
    // A=(4.0625,1) and C=(6,0) are fixed. B starts at (4.125,0), with BC too short and ABC obtuse.
    f.span(kAtom_x)[0] = 4.0625;
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_x)[1] = 4.125;
    f.span(kAtom_x)[2] = 6;
    f.add_angle(1, 4, 7, 1);
    f.add_bond(4, 7, 2);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = f.span(minimizer::kAtomFixed)[2] = 1;
    Method mixed({{2, 2}}, 0.1, 0.2, 1e-12, 32, 1, {{1, kRightAngle}});
    mixed.build({ctx, f});

    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const Vec3 ba{x[0] - x[1], y[0] - y[1], 0};
    const Vec3 bc{x[2] - x[1], y[2] - y[1], 0};
    EXPECT_NEAR(bc.norm(), 2, 1e-12);
    EXPECT_NEAR(std::atan2(ba.cross(bc).norm(), ba.dot(bc)), kRightAngle, 1e-12);
}

TEST_F(ProjectedGradient, LaunchRollsBackRejectedAnchoredBendTrial)
{
    // Anchor B and C at distance 2. Projection puts A directly above B.
    f.span(kAtom_x)[0] = 4.125;
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_x)[2] = 6;
    f.add_angle(1, 4, 7, 1);
    f.add_bond(4, 7, 2);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[1] = f.span(minimizer::kAtomFixed)[2] = 1;
    Method mixed({{2, 2}}, 0.1, 0.2, 1e-12, 32, 1, {{1, kRightAngle}});
    mixed.build({ctx, f});
    const double y = f.span(kAtom_y)[0];
    f.span(kAtom_fy)[0] = 1;
    f.meta.get(kEnergyAngle) = 0.125;
    mixed.launch({ctx, f, slot_of(minimizer::Phase::convergence_check), 0});
    int evaluations = 0;
    ctx.opt.reeval_forces = [&](bool) {
        ++evaluations;
        EXPECT_TRUE(ctx.exec.trial_evaluation);
        EXPECT_GT(f.span(kAtom_y)[0], y);
        f.meta.get(kEnergyAngle) = f.meta.get(kEnergy) = 1;
        f.span(kAtom_fy)[0] = 0;
    };
    mixed.launch({ctx, f, slot_of(minimizer::Phase::line_search), 0});
    EXPECT_EQ(evaluations, 1);
    EXPECT_NEAR(f.span(kAtom_x)[0], 4, 1e-12);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[0], y);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 0.125);
}
