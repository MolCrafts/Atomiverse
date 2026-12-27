/// @file tests/cpu/minimize/test_joint_cell_relax.cpp
/// @brief Unit tests of `cpu::minimizer::JointIsotropicRelax`
///        (cpu/minimize/joint_cell_relax.h): the guards of `launch()` and the
///        force/displacement metrics it publishes.

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/joint_cell_relax.h"

#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

TEST(JointIsotropicRelax,
     LaunchRejectsNonfiniteForceBeforeCoordinatesOrMetricsChange) {
    cpu::minimizer::JointIsotropicRelax joint;
    atv_test::minimize::expect_nonfinite_force_rejected(joint);
}

TEST(JointIsotropicRelax, LaunchPublishesMeasuredForceAndDisplacement) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[0] = 4;
    frame.span(kAtom_fx)[1] = 10;
    cpu::Context context;
    ConvergenceMetrics metrics;
    context.loop.metrics = &metrics;
    cpu::minimizer::JointIsotropicRelax joint(0.0, 0.1);
    joint.build({context, frame});
    joint.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    joint.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});
    joint.launch(
        {context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_NEAR(frame.span(kAtom_x)[0], 0.03, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_y)[0], 0.04, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_x)[1], 0.1, 1e-14);
    EXPECT_EQ(metrics.max_force, 10);
    EXPECT_NEAR(metrics.rms_force, std::sqrt(125.0 / 6), 1e-14);
    EXPECT_NEAR(metrics.max_displacement, 0.1, 1e-14);
    EXPECT_NEAR(metrics.rms_displacement, std::sqrt(0.0125 / 6), 1e-14);
    EXPECT_TRUE(metrics.has_displacement);
}

// One atom, force (3, 4, 0): the published force is the magnitude 5 (not the
// largest component 4) and the displacement is the largest component 0.08
// (not the magnitude 0.1).
TEST(JointIsotropicRelax,
     LaunchPublishesForceMagnitudeAndMaximumDisplacementComponent) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[0] = 4;
    cpu::Context context;
    ConvergenceMetrics metrics;
    context.loop.metrics = &metrics;
    cpu::minimizer::JointIsotropicRelax joint(0.0, 0.1);
    joint.build({context, frame});
    joint.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    joint.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});
    joint.launch(
        {context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_EQ(metrics.max_force, 5);
    EXPECT_NEAR(metrics.max_displacement, 0.08, 1e-14);
    EXPECT_NEAR(metrics.rms_displacement, 0.1 / std::sqrt(3.0), 1e-14);
}

TEST(JointIsotropicRelax,
     LaunchRejectsNonfinitePressureBeforeGeometryOrMetricsChange) {
    for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        cpu::Frame frame(1);
        frame.box = cpu::Box::cubic(10);
        frame.span(kAtom_x)[0] = 2;
        frame.span(kAtom_fx)[0] = 1;
        cpu::Context context;
        ConvergenceMetrics metrics;
        metrics.max_force = 123;
        context.loop.metrics = &metrics;
        cpu::minimizer::JointIsotropicRelax joint;
        joint.build({context, frame});
        joint.launch(
            {context, frame, slot_of(minimizer::Phase::search_direction), 0});
        frame.meta.get(kStress)[0] = bad;
        for (auto phase :
             {minimizer::Phase::search_direction, minimizer::Phase::line_search,
              minimizer::Phase::convergence_check}) {
            EXPECT_THROW(joint.launch({context, frame, slot_of(phase), 0}),
                         std::runtime_error);
            EXPECT_EQ(frame.span(kAtom_x)[0], 2);
            EXPECT_EQ(frame.box.volume(), 1000);
            EXPECT_EQ(metrics.max_force, 123);
            EXPECT_EQ(joint.pressure(), 0);
        }
    }
}

TEST(JointIsotropicRelax, LaunchRejectsNonfiniteParameterBeforeGeometryChange) {
    using Joint = cpu::minimizer::JointIsotropicRelax;
    for (double Joint::* member :
         {&Joint::P_target, &Joint::atom_step, &Joint::alpha0,
          &Joint::max_scale, &Joint::bulk_mod}) {
        cpu::Frame frame(1);
        frame.box = cpu::Box::cubic(10);
        frame.span(kAtom_x)[0] = 2;
        frame.span(kAtom_fx)[0] = 1;
        cpu::Context context;
        Joint joint;
        joint.build({context, frame});
        joint.launch(
            {context, frame, slot_of(minimizer::Phase::search_direction), 0});
        joint.*member = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW(joint.launch({context, frame,
                                   slot_of(minimizer::Phase::line_search), 0}),
                     std::runtime_error);
        EXPECT_EQ(frame.span(kAtom_x)[0], 2);
        EXPECT_EQ(frame.box.volume(), 1000);
    }
}

TEST(JointIsotropicRelax, BuildRejectsFixedCartesianAtoms) {
    atv_test::minimize::expect_cell_rejects_fixed<
        cpu::minimizer::JointIsotropicRelax>();
}

TEST(JointIsotropicRelax, LaunchRejectsNonfiniteCellStateBeforeRemapping) {
    atv_test::minimize::expect_invalid_cell_state_rejected<
        cpu::minimizer::JointIsotropicRelax>();
}

TEST(JointIsotropicRelax, LaunchMeasuresEnergyChangeFromSecondSample) {
    atv_test::minimize::expect_cell_energy_change<
        cpu::minimizer::JointIsotropicRelax>();
}
