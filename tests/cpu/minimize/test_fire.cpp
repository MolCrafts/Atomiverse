/// @file tests/cpu/minimize/test_fire.cpp
/// @brief Unit tests of `cpu::minimizer::FIRE` (cpu/minimize/fire.h): the
///        step, guards and published metrics of `launch()`.
///
/// The checks shared with the other optimizers are written once in
/// `optimizer_test_helpers.h`.

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/fire.h"

#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

namespace opt_test = atv_test::minimize;

namespace {
class FIRE : public ::testing::Test {
  protected:
    cpu::Frame frame{2};
    cpu::Context context;
    ConvergenceMetrics metrics;
    cpu::minimizer::FIRE fire;

    void SetUp() override {
        frame.box = cpu::Box::cubic(40);
        context.loop.metrics = &metrics;
        fire.dt0 = 1;
        fire.dt_max = 1.5;
        fire.n_min = 1;
        fire.f_inc = 2;
        fire.alpha0 = 0.5;
        fire.f_alpha = 0.5;
        fire.max_step = 0;
        fire.build({context, frame});
    }

    void move() {
        fire.launch(
            {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    }

    void measure(double energy) {
        frame.meta.get(kEnergy) = energy;
        fire.launch(
            {context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    }
};
} // namespace

TEST_F(FIRE, LaunchGrowsOnlyAfterThresholdAndSaturatesTimestep) {
    frame.span(kAtom_fx)[0] = 1;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 1);
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 3);
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 8.25);
    frame.span(kAtom_fx)[0] = -2;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 7.125);
}

TEST_F(FIRE, LaunchMixesAcrossAtomsBeforeDecayingAlpha) {
    fire.n_min = 0;
    frame.span(kAtom_fx)[0] = 5;
    move();
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[1] = 4;
    move();
    // Equal global norms. Mix (5,0) and (3,4) into (4,2), then kick.
    EXPECT_EQ(frame.span(kAtom_x)[0], 17.75);
    EXPECT_EQ(frame.span(kAtom_y)[1], 12);
    // Swap the components of (8.5, 8). This mix must use the decayed 1/4.
    frame.span(kAtom_fx)[0] = 8;
    frame.span(kAtom_fy)[1] = 8.5;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 48.3125);
    EXPECT_EQ(frame.span(kAtom_y)[1], 43.3125);
}

TEST_F(FIRE, LaunchResetsMovingStateAtExactlyZeroPower) {
    frame.span(kAtom_fx)[0] = 1;
    move();
    frame.span(kAtom_fx)[0] = 0;
    frame.span(kAtom_fz)[0] = 2;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 1);
    EXPECT_EQ(frame.span(kAtom_z)[0], 0.5);
}

TEST_F(FIRE, LaunchCapsEachVectorWithoutClippingInertiaOrFrameVelocity) {
    fire.max_step = 2.5;
    frame.span(kAtom_vx)[0] = 9;
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[0] = 4;
    frame.span(kAtom_fz)[1] = 1;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 1.5);
    EXPECT_EQ(frame.span(kAtom_y)[0], 2);
    EXPECT_EQ(frame.span(kAtom_z)[1], 1);
    fire.max_step = 0;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 7.5);
    EXPECT_EQ(frame.span(kAtom_y)[0], 10);
    EXPECT_EQ(frame.span(kAtom_vx)[0], 9);
}

TEST_F(FIRE, LaunchMeasuresAtomicForceAndComponentDisplacement) {
    measure(8);
    EXPECT_FALSE(metrics.has_displacement);
    EXPECT_EQ(metrics.energy_change, 1e30);
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[0] = 4;
    move();
    frame.span(kAtom_fz)[1] = 2;
    measure(5);
    EXPECT_TRUE(metrics.has_displacement);
    EXPECT_EQ(metrics.energy, 5);
    EXPECT_EQ(metrics.energy_change, 3);
    EXPECT_EQ(metrics.max_force, 5);
    EXPECT_DOUBLE_EQ(metrics.rms_force, std::sqrt(29.0 / 6));
    EXPECT_EQ(metrics.max_displacement, 4);
    EXPECT_DOUBLE_EQ(metrics.rms_displacement, std::sqrt(25.0 / 6));
}

TEST_F(FIRE, LaunchRejectsNonfiniteForceBeforeCoordinatesOrMetricsChange) {
    opt_test::expect_nonfinite_force_rejected(fire);
}

TEST_F(FIRE, LaunchReportsNoEnergyDifferenceOnFirstMeasurement) {
    opt_test::expect_first_measurement_has_no_energy_difference(fire);
}

TEST_F(FIRE, LaunchTreatsThresholdSpeedAsColdEvenWithPositivePower) {
    fire.n_min = 0;
    frame.span(kAtom_fx)[0] = 1e-30;
    move();
    frame.span(kAtom_fx)[0] = 1;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 1);
}

TEST_F(FIRE, LaunchSkipsMixAtThresholdForce) {
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[0] = 4;
    move();
    frame.span(kAtom_fx)[0] = 1e-30;
    frame.span(kAtom_fy)[0] = 0;
    move();
    EXPECT_EQ(frame.span(kAtom_x)[0], 6);
    EXPECT_EQ(frame.span(kAtom_y)[0], 8);
}

TEST_F(FIRE, LaunchProjectsFixedRowsAndNormalizesByMobileCount) {
    opt_test::expect_projected_step<cpu::minimizer::FIRE>();
}

TEST_F(FIRE, LaunchExcludesAnchorReactionFromSecondMix) {
    frame.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
    frame.span(minimizer::kAtomFixed)[0] = 1;
    frame.span(minimizer::kAtomFixed)[1] = 0;
    fire.dt0 = 0.5;
    fire.build({context, frame});
    frame.span(kAtom_x)[1] = 2;
    frame.span(kAtom_fx)[0] = 2;
    frame.span(kAtom_fx)[1] = -2;
    move();
    ASSERT_EQ(frame.span(kAtom_x)[1], 1.5);
    frame.span(kAtom_fx)[0] = 1.5;
    frame.span(kAtom_fx)[1] = -1.5;
    move();
    // Aligned mobile inertia stays at -1 during mixing, then receives -0.75.
    EXPECT_EQ(frame.span(kAtom_x)[1], 0.625);
    EXPECT_EQ(frame.span(kAtom_x)[0], 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 1.5);
}
