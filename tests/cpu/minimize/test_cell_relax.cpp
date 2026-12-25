/// @file tests/cpu/minimize/test_cell_relax.cpp
/// @brief Unit tests of `cpu::minimizer::IsotropicCellRelax`
///        (cpu/minimize/cell_relax.h): the guards of `launch()`, the affine
///        cell step and the metrics it publishes.

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/cell_relax.h"

#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

TEST(IsotropicCellRelax,
     LaunchRejectsNonfinitePressureOrParameterBeforeGeometryChange) {
    for (bool bad_pressure : {false, true}) {
        for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
            cpu::Frame frame(1);
            frame.box = cpu::Box::cubic(10);
            frame.span(kAtom_x)[0] = 2;
            cpu::Context context;
            ConvergenceMetrics metrics;
            metrics.max_displacement = 123;
            context.loop.metrics = &metrics;
            cpu::minimizer::IsotropicCellRelax cell;
            cell.build({context, frame});
            cell.launch({context, frame,
                         slot_of(minimizer::Phase::search_direction), 0});
            if (bad_pressure)
                frame.meta.get(kStress)[0] = bad;
            else
                cell.bulk_mod = bad;
            for (auto phase : {minimizer::Phase::search_direction,
                               minimizer::Phase::line_search,
                               minimizer::Phase::convergence_check}) {
                EXPECT_THROW(cell.launch({context, frame, slot_of(phase), 0}),
                             std::runtime_error);
                EXPECT_EQ(frame.span(kAtom_x)[0], 2);
                EXPECT_EQ(frame.box.volume(), 1000);
                EXPECT_EQ(metrics.max_displacement, 123);
                EXPECT_EQ(cell.pressure(), 0);
            }
        }
    }
}

TEST(IsotropicCellRelax, LaunchRejectsNonfiniteForceBeforeUpdatingState) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 2;
    cpu::Context context;
    ConvergenceMetrics metrics;
    metrics.max_force = 123;
    context.loop.metrics = &metrics;
    cpu::minimizer::IsotropicCellRelax cell;
    atv_test::minimize::expect_nonfinite_force_rejected(cell);
    cell.build({context, frame});
    cell.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    frame.meta.get(kStress)[0] = 3000;
    frame.span(kAtom_fx)[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cell.launch({context, frame,
                              slot_of(minimizer::Phase::convergence_check), 0}),
                 std::runtime_error);
    EXPECT_EQ(cell.pressure(), 0);
    EXPECT_EQ(cell.pressure_residual(), 0);
    EXPECT_EQ(metrics.max_force, 123);
    EXPECT_EQ(frame.span(kAtom_x)[0], 2);
    EXPECT_EQ(frame.box.volume(), 1000);
}

TEST(IsotropicCellRelax,
     LaunchPublishesPhysicalMetricsAndInvalidatesNeighbors) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_y)[0] = 3;
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[0] = 4;
    frame.meta.get(kStress)[0] = 3000; // P=1, scale=1.05.
    cpu::Context context;
    context.md.reneighbor = false;
    ConvergenceMetrics metrics;
    context.loop.metrics = &metrics;
    cpu::minimizer::IsotropicCellRelax cell;
    cell.build({context, frame});
    cell.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    cell.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});
    cell.launch(
        {context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_NEAR(frame.span(kAtom_x)[0], 2.1, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_y)[0], 3.15, 1e-14);
    EXPECT_NEAR(frame.box.length(0), 10.5, 1e-14);
    EXPECT_TRUE(context.md.reneighbor);
    EXPECT_EQ(metrics.max_force, 5);
    EXPECT_NEAR(metrics.rms_force, 5 / std::sqrt(3.0), 1e-14);
    EXPECT_NEAR(metrics.max_displacement, 0.15, 1e-14);
    EXPECT_NEAR(metrics.rms_displacement, std::sqrt(0.0325 / 3), 1e-14);
    EXPECT_TRUE(metrics.has_displacement);
    EXPECT_NEAR(cell.pressure(), 1000 / frame.box.volume(), 1e-14);
}

TEST(IsotropicCellRelax, BuildRejectsFixedCartesianAtoms) {
    atv_test::minimize::expect_cell_rejects_fixed<
        cpu::minimizer::IsotropicCellRelax>();
}

TEST(IsotropicCellRelax, LaunchRejectsNonfiniteCellStateBeforeRemapping) {
    atv_test::minimize::expect_invalid_cell_state_rejected<
        cpu::minimizer::IsotropicCellRelax>();
}

TEST(IsotropicCellRelax, LaunchMeasuresEnergyChangeFromSecondSample) {
    atv_test::minimize::expect_cell_energy_change<
        cpu::minimizer::IsotropicCellRelax>();
}
