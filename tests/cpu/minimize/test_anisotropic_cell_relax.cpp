/// @file tests/cpu/minimize/test_anisotropic_cell_relax.cpp
/// @brief Unit tests of `cpu::minimizer::AnisotropicCellRelax`
///        (cpu/minimize/anisotropic_cell_relax.h): axis mask, stress
///        convention, step clamp, guards and published metrics. GPW-driven
///        e2e lives in regressions/gpw/variable-cell/.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"

#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

namespace {

cpu::Frame one_atom_box(double L) {
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0.25 * L;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_atomic_number)[0] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(L);
    return f;
}

} // namespace

TEST(AnisotropicCellRelax, NameReturnsAnisotropicCellRelax) {
    cpu::minimizer::AnisotropicCellRelax a(0.0, 0.05);
    EXPECT_EQ(a.name(), "anisotropic_cell_relax");
}

TEST(AnisotropicCellRelax, LaunchScalesOnlyUnmaskedAxisByIntensiveStress) {
    // relax_x only: the scale step is exactly 1 + alpha0*sxx/bulk_mod;
    // frozen y/z stay
    // bit-identical even though syy/szz are nonzero.
    const double L0 = 10.0;
    auto frame = one_atom_box(L0);

    cpu::Context context;
    cpu::minimizer::AnisotropicCellRelax cell(0.0, /*alpha*/ 0.5);
    cell.bulk_mod = 1.0;
    cell.max_scale = 0.05;
    cell.relax_y = false;
    cell.relax_z = false;
    frame.meta.get(kStress)[0] = 0.02 * frame.box.volume();
    frame.meta.get(kStress)[1] = 0.04 * frame.box.volume();
    frame.meta.get(kStress)[2] = -0.04 * frame.box.volume();
    cell.build({context, frame});
    cell.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    cell.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});

    const double expected = L0 * (1.0 + 0.5 * 0.02 / 1.0); // 10.1, unclamped
    EXPECT_NEAR(frame.box.length(0), expected, 1e-12 * L0);
    EXPECT_EQ(frame.box.length(1), L0); // masked: bit-identical
    EXPECT_EQ(frame.box.length(2), L0);
    // Residual reads the relaxed axis only (0.02), not the masked 0.04.
    EXPECT_NEAR(cell.pressure_residual(), 0.02, 1e-15);
}

TEST(AnisotropicCellRelax, LaunchClampsScaleStepToMaxScale) {
    const double L0 = 10.0;
    auto frame = one_atom_box(L0);

    cpu::Context context;
    cpu::minimizer::AnisotropicCellRelax cell(0.0, /*alpha*/ 1.0);
    cell.bulk_mod = 1.0;
    cell.max_scale = 0.03;
    cell.relax_y = false;
    cell.relax_z = false;
    frame.meta.get(kStress)[0] = -5.0 * frame.box.volume();
    cell.build({context, frame});
    cell.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    cell.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});

    EXPECT_NEAR(frame.box.length(0), L0 * (1.0 - 0.03), 1e-12 * L0);
}

TEST(AnisotropicCellRelax, BuildRejectsAllAxesMasked) {
    auto frame = one_atom_box(10.0);
    cpu::Context context;
    cpu::minimizer::AnisotropicCellRelax cell(0.0, 0.05);
    cell.relax_x = cell.relax_y = cell.relax_z = false;
    EXPECT_THROW(cell.build({context, frame}), std::invalid_argument);
}

TEST(AnisotropicCellRelax,
     LaunchRejectsNonfinitePressureOrParameterBeforeGeometryChange) {
    for (bool bad_pressure : {false, true}) {
        for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
            auto frame = one_atom_box(10);
            cpu::Context context;
            ConvergenceMetrics metrics;
            metrics.max_displacement = 123;
            context.loop.metrics = &metrics;
            cpu::minimizer::AnisotropicCellRelax cell;
            cell.build({context, frame});
            cell.launch({context, frame,
                         slot_of(minimizer::Phase::search_direction), 0});
            if (bad_pressure)
                frame.meta.get(kStress)[0] = bad;
            else
                cell.alpha0 = bad;
            for (auto phase : {minimizer::Phase::search_direction,
                               minimizer::Phase::line_search,
                               minimizer::Phase::convergence_check}) {
                EXPECT_THROW(cell.launch({context, frame, slot_of(phase), 0}),
                             std::runtime_error);
                EXPECT_EQ(frame.span(kAtom_x)[0], 2.5);
                EXPECT_EQ(frame.box.volume(), 1000);
                EXPECT_EQ(metrics.max_displacement, 123);
                EXPECT_EQ(cell.pressure(), 0);
            }
        }
    }
}

TEST(AnisotropicCellRelax,
     LaunchPublishesPhysicalMetricsAndInvalidatesNeighbors) {
    auto frame = one_atom_box(10);
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_y)[0] = 3;
    frame.span(kAtom_z)[0] = 4;
    frame.span(kAtom_fx)[0] = 3;
    frame.span(kAtom_fy)[0] = 4;
    frame.meta.get(kStress)[0] = 1000;
    frame.meta.get(kStress)[1] = -1000;
    frame.meta.get(kStress)[2] = 9000;
    cpu::Context context;
    context.md.reneighbor = false;
    ConvergenceMetrics metrics;
    context.loop.metrics = &metrics;
    cpu::minimizer::AnisotropicCellRelax cell;
    cell.relax_z = false;
    cell.build({context, frame});
    cell.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    cell.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});
    cell.launch(
        {context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_NEAR(frame.span(kAtom_x)[0], 2.1, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_y)[0], 2.85, 1e-14);
    EXPECT_EQ(frame.span(kAtom_z)[0], 4);
    EXPECT_NEAR(frame.box.length(0), 10.5, 1e-14);
    EXPECT_NEAR(frame.box.length(1), 9.5, 1e-14);
    EXPECT_EQ(frame.box.length(2), 10);
    EXPECT_TRUE(context.md.reneighbor);
    EXPECT_EQ(metrics.max_force, 5);
    EXPECT_NEAR(metrics.rms_force, 5 / std::sqrt(3.0), 1e-14);
    EXPECT_NEAR(metrics.max_displacement, 0.15, 1e-14);
    EXPECT_NEAR(metrics.rms_displacement, std::sqrt(0.0325 / 3), 1e-14);
    EXPECT_TRUE(metrics.has_displacement);
}

TEST(AnisotropicCellRelax, LaunchRejectsTriclinicCellBeforeAffineUpdate) {
    auto frame = one_atom_box(10);
    Mat3 cell = Mat3::diagonal(10, 10, 10);
    cell(0, 1) = 1;
    frame.box = cpu::Box(cell);
    cpu::Context context;
    cpu::minimizer::AnisotropicCellRelax optimizer;
    optimizer.build({context, frame});
    EXPECT_THROW(optimizer.launch({context, frame,
                                   slot_of(minimizer::Phase::line_search), 0}),
                 std::runtime_error);
    EXPECT_EQ(frame.span(kAtom_x)[0], 2.5);
    EXPECT_EQ(frame.box.volume(), 1000);
}

TEST(AnisotropicCellRelax, BuildRejectsFixedCartesianAtoms) {
    atv_test::minimize::expect_cell_rejects_fixed<
        cpu::minimizer::AnisotropicCellRelax>();
}

TEST(AnisotropicCellRelax, LaunchRejectsNonfiniteForcesBeforeUpdate) {
    cpu::minimizer::AnisotropicCellRelax cell;
    atv_test::minimize::expect_nonfinite_force_rejected(cell);
}

TEST(AnisotropicCellRelax, LaunchRejectsNonfiniteCellStateBeforeRemapping) {
    atv_test::minimize::expect_invalid_cell_state_rejected<
        cpu::minimizer::AnisotropicCellRelax>();
}

TEST(AnisotropicCellRelax, LaunchMeasuresEnergyChangeFromSecondSample) {
    atv_test::minimize::expect_cell_energy_change<
        cpu::minimizer::AnisotropicCellRelax>();
}
