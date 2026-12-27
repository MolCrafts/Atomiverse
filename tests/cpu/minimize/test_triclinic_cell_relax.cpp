/// @file tests/cpu/minimize/test_triclinic_cell_relax.cpp
/// @brief Unit tests of `cpu::minimizer::TriclinicCellRelax`
///        (cpu/minimize/triclinic_cell_relax.h).
#include "atomiverse/cpu/minimize/triclinic_cell_relax.h"
#include "cpu/minimize/optimizer_test_helpers.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
TEST(TriclinicCellRelax, ConstructorRejectsNonfiniteGainOrModulus) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(cpu::minimizer::TriclinicCellRelax(inf, 1),
                 std::invalid_argument);
    EXPECT_THROW(cpu::minimizer::TriclinicCellRelax(1, inf),
                 std::invalid_argument);
}

TEST(TriclinicCellRelax, NameReturnsTriclinicCellRelax) {
    cpu::minimizer::TriclinicCellRelax t(0.02, 1.0);
    EXPECT_EQ(t.name(), "triclinic_cell_relax");
}

TEST(TriclinicCellRelax, BuildRejectsFixedCartesianAtoms) {
    atv_test::minimize::expect_cell_rejects_fixed<
        cpu::minimizer::TriclinicCellRelax>();
}

TEST(TriclinicCellRelax, LaunchHalvesShearBeforeClampingAndMapsAffinely) {
    for (double sign : {-1., 1.}) {
        cpu::Frame frame(1);
        cpu::Context ctx;
        frame.box = cpu::Box::cubic(8);
        auto h = frame.box.cell();
        h(0, 1) = 2;
        frame.box.set_cell(h);
        frame.span(kAtom_x)[0] = 1;
        frame.span(kAtom_y)[0] = 2;
        frame.span(kAtom_z)[0] = 4;
        // Gain 1/128, cap 8/128. xy exceeds the cap only before
        // halving, yz exceeds it even after halving.
        auto& w = frame.meta.get(kStress);
        w = {1, -2, 3, 12 * sign, -8 * sign, 20 * sign};
        cpu::minimizer::TriclinicCellRelax cell(4, 1);
        cell.max_strain = 0.0625;
        cell.build({ctx, frame});
        cell.launch(
            {ctx, frame, slot_of(minimizer::Phase::search_direction), 0});
        EXPECT_EQ(cell.stress_residual(), 0.0625);
        cell.launch({ctx, frame, slot_of(minimizer::Phase::line_search), 0});
        const double map[3][3] = {{129, 6 * sign, -4 * sign},
                                  {6 * sign, 126, 8 * sign},
                                  {-4 * sign, 8 * sign, 131}};
        const double xyz[] = {frame.span(kAtom_x)[0], frame.span(kAtom_y)[0],
                              frame.span(kAtom_z)[0]};
        auto result = frame.box.cell();
        for (int i = 0; i < 3; ++i) {
            const auto& row = map[i];
            EXPECT_EQ(xyz[i], (row[0] + 2 * row[1] + 4 * row[2]) / 128);
            EXPECT_EQ(result(i, 0), row[0] / 16);
            EXPECT_EQ(result(i, 1), (row[0] + 4 * row[1]) / 64);
            EXPECT_EQ(result(i, 2), row[2] / 16);
        }
    }
}

TEST(TriclinicCellRelax, LaunchRejectsInvalidCellStateBeforeRemapping) {
    atv_test::minimize::expect_invalid_cell_state_rejected<
        cpu::minimizer::TriclinicCellRelax>();
}

TEST(TriclinicCellRelax, LaunchRejectsNonfiniteForce) {
    cpu::minimizer::TriclinicCellRelax cell;
    atv_test::minimize::expect_nonfinite_force_rejected(cell);
}

TEST(TriclinicCellRelax, LaunchRejectsInvalidShearBeforeClipping) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(8);
    cpu::Context ctx;
    cpu::minimizer::TriclinicCellRelax cell(512, 1);
    cell.build({ctx, frame});
    auto& w = frame.meta.get(kStress);
    w[3] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cell.launch({ctx, frame,
                              slot_of(minimizer::Phase::search_direction), 0}),
                 std::runtime_error);
    EXPECT_EQ(cell.stress_residual(), 0);
}

TEST(TriclinicCellRelax, LaunchRejectsReversedCellBeforeRemapping) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(8);
    frame.span(kAtom_x)[0] = 2;
    cpu::Context ctx;
    cpu::minimizer::TriclinicCellRelax cell(512, 1);
    cell.max_strain = 2;
    cell.build({ctx, frame});
    frame.meta.get(kStress)[3] = 3;
    cell.launch({ctx, frame, slot_of(minimizer::Phase::search_direction), 0});
    EXPECT_THROW(
        cell.launch({ctx, frame, slot_of(minimizer::Phase::line_search), 0}),
        std::runtime_error);
    EXPECT_EQ(frame.box.volume(), 512);
    EXPECT_EQ(frame.span(kAtom_y)[0], 0);
}
