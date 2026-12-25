/// @file tests/cpu/minimize/test_triclinic_cell_relax.cpp
/// @brief Unit tests of `cpu::minimizer::TriclinicCellRelax`
///        (cpu/minimize/triclinic_cell_relax.h).
#include "atomiverse/cpu/minimize/triclinic_cell_relax.h"
#include "cpu/minimize/optimizer_test_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
TEST(TriclinicCellRelax, NameReturnsTriclinicCellRelax) {
    cpu::minimizer::TriclinicCellRelax t(0.02, 1.0);
    EXPECT_EQ(t.name(), "triclinic_cell_relax");
}

TEST(TriclinicCellRelax, BuildRejectsFixedCartesianAtoms) {
    atv_test::minimize::expect_cell_rejects_fixed<
        cpu::minimizer::TriclinicCellRelax>();
}
