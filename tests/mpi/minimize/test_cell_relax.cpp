/// @file tests/mpi/minimize/test_cell_relax.cpp
/// @brief Multi-rank tests of `cpu::minimizer::IsotropicCellRelax`: one bad
///        rank rejects the cell step everywhere, and a cell step scales owned
///        rows only. Runs at N=2 and N=4.

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/cell_relax.h"
#include "mpi/minimize/rank_collective_helpers.h"

using namespace ATV;

TEST(IsotropicCellRelax,
     LaunchRejectsCellStepOnOneRanksBadPressureOrParameter) {
    atv_test::minimize::expect_one_bad_pressure_or_parameter_rejects_cell_step<
        cpu::minimizer::IsotropicCellRelax>();
}

TEST(IsotropicCellRelax, LaunchScalesOwnedRowsAndInvalidatesHalo) {
    atv_test::minimize::
        expect_cell_scaling_preserves_ghosts_and_invalidates_halo<
            cpu::minimizer::IsotropicCellRelax>();
}
