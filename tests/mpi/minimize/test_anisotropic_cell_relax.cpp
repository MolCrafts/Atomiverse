/// @file tests/mpi/minimize/test_anisotropic_cell_relax.cpp
/// @brief Multi-rank tests of `cpu::minimizer::AnisotropicCellRelax`: a bad
///        rank (bad pressure) fails every
///        rank, and a cell step scales owned rows only. Runs at N=2 and N=4.

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"
#include "mpi/minimize/rank_collective_helpers.h"

using namespace ATV;

TEST(AnisotropicCellRelax, LaunchRejectsCellStepOnOneRanksBadPressure)
{
    atv_test::minimize::expect_one_bad_pressure_rejects_cell_step<cpu::minimizer::AnisotropicCellRelax>();
}

TEST(AnisotropicCellRelax, LaunchScalesOwnedRowsAndInvalidatesHalo)
{
    atv_test::minimize::expect_cell_scaling_preserves_ghosts_and_invalidates_halo<
        cpu::minimizer::AnisotropicCellRelax>();
}
