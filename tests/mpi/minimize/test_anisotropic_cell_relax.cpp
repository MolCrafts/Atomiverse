/// @file tests/mpi/minimize/test_anisotropic_cell_relax.cpp
/// @brief Multi-rank tests of `cpu::minimizer::AnisotropicCellRelax`: a bad
///        rank (bad pressure / parameter, fully masked axes) fails every
///        rank, and a cell step scales owned rows only. Runs at N=2 and N=4.

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"
#include "mpi/minimize/rank_collective_helpers.h"

using namespace ATV;

TEST(AnisotropicCellRelax, BuildFailsEveryRankWhenOneRankMasksEveryAxis) {
    atv_test::minimize::WorldContext w;
    auto& context = w.context;
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    cpu::minimizer::AnisotropicCellRelax optimizer;
    if (context.mpi_rank == 0)
        optimizer.relax_x = optimizer.relax_y = optimizer.relax_z = false;
    EXPECT_THROW(optimizer.build({context, frame}), std::invalid_argument);
}

TEST(AnisotropicCellRelax,
     LaunchRejectsCellStepOnOneRanksBadPressureOrParameter) {
    atv_test::minimize::expect_one_bad_pressure_or_parameter_rejects_cell_step<
        cpu::minimizer::AnisotropicCellRelax>();
}

TEST(AnisotropicCellRelax, LaunchScalesOwnedRowsAndInvalidatesHalo) {
    atv_test::minimize::
        expect_cell_scaling_preserves_ghosts_and_invalidates_halo<
            cpu::minimizer::AnisotropicCellRelax>();
}
