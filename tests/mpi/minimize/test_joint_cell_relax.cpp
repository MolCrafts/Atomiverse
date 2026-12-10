/// @file tests/mpi/minimize/test_joint_cell_relax.cpp
/// @brief Multi-rank tests of `cpu::minimizer::JointIsotropicRelax`: owned
///        rows with globally normalized metrics, and one bad rank failing
///        every rank. Runs at N=2 and N=4.

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/minimize/joint_cell_relax.h"
#include "mpi/minimize/rank_collective_helpers.h"

using namespace ATV;

// One owned row per rank with force (rank + 1) and a NaN-force ghost: the
// step moves only owned rows, and max / rms force are normalized over the
// global owner count.
TEST(JointIsotropicRelax, LaunchUsesOwnedRowsAndGlobalNormalization) {
    atv_test::minimize::WorldContext w;
    auto& context = w.context;
    cpu::Frame frame(2);
    frame.set_nlocal(1);
    frame.set_nghost(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_fx)[0] = context.mpi_rank + 1;
    frame.span(kAtom_x)[1] = 91;
    frame.span(kAtom_fx)[1] = std::numeric_limits<double>::quiet_NaN();
    ConvergenceMetrics metrics;
    context.loop.metrics = &metrics;
    cpu::minimizer::JointIsotropicRelax joint(0, 0.1);
    joint.build({context, frame});
    joint.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    joint.launch({context, frame, slot_of(minimizer::Phase::line_search), 0});
    joint.launch(
        {context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    const double ranks = context.mpi_size;
    EXPECT_NEAR(frame.span(kAtom_x)[0], 0.1 * (context.mpi_rank + 1) / ranks,
                1e-14);
    EXPECT_EQ(frame.span(kAtom_x)[1], 91);
    EXPECT_EQ(metrics.max_force, ranks);
    EXPECT_NEAR(metrics.rms_force,
                std::sqrt((ranks + 1) * (2 * ranks + 1) / 18), 1e-14);
    EXPECT_NEAR(metrics.max_displacement, 0.1, 1e-14);
}

TEST(JointIsotropicRelax, LaunchFailsEveryRankOnOneRanksNonfiniteForce) {
    atv_test::minimize::expect_one_bad_force_fails_every_rank<
        cpu::minimizer::JointIsotropicRelax>();
}

TEST(JointIsotropicRelax,
     LaunchRejectsCellStepOnOneRanksBadPressureOrParameter) {
    atv_test::minimize::expect_one_bad_pressure_or_parameter_rejects_cell_step<
        cpu::minimizer::JointIsotropicRelax>();
}

TEST(JointIsotropicRelax, LaunchScalesOwnedRowsAndInvalidatesHalo) {
    atv_test::minimize::
        expect_cell_scaling_preserves_ghosts_and_invalidates_halo<
            cpu::minimizer::JointIsotropicRelax>();
}
