/// @file tests/cpu/minimize/test_trajectory_writer.cpp
/// @brief Unit tests of `cpu::minimizer::TrajectoryWriter`
///        (cpu/minimize/trajectory_writer.h): the LAMMPS `minimize` dump
///        step convention of its `setup_output` / `launch` / `final_output`
///        hooks, bound in a minimization.
///
/// Fixture, oracles and the convention itself: `minimize_output_helpers.h`.

#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/trajectory_writer.h"

#include "cpu/minimize/minimize_output_helpers.h"

using namespace ATV;

namespace mo = atv_test::minimize_output;

// Stopped by a criterion after 7 iterations at stride 3: the initial
// geometry, iterations 3 and 6, and the final iteration 7 off cadence.
TEST(TrajectoryWriter, FinalOutputWritesTheFinalStateOffCadenceAfterEarlyStop) {
    const std::string path = mo::fresh_tmp("atv_min_traj_stop.xyz");
    {
        cpu::Frame frame = mo::make_frame();
        cpu::minimizer::Minimize opt;
        mo::mount(opt);
        opt.add_criterion(mo::StopAfter{7});
        opt.on(minimizer::Phase::end_of_step)
            .add(cpu::minimizer::TrajectoryWriter{path, 3});
        opt.build();
        EXPECT_EQ(opt.run(frame, 50), 7);
        const auto frames = mo::read_xyz(path);
        EXPECT_EQ(mo::steps_of(frames), (std::vector<long long>{0, 3, 6, 7}));
        for (const auto& f : frames) {
            SCOPED_TRACE("step " + std::to_string(f.step));
            mo::expect_positions_are(f.pos,
                                     mo::state_after(static_cast<int>(f.step)));
        }
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// The budget runs out (LAMMPS MAXITER): no forced final write, and a final
// iteration on cadence is written once.
TEST(TrajectoryWriter, LaunchWritesOnCadenceOnlyWhenBudgetIsExhausted) {
    for (const auto& [stride, want] :
         {std::pair<int, std::vector<long long>>{4, {0, 4}},
          std::pair<int, std::vector<long long>>{3, {0, 3, 6}}}) {
        SCOPED_TRACE("stride " + std::to_string(stride));
        const std::string path = mo::fresh_tmp("atv_min_traj_budget.xyz");
        cpu::Frame frame = mo::make_frame();
        cpu::minimizer::Minimize opt;
        mo::mount(opt);
        opt.on(minimizer::Phase::end_of_step)
            .add(cpu::minimizer::TrajectoryWriter{path, stride});
        opt.build();
        EXPECT_EQ(opt.run(frame, 6), 6);
        const auto frames = mo::read_xyz(path);
        EXPECT_EQ(mo::steps_of(frames), want);
        for (const auto& f : frames)
            mo::expect_positions_are(f.pos,
                                     mo::state_after(static_cast<int>(f.step)));
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}
