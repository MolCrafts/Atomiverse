/// @file tests/cuda/record/test_recorder.cu
/// @brief Unit tests of `cuda::XyzRecorder` (cuda/record/recorder.cuh): the
///        LAMMPS output step convention of its XYZ frames — a frame labelled
///        `s` is the state after `s` steps, and a continued run writes its
///        boundary step once. See step_convention_helpers.h.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "atomiverse/cuda/record/recorder.cuh"

#include "cuda/record/step_convention_helpers.h"

using namespace ATV;
using namespace atv_test::record;

// A fresh 6-step run at every 3 writes the states after 0, 3 and 6 steps.
TEST(XyzRecorder, ConsumeWritesStatesAfterZeroThroughNSteps)
{
    expect_oracle_separates_consecutive_steps();
    const std::string path = atv_test::fresh_tmp_store("atv_cuda_xyz_steps.xyz");
    {
        cpu::Frame frame = make_frame();
        cuda::md::MD sim;
        mount_cuda_lj(sim);
        sim.on(md::Phase::end_of_step).add(cuda::XyzRecorder{path, 3}, +10);
        sim.build();
        sim.run(frame, 6);
    } // teardown drains the callbacks
    const auto frames = read_xyz(path);
    ASSERT_EQ(frames.size(), 3u);
    const int want[] = {0, 3, 6};
    for (std::size_t f = 0; f < frames.size(); ++f)
    {
        SCOPED_TRACE("frame " + std::to_string(f));
        expect_positions_are(frames[f], cuda_state_after(want[f]));
    }
    atv_test::remove_store(path);
}

// Continued runs: the boundary state is written once (LAMMPS `last_dump`).
TEST(XyzRecorder, ConsumeWritesContinuedRunBoundaryStepOnce)
{
    const std::string path = atv_test::fresh_tmp_store("atv_cuda_xyz_continued.xyz");
    {
        cpu::Frame frame = make_frame();
        cuda::md::MD sim;
        mount_cuda_lj(sim);
        sim.on(md::Phase::end_of_step).add(cuda::XyzRecorder{path, 2}, +10);
        sim.build();
        sim.run(frame, 4); // 0, 2, 4
        sim.run(frame, 4); // (4 already written), 6, 8
    }
    const auto frames = read_xyz(path);
    ASSERT_EQ(frames.size(), 5u);
    for (std::size_t f = 0; f < frames.size(); ++f)
    {
        SCOPED_TRACE("frame " + std::to_string(f));
        expect_positions_are(frames[f], cuda_state_after(static_cast<int>(2 * f)));
    }
    atv_test::remove_store(path);
}
