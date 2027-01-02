/// @file tests/cpu/observe/test_msd.cpp
/// @brief Unit tests of the `ATV::MSD` observer (cpu/observe/msd.h): snapshot
///        packing into the molpy MSD accumulator and the Einstein
///        composition D = LinearFit slope / (2·3) at finalize.
///
/// The molpy wrappers it streams into (`cpu::compute::MSD`, `LinearFit`) are
/// tested in test_trajectory_metrics.cpp.

#include "atomiverse/cpu/observe/msd.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace
{
/// @brief Two atoms moving +a along x and +b along y per captured frame.
struct BallisticFrame
{
    std::vector<std::int64_t> tag{1, 2};
    std::vector<double> x, y, z;
    ATV::cpu::FrameSnapshot snap;
    BallisticFrame(double a, double b, int t, double box) : x{a * t, 0.0}, y{0.0, b * t}, z{0.0, 0.0}
    {
        snap.step = t;
        snap.n_owned = 2;
        snap.tag = tag;
        snap.box = ATV::cpu::Box::cubic(box);
        snap.x = x;
        snap.y = y;
        snap.z = z;
    }
};
} // namespace

// The observer streams blocked x|y|z + cell into molpy and composes
// D = LinearFit slope / (2·3); for MSD = c·i² the slope over consecutive lags
// s..e is c·(s + e)/dt (see LinearFit.ComputeFitsLineOverRequestedWindow in
// test_trajectory_metrics.cpp).
TEST(MSD, FinalizeComputesCurveAndEinsteinDiffusionFromSnapshots)
{
    const double a = 1.0;
    const double b = 2.0;
    const double dt = 2.0;
    const double c = (a * a + b * b) / 2.0;
    const int window = 4;
    const int n_frames = 7;

    ATV::MSD msd{dt, /*freq=*/0, window};
    for (int t = 0; t < n_frames; ++t)
        msd.on_snapshot(BallisticFrame(a, b, t, /*box=*/100.0).snap);
    msd.finalize();

    EXPECT_EQ(msd.n_frames(), n_frames);
    const std::vector<double>& curve = msd.curve();
    ASSERT_EQ(curve.size(), static_cast<std::size_t>(window + 1));
    for (int t = 0; t <= window; ++t)
        EXPECT_NEAR(curve[t], c * t * t, 1e-9) << "lag " << t;
    EXPECT_EQ(msd.lag_times(), (std::vector<double>{0, 2, 4, 6, 8}));

    // The 20-80 % window rounds to lags 1..3 for a maximum lag of 4.
    EXPECT_NEAR(msd.diffusion(), c * (1 + 3) / dt / (2.0 * 3), 1e-9);
}

TEST(MSD, CurveNamesWhyThereIsNoResult)
{
    ATV::MSD msd{/*dt=*/1.0, /*freq=*/0, /*window=*/5};
    for (int t = 0; t < 3; ++t)
        msd.on_snapshot(BallisticFrame(1.0, 2.0, t, 100.0).snap);
    EXPECT_THROW((void)msd.curve(), std::logic_error); // the run has not ended
    msd.finalize();
    EXPECT_THROW((void)msd.curve(), std::runtime_error); // 3 frames, 6 needed
    EXPECT_THROW((void)msd.diffusion(), std::runtime_error);
}

// A step longer than half the cell height is a wrapped trajectory. The error stops the run.
TEST(MSD, OnSnapshotRejectsWrappedStep)
{
    ATV::MSD msd{/*dt=*/1.0, /*freq=*/0, /*window=*/1};
    msd.on_snapshot(BallisticFrame(1.0, 2.0, 0, /*box=*/10.0).snap);
    EXPECT_THROW(msd.on_snapshot(BallisticFrame(6.0, 0.0, 1, /*box=*/10.0).snap), std::exception); // 6 Å > 5
}

TEST(MSD, ConstructorRejectsNonPositiveDtOrWindow)
{
    EXPECT_THROW((ATV::MSD{0.0, 0, 4}), std::invalid_argument);
    EXPECT_THROW((ATV::MSD{1.0, 0, 0}), std::invalid_argument);
}

TEST(MSD, ConstructorRejectsNonfiniteInterval)
{
    EXPECT_THROW(ATV::MSD{std::numeric_limits<double>::infinity()}, std::invalid_argument);
    EXPECT_THROW(ATV::MSD{std::numeric_limits<double>::quiet_NaN()}, std::invalid_argument);
}

TEST(MSD, FinalizeRejectsGapAfterEnoughFramesForFit)
{
    ATV::MSD msd{0.5, 2, 4};
    for (int step = 0; step <= 8; step += 2)
        msd.on_snapshot(BallisticFrame(1, 2, step, 100).snap);
    EXPECT_THROW(msd.on_snapshot(BallisticFrame(1, 2, 12, 100).snap), std::runtime_error);
    msd.finalize();
    EXPECT_THROW((void)msd.curve(), std::runtime_error);
    EXPECT_THROW((void)msd.lag_times(), std::runtime_error);
    EXPECT_THROW((void)msd.diffusion(), std::runtime_error);
}
