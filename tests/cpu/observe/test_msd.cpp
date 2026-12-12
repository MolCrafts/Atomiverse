/// @file tests/cpu/observe/test_msd.cpp
/// @brief Unit tests of the `ATV::MSD` observer (cpu/observe/msd.h): snapshot
///        packing into the molpy MSD accumulator and the Einstein
///        composition D = LinearFit slope / (2·3) at finalize.
///
/// The molpy wrappers it streams into (`cpu::compute::MSD`, `LinearFit`) are
/// tested in test_trajectory_metrics.cpp.

#include "atomiverse/cpu/observe/msd.h"
#include "atomiverse/cpu/observe/trajectory_metrics.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using ATV::cpu::compute::LinearFit;

namespace {
// Two atoms with known linear displacement: atom 0 moves +a per frame along x,
// atom 1 moves +b per frame along y. One frame, blocked x|y|z.
std::vector<double> ballistic_frame(double a, double b, int t) {
    return {a * t, 0.0, 0.0, b * t, 0.0, 0.0};
}

// The MSD curve of `n_frames` ballistic frames `dt` apart.
ATV::cpu::compute::TimeCorrelation
ballistic_curve(const ATV::cpu::compute::MSD& msd, double a, double b,
                int n_frames, double dt) {
    auto acc = msd.accumulator();
    for (int t = 0; t < n_frames; ++t)
        acc.push(ballistic_frame(a, b, t), dt);
    return acc.finish();
}

/// @brief Storage behind one hand-built snapshot view.
struct BallisticFrame {
    std::vector<std::int64_t> tag{1, 2};
    std::vector<double> x, y, z;
    ATV::cpu::FrameSnapshot snap;
    BallisticFrame(double a, double b, int t, double box)
        : x{a * t, 0.0}, y{0.0, b * t}, z{0.0, 0.0} {
        snap.step = t;
        snap.n_owned = 2;
        snap.tag = tag;
        snap.box = ATV::cpu::Box::cubic(box);
        snap.x = x;
        snap.y = y;
        snap.z = z;
    }
};

std::string scratch_path(const char* name) {
    return (std::filesystem::temp_directory_path() / name).string();
}
} // namespace

// The observer streams blocked x|y|z + cell into molpy and composes
// D = LinearFit slope / (2·3); for MSD = c·i² the slope over consecutive lags
// s..e is c·(s + e)/dt (see LinearFit.ComputeFitsLineOverRequestedWindow in
// test_trajectory_metrics.cpp).
TEST(MSD, FinalizeComputesCurveAndEinsteinDiffusionFromSnapshots) {
    const double a = 1.0, b = 2.0, dt = 2.0, c = (a * a + b * b) / 2.0;
    const int window = 4, n_frames = 7;
    const std::string out = scratch_path("atv_test_msd_observer.dat");
    std::filesystem::remove(out);

    ATV::MSD msd{dt, /*freq=*/0, out, window};
    for (int t = 0; t < n_frames; ++t)
        msd.on_snapshot(BallisticFrame(a, b, t, /*box=*/100.0).snap);
    msd.finalize();

    EXPECT_EQ(msd.n_frames(), n_frames);
    const std::vector<double>& curve = msd.curve();
    ASSERT_EQ(curve.size(), static_cast<std::size_t>(window + 1));
    for (int t = 0; t <= window; ++t)
        EXPECT_NEAR(curve[t], c * t * t, 1e-9) << "lag " << t;

    const auto fit = LinearFit{0.2, 0.8}.compute(
        ballistic_curve(ATV::cpu::compute::MSD{window}, a, b, n_frames, dt));
    EXPECT_NEAR(msd.diffusion(),
                c * (fit.fit_start + fit.fit_end) / dt / (2.0 * 3), 1e-9);
    EXPECT_TRUE(std::filesystem::exists(out));
    std::filesystem::remove(out);
}

// Fewer than window + 1 frames: molpy refuses the unresolved lags, so the
// observer writes nothing and leaves curve empty / D NaN (finalize never
// throws — it runs on the Runtime's shutdown path).
TEST(MSD, FinalizeWritesNothingForTooShortRun) {
    const std::string out = scratch_path("atv_test_msd_observer_short.dat");
    std::filesystem::remove(out);
    ATV::MSD msd{/*dt=*/1.0, /*freq=*/0, out, /*window=*/5};
    for (int t = 0; t < 3; ++t)
        msd.on_snapshot(BallisticFrame(1.0, 2.0, t, 100.0).snap);
    EXPECT_NO_THROW(msd.finalize());
    EXPECT_TRUE(msd.curve().empty());
    EXPECT_TRUE(std::isnan(msd.diffusion()));
    EXPECT_FALSE(std::filesystem::exists(out));
}

// A step longer than half the cell height is a wrapped trajectory: molpy
// refuses that snapshot and the observer counts only accepted frames.
TEST(MSD, OnSnapshotSkipsWrappedStep) {
    ATV::MSD msd{/*dt=*/1.0, /*freq=*/0, "unused_msd.dat", /*window=*/1};
    msd.on_snapshot(BallisticFrame(1.0, 2.0, 0, /*box=*/10.0).snap);
    msd.on_snapshot(BallisticFrame(6.0, 0.0, 1, /*box=*/10.0).snap); // 6 Å > 5
    EXPECT_EQ(msd.n_frames(), 1);
}

TEST(MSD, ConstructorRejectsNonPositiveDtOrWindow) {
    EXPECT_THROW((ATV::MSD{0.0, 0, "unused_msd.dat", 4}),
                 std::invalid_argument);
    EXPECT_THROW((ATV::MSD{1.0, 0, "unused_msd.dat", 0}),
                 std::invalid_argument);
}
