/// @file tests/cpu/observe/test_vacf.cpp
/// @brief Unit tests of the `ATV::VACF` observer (cpu/observe/vacf.h):
///        snapshot packing (blocked vx|vy|vz) into the molpy VACF accumulator
///        and the curve at finalize.
///
/// The molpy wrapper it streams into (`cpu::compute::VACF`) is tested in
/// test_trajectory_metrics.cpp.

#include "atomiverse/cpu/observe/vacf.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

// One atom whose vx alternates ±1 and vy alternates 2/0 (vz = 0): packed
// blocked vx|vy|vz it is a 3-DOF signal whose mean-subtracted, unbiased
// autocorrelation is (2/3)(-1)^k (see VACF.AccumulatorComputesUnbiased...
// in test_trajectory_metrics.cpp).
TEST(VACF, FinalizeComputesCurveFromStreamedSnapshots)
{
    const int max_lag = 3;
    ATV::VACF vacf{/*dt=*/0.5, max_lag, /*freq=*/0};
    for (int t = 0; t < 8; ++t)
    {
        const std::vector<std::int64_t> tag{1};
        const std::vector<double> vx{(t % 2 == 0) ? 1.0 : -1.0};
        const std::vector<double> vy{(t % 2 == 0) ? 2.0 : 0.0};
        const std::vector<double> vz{0.0};
        ATV::cpu::FrameSnapshot snap;
        snap.n_owned = 1;
        snap.tag = tag;
        snap.step = t;
        snap.vx = vx;
        snap.vy = vy;
        snap.vz = vz;
        vacf.on_snapshot(snap);
    }
    vacf.finalize();
    EXPECT_EQ(vacf.n_frames(), 8);
    const std::vector<double>& c = vacf.curve();
    ASSERT_EQ(c.size(), static_cast<std::size_t>(max_lag + 1));
    for (int k = 0; k <= max_lag; ++k)
        EXPECT_NEAR(c[k], (2.0 / 3.0) * ((k % 2 == 0) ? 1.0 : -1.0), 1e-12) << "lag " << k;
    EXPECT_EQ(vacf.lag_times(), (std::vector<double>{0, 0.5, 1, 1.5}));
}

TEST(VACF, ConstructorRejectsNonPositiveDtOrMaxLag)
{
    EXPECT_THROW((ATV::VACF{0.0, 4, 0}), std::invalid_argument);
    EXPECT_THROW((ATV::VACF{1.0, 0, 0}), std::invalid_argument);
}

TEST(VACF, ConstructorRejectsNonfiniteInterval)
{
    EXPECT_THROW(ATV::VACF{std::numeric_limits<double>::infinity()}, std::invalid_argument);
    EXPECT_THROW(ATV::VACF{std::numeric_limits<double>::quiet_NaN()}, std::invalid_argument);
}

TEST(VACF, FinalizeRejectsGapAfterEnoughFramesForCurve)
{
    ATV::VACF vacf{0.5, 1};
    const std::vector<std::int64_t> tag{1};
    const std::vector<double> v{1.0};
    ATV::cpu::FrameSnapshot snap;
    snap.n_owned = 1;
    snap.tag = tag;
    snap.vx = v;
    snap.vy = v;
    snap.vz = v;
    vacf.on_snapshot(snap);
    snap.step = 1;
    vacf.on_snapshot(snap);
    snap.step = 3;
    EXPECT_THROW(vacf.on_snapshot(snap), std::runtime_error);
    vacf.finalize();
    EXPECT_THROW((void)vacf.curve(), std::runtime_error);
    EXPECT_THROW((void)vacf.lag_times(), std::runtime_error);
}
