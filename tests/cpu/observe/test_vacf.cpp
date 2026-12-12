/// @file tests/cpu/observe/test_vacf.cpp
/// @brief Unit tests of the `ATV::VACF` observer (cpu/observe/vacf.h):
///        snapshot packing (blocked vx|vy|vz) into the molpy VACF accumulator
///        and the curve written at finalize.
///
/// The molpy wrapper it streams into (`cpu::compute::VACF`) is tested in
/// test_trajectory_metrics.cpp.

#include "atomiverse/cpu/observe/vacf.h"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

// One atom whose vx alternates ±1 and vy alternates 2/0 (vz = 0): packed
// blocked vx|vy|vz it is a 3-DOF signal whose mean-subtracted, unbiased
// autocorrelation is (2/3)(-1)^k (see VACF.AccumulatorComputesUnbiased...
// in test_trajectory_metrics.cpp).
TEST(VACF, FinalizeComputesCurveFromStreamedSnapshots) {
    const std::string out =
        (std::filesystem::temp_directory_path() / "atv_test_vacf_observer.dat")
            .string();
    std::filesystem::remove(out);
    const int max_lag = 3;
    ATV::VACF vacf{/*dt=*/0.5, max_lag, /*freq=*/0, out};
    for (int t = 0; t < 8; ++t) {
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
        EXPECT_NEAR(c[k], (2.0 / 3.0) * ((k % 2 == 0) ? 1.0 : -1.0), 1e-12)
            << "lag " << k;
    EXPECT_TRUE(std::filesystem::exists(out));
    std::filesystem::remove(out);
}

TEST(VACF, ConstructorRejectsNonPositiveDtOrMaxLag) {
    EXPECT_THROW((ATV::VACF{0.0, 4, 0, "unused_vacf.dat"}),
                 std::invalid_argument);
    EXPECT_THROW((ATV::VACF{1.0, 0, 0, "unused_vacf.dat"}),
                 std::invalid_argument);
}
