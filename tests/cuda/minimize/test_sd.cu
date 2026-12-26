/// @file tests/cuda/minimize/test_sd.cu
/// @brief Unit tests of `cuda::minimizer::SteepestDescent`
///        (cuda/minimize/sd.cuh): the step wraps with image bookkeeping.
#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "cuda/minimize/image_flag_helpers.h"

using namespace ATV;

TEST(SteepestDescent, LaunchWrapsAtomAndCountsImageCrossing) {
    // Δx = α F / m · force_to_accel = 0.2 Å.
    atv_test::minimize::expect_step_counts_crossing(
        ATV::cuda::minimizer::SteepestDescent(
            0.2 / units::UnitSystem::lj().velocity_impulse.scale()),
        0.2);
}

TEST(SteepestDescent, LaunchUsesExactEncodedForceStep) {
    using namespace atv_test::minimize;
    auto host = edge_atom(0);
    EdgeDevice dev(host);
    ATV::cuda::minimizer::SteepestDescent sd(3);
    sd.build({dev.context, dev.frame});
    sd.launch(dev.at(ATV::minimizer::Phase::search_direction));
    dev.retrieve(host);
    sd.destroy({dev.context, dev.frame});
    // Mixed uses whole force ticks with a double coordinate correction.
    // FP64 retains residual ticks. FP32 rounds the decoded force to one.
    constexpr double scale = ATV::cuda::kForceFixedScale;
    const double force =
        ATV::cuda::kPrecisionMode == ATV::cuda::PrecisionMode::Mixed
            ? std::trunc(scale) / scale
            : 1.;
    EXPECT_EQ(host.span(kAtom_x)[0], 3 * force);
}
