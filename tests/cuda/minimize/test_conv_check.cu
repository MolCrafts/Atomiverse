/// @file tests/cuda/minimize/test_conv_check.cu
/// @brief Metric history belongs to the optimizer, independent of trace retention.
#include "atomiverse/cuda/minimize/conv_check.cuh"
#include "cuda/minimize/image_flag_helpers.h"

TEST(ConvCheck, MeasureKeepsPreviousEnergyAcrossTraceEviction)
{
    using namespace ATV;
    auto host = atv_test::minimize::edge_atom(5);
    atv_test::minimize::EdgeDevice device(host);
    ATV::cuda::minimizer::ConvCheck check;
    check.build(1);
    ConvergenceMetrics metrics;
    device.context.loop.metrics = &metrics;
    std::vector<minimizer::OptRecord> trace;
    const auto ctx = device.at(minimizer::Phase::convergence_check);
    constexpr BigInt step = BigInt{1} << 40;
    device.set_energy(2.25);
    check.measure(ctx, nullptr, step, trace);
    EXPECT_DOUBLE_EQ(metrics.energy_change, 1e30);
    // EdgeDevice uploads one unit along x. Single-word columns truncate
    // the fractional tick, whereas FP64 retains it in the residual word.
    constexpr double force = cuda::kPrecisionMode == cuda::PrecisionMode::Double
                                 ? 1.0
                                 : static_cast<long long>(cuda::kForceFixedScale) / cuda::kForceFixedScale;
    EXPECT_DOUBLE_EQ(metrics.max_force, force);
    EXPECT_DOUBLE_EQ(metrics.rms_force, std::sqrt(force * force / 3));
    EXPECT_FALSE(metrics.has_displacement);
    trace.clear();
    device.set_energy(-1.5);
    check.measure(ctx, nullptr, step + 1, trace);
    EXPECT_DOUBLE_EQ(metrics.energy_change, 3.75);
    EXPECT_EQ(trace.at(0).step, step + 1);
    EXPECT_DOUBLE_EQ(trace.at(0).energy_change, metrics.energy_change);
    check.destroy();
}
