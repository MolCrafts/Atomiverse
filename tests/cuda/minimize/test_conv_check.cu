#include "atomiverse/cuda/minimize/conv_check.cuh"
#include "cuda/minimize/image_flag_helpers.h"

namespace {
using namespace ATV;
class ConvCheck : public ::testing::Test {
  protected:
    cpu::Frame host = atv_test::minimize::edge_atom(5);
    atv_test::minimize::EdgeDevice dev{host};
    cuda::minimizer::ConvCheck check;
    cudaStream_t stream{};
    void SetUp() override {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        dev.context.stream = stream;
        check.build(1);
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
    }
    void TearDown() override {
        check.destroy();
        cudaStreamDestroy(stream);
    }
    void measure(const cuda::mixed_t* previous = nullptr) {
        check.measure(dev.at(minimizer::Phase::convergence_check), previous, 1);
    }
    ConvergenceMetrics metrics() {
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        ConvergenceMetrics result;
        dev.termination.read(result);
        return result;
    }
};
TEST_F(ConvCheck, MeasurePublishesDeviceMetricsMatchingCpuNorms) {
    cuda::mixed_t previous[]{4, 5, 5};
    cuda::mixed_t* device;
    ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(previous)));
    ATV_CUDA_CHECK(
        cudaMemcpy(device, previous, sizeof(previous), cudaMemcpyHostToDevice));
    measure(device);
    const auto m = metrics();
    // EdgeDevice seeds a unit force through the truncating fixed-point codec.
    const double force =
        std::trunc(cuda::kForceFixedScale) * cuda::kForceFixedResolution;
    EXPECT_DOUBLE_EQ(m.max_force, force);
    EXPECT_DOUBLE_EQ(m.rms_force, std::sqrt(force * force / 3));
    EXPECT_TRUE(m.has_displacement);
    EXPECT_DOUBLE_EQ(m.max_displacement, 1);
    EXPECT_DOUBLE_EQ(m.rms_displacement, sqrt(1. / 3));
    cudaFree(device);
}
TEST_F(ConvCheck, MeasurePublishesEnergyChangeSentinelOnFirstSample) {
    dev.set_energy(-3);
    measure();
    EXPECT_DOUBLE_EQ(metrics().energy_change, 1e30);
    dev.set_energy(-5);
    measure();
    EXPECT_DOUBLE_EQ(metrics().energy_change, 2);
}
TEST_F(ConvCheck, MeasureSkipsPublishAfterLatch) {
    cuda::Termination::Record r{};
    r.state = cuda::Termination::converged;
    ATV_CUDA_CHECK(cudaMemcpy(dev.termination.record(), &r, sizeof(r),
                              cudaMemcpyHostToDevice));
    dev.set_energy(-3);
    measure();
    EXPECT_DOUBLE_EQ(metrics().energy, 0);
}
TEST_F(ConvCheck, MeasureIsGraphCapturableWithoutHostReadback) {
    cudaGraph_t graph;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    measure();
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphDestroy(graph);
}
} // namespace
