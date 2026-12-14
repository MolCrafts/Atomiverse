#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/termination.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <gtest/gtest.h>

namespace {
namespace gpu = ATV::cuda;
using ATV::Verdict;
class Probe : public gpu::Criterion {
  public:
    explicit Probe(bool required) : required_(required) {}
    bool contributes_to_convergence() const override { return required_; }
    std::string name() const override {
        return required_ ? "requirement" : "guard";
    }

  private:
    bool required_;
};

class Termination : public ::testing::Test {
  protected:
    Probe first{true}, second{true}, guard{false};
    gpu::Termination loop{{&first, &second, &guard}};
    cudaStream_t stream{};
    ATV::ConvergenceMetrics metrics{};
    void SetUp() override {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        loop.arm(stream);
    }
    void TearDown() override { cudaStreamDestroy(stream); }
    gpu::Termination::Record compose(Verdict a = Verdict::Converged,
                                     Verdict b = Verdict::Converged,
                                     Verdict c = Verdict::Continue) {
        const Verdict values[]{a, b, c};
        ATV_CUDA_CHECK(cudaMemcpyAsync(loop.slot(0), values, sizeof(values),
                                       cudaMemcpyHostToDevice, stream));
        loop.compose(nullptr, stream);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        return loop.read(metrics);
    }
};
TEST_F(Termination, ComposeRequiresEveryConvergenceCriterion) {
    EXPECT_EQ(compose(Verdict::Converged, Verdict::Continue).state,
              gpu::Termination::running);
}
TEST_F(Termination, ComposeIgnoresContinuingGuardForSuccess) {
    EXPECT_EQ(compose().state, gpu::Termination::converged);
}
TEST_F(Termination, ComposeLetsStopOverrideConverged) {
    EXPECT_EQ(
        compose(Verdict::Converged, Verdict::Converged, Verdict::Stop).code, 3);
}
__global__ void stop_k(gpu::Termination::Record* r, int code) {
    request_stop(r, code);
}
TEST_F(Termination, ComposeKeepsComponentStopReasonOverCriterionStop) {
    int code = loop.reason("component");
    stop_k<<<1, 1, 0, stream>>>(loop.record(), code);
    EXPECT_EQ(compose(Verdict::Stop).code, code);
}
TEST_F(Termination, ComposeFailsOnGuardConverged) {
    EXPECT_EQ(
        compose(Verdict::Continue, Verdict::Continue, Verdict::Converged).code,
        gpu::Termination::guard_converged);
}
TEST_F(Termination, ComposeFailsOnForceFault) {
    gpu::ForceFault* fault;
    ATV_CUDA_CHECK(cudaMalloc(&fault, sizeof(*fault)));
    ATV_CUDA_CHECK(cudaMemsetAsync(fault, 1, sizeof(*fault), stream));
    loop.compose(fault, stream);
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_EQ(loop.read(metrics).code, gpu::Termination::force_fault);
    cudaFree(fault);
}
TEST_F(Termination, ComposeLatchesFirstTerminalVerdict) {
    compose();
    EXPECT_EQ(compose(Verdict::Stop).state, gpu::Termination::converged);
}
TEST_F(Termination, ComposeCountsTheLatchingIteration) {
    compose(Verdict::Continue);
    EXPECT_EQ(compose().iterations, 2);
    EXPECT_EQ(compose().iterations, 2);
}
TEST_F(Termination, ObservedSeesPublishedLatch) {
    EXPECT_FALSE(loop.observed());
    compose();
    EXPECT_TRUE(loop.observed());
}
TEST_F(Termination, ReasonRegistersComponentStopReason) {
    EXPECT_EQ(loop.message(loop.reason("custom")), "custom");
}
TEST_F(Termination, ArmResetsRecord) {
    compose();
    loop.arm(stream);
    EXPECT_FALSE(loop.observed());
    EXPECT_EQ(compose().iterations, 1);
}
TEST_F(Termination, ComposeIsGraphCapturableWithoutHostReadback) {
    cudaGraph_t graph{};
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    loop.compose(nullptr, stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    EXPECT_NE(graph, nullptr);
    cudaGraphDestroy(graph);
}
} // namespace
