#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/driver/termination.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <gtest/gtest.h>
#include <limits>

namespace {
using namespace ATV;
class CriterionSample {
  public:
    cuda::Context runtime;
    cuda::Frame frame;
    cuda::Termination loop;
    explicit CriterionSample(cuda::Criterion& criterion) : loop({&criterion}) {
        loop.arm(nullptr);
    }
    Verdict judge(cuda::Criterion& criterion, ConvergenceMetrics metrics) {
        ATV_CUDA_CHECK(cudaMemcpy(loop.metrics(), &metrics, sizeof(metrics),
                                  cudaMemcpyHostToDevice));
        criterion.judge({runtime, frame, &loop.record()->iterations,
                         loop.metrics(), loop.slot(0)});
        int result;
        ATV_CUDA_CHECK(cudaMemcpy(&result, loop.slot(0), sizeof(result),
                                  cudaMemcpyDeviceToHost));
        return static_cast<Verdict>(result);
    }
};
TEST(ForceConverged, JudgeMatchesCpuVerdictOnBoundaryMetrics) {
    cpu::ForceConverged host(1, 2, 3, 4, 5);
    cuda::ForceConverged device(1, 2, 3, 4, 5);
    CriterionSample sample(device);
    cpu::Frame frame(1);
    cpu::Context runtime;
    for (const auto& m :
         {ConvergenceMetrics{}, ConvergenceMetrics{.max_force = 1},
          ConvergenceMetrics{.max_displacement = 3, .has_displacement = true},
          ConvergenceMetrics{.rms_displacement = 4},
          ConvergenceMetrics{.energy_change = 1e30},
          ConvergenceMetrics{.rms_force =
                                 std::numeric_limits<double>::quiet_NaN()}}) {
        EXPECT_EQ(sample.judge(device, m),
                  host.verdict({0, frame, runtime, m}));
    }
}
TEST(ForceConverged, ConstructorDefaultsMatchCpu) {
    cpu::ForceConverged host;
    cuda::ForceConverged device;
    CriterionSample sample(device);
    cpu::Frame frame(1);
    cpu::Context runtime;
    ConvergenceMetrics m{.max_force = .05,
                         .rms_force = .03,
                         .max_displacement = .002,
                         .rms_displacement = .001,
                         .energy_change = 1e-5,
                         .has_displacement = true};
    for (auto member :
         {&ConvergenceMetrics::max_force, &ConvergenceMetrics::rms_force,
          &ConvergenceMetrics::max_displacement,
          &ConvergenceMetrics::rms_displacement,
          &ConvergenceMetrics::energy_change}) {
        ConvergenceMetrics boundary{.has_displacement = true};
        boundary.*member = m.*member;
        EXPECT_EQ(sample.judge(device, boundary),
                  host.verdict({0, frame, runtime, boundary}));
        boundary.*member = std::nextafter(boundary.*member, 0.);
        EXPECT_EQ(sample.judge(device, boundary),
                  host.verdict({0, frame, runtime, boundary}));
    }
}
TEST(ForceConverged, JudgeIsGraphCapturableWithoutHostReadback) {
    cuda::ForceConverged device;
    CriterionSample sample(device);
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    sample.runtime.stream = stream;
    cudaGraph_t graph;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    device.judge({sample.runtime, sample.frame,
                  &sample.loop.record()->iterations, sample.loop.metrics(),
                  sample.loop.slot(0)});
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}
TEST(StopOnNaN, JudgeStopsOnNonfiniteEnergy) {
    cuda::StopOnNaN device;
    CriterionSample sample(device);
    EXPECT_EQ(sample.judge(
                  device, {.energy = std::numeric_limits<double>::quiet_NaN()}),
              Verdict::Stop);
    EXPECT_EQ(sample.judge(device,
                           {.energy = std::numeric_limits<double>::infinity()}),
              Verdict::Stop);
}
TEST(StopOnNaN, JudgeContinuesOnFiniteEnergy) {
    cuda::StopOnNaN device;
    CriterionSample sample(device);
    EXPECT_EQ(sample.judge(device, {.energy = -1}), Verdict::Continue);
}
} // namespace
