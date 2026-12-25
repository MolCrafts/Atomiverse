#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/driver/device_verdict.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
using cuda::DeviceVerdict;
using Vote = DeviceVerdict::Contribution;

class Reference : public cpu::Driver<gpw::Phase> {
  public:
    using Driver::mutable_outer_status;
    using Driver::poll_criteria_;
    void validate_components() const override {}
};

class Policy : public cpu::Criterion {
  public:
    Policy(int index, Vote vote) : index_(index), vote_(vote) {}
    std::string name() const override { return std::to_string(index_); }
    void launch(const cpu::LaunchContext&) override {}
    bool contributes_to_convergence() const override { return vote_.required; }
    Verdict verdict(const cpu::LoopState&) override { return vote_.vote; }

  private:
    int index_;
    Vote vote_;
};

TEST(DeviceVerdict, ComposeMatchesCpuAndFreezesFirstDecision) {
    struct Input {
        DeviceVerdict state;
        Vote votes[3];
    };
    Input* device = nullptr;
    ASSERT_EQ(cudaSuccess, cuda::device_malloc(&device, sizeof(Input)));
    cpu::Frame frame(1);
    cpu::Context context;
    constexpr BigInt step = BigInt{1} << 40;
    constexpr Vote choices[] = {
        {Verdict::Continue, false}, {Verdict::Continue, true},
        {Verdict::Converged, true}, {Verdict::Stop, false},
        {Verdict::Stop, true},      {Verdict::Converged, false}};
    for (bool stop : {false, true})
        for (auto a : choices)
            for (auto b : choices) {
                Input input{{}, {a, b, {Verdict::Continue, false}}};
                input.state.stop_requested = stop;
                Reference ref;
                ref.mutable_outer_status().stop_requested = stop;
                for (int i = 0; i < 3; ++i)
                    ref.add_criterion(Policy(i, input.votes[i]));
                ASSERT_EQ(cudaSuccess, cudaMemcpy(device, &input, sizeof(input),
                                                  cudaMemcpyHostToDevice));
                DeviceVerdict::compose(&device->state, device->votes, 3, step,
                                       nullptr);
                DeviceVerdict::compose(&device->state, nullptr, 0, step + 1,
                                       nullptr);
                DeviceVerdict result;
                ASSERT_EQ(cudaSuccess,
                          cudaMemcpy(&result, &device->state, sizeof(result),
                                     cudaMemcpyDeviceToHost));
                if (result.error) {
                    EXPECT_EQ(result.error,
                              DeviceVerdict::undeclared_convergence);
                    EXPECT_THROW(ref.poll_criteria_(step, frame, context),
                                 std::logic_error);
                    continue;
                }
                const auto expected = ref.poll_criteria_(step, frame, context);
                EXPECT_EQ(result.verdict, expected);
                EXPECT_EQ(result.completed,
                          step + (expected == Verdict::Continue ? 2 : 1));
                EXPECT_EQ(result.reason_index < 0
                              ? std::string{}
                              : std::to_string(result.reason_index),
                          ref.stop_reason());
                EXPECT_EQ(result.stop_requested, expected == Verdict::Stop);
            }
    EXPECT_EQ(cudaSuccess, cudaFree(device));
}
} // namespace
