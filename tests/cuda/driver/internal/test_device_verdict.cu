/// @file tests/cuda/driver/internal/test_device_verdict.cu
/// @brief Compare device composition with CPU driver polling.
#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"

namespace
{
using namespace ATV;
using ATV::cuda::driver::internal::DeviceVerdict;

class Poll : public cpu::Driver<minimizer::Phase>
{
  public:
    void validate_components() const override {}
    using cpu::Driver<minimizer::Phase>::poll_criteria_;
};

struct Vote : cpu::Criterion
{
    Vote(int i, Verdict v, bool r) : index(i), value(v), required(r) {}
    [[nodiscard]] std::string name() const override { return std::to_string(index); }
    [[nodiscard]] bool contributes_to_convergence() const override { return required; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& /*state*/) override { return value; }
    int index;
    Verdict value;
    bool required;
};

// Each base-six digit encodes a verdict and its requirement bit.
__global__ void compose(DeviceVerdict* output)
{
    int code = threadIdx.x;
    DeviceVerdict decision;
    for (int i = 0; i < 3; ++i, code /= 6)
        decision.add(i, static_cast<Verdict>(code % 3), code % 6 >= 3);
    output[threadIdx.x] = decision;
}

TEST(DeviceVerdict, AddMatchesCpuPollingForEveryOrderedTriple)
{
    constexpr int count = 6 * 6 * 6;
    DeviceVerdict host[count];
    DeviceVerdict* device = nullptr;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, sizeof(host)));
    compose<<<1, count>>>(device);
    ATV_CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaFree(device));

    cpu::Frame frame(1);
    cpu::Context context;
    for (int k = 0; k < count; ++k)
    {
        SCOPED_TRACE(k);
        Poll driver;
        int code = k;
        for (int i = 0; i < 3; ++i, code /= 6)
            driver.add_criterion(Vote{i, static_cast<Verdict>(code % 3), code % 6 >= 3});
        if (host[k].invalid)
        {
            EXPECT_THROW(driver.poll_criteria_(0, frame, context), std::logic_error);
        }
        else
        {
            const auto result = driver.poll_criteria_(0, frame, context);
            EXPECT_EQ(host[k].result(), result);
            if (result != Verdict::Continue)
                EXPECT_EQ(std::to_string(host[k].reason), driver.stop_reason());
        }
    }
}
} // namespace
