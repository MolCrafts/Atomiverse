#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/ip_adc.cuh"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV::cuda::scf;
struct IpAdcDevice : testing::Test {
    ATV::cuda::Frame frame;
    SCFWorkspace ws;
    double* device = nullptr;
    // Identity coefficients, two orbital energies, then column-major ERIs.
    double input[22] = {1, 0, 0, 1, -1, 1};

    void SetUp() override {
        ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(input)));
        ws.n = 2;
        ws.n_occ = 1;
        ws.C = device;
        ws.eig = device + 4;
        ws.ERI = device + 6;
    }
    void TearDown() override { cudaFree(device); }
};

TEST_F(IpAdcDevice, EvaluateSolvesTwoOrbitalSecularEquation) {
    input[6 + 2] = 0.25; // (01|00)
    input[6 + 10] = 0.5; // (01|01)
    ATV_CUDA_CHECK(
        cudaMemcpy(device, input, sizeof(input), cudaMemcpyHostToDevice));
    internal::IpRequest request{1, 2, {}};
    internal::IpAdcDevice adc(ws, request, {nullptr, frame, 0});
    adc.evaluate(ws);
    // MP2 = 0.5^2 / (-4). Signed diagonal = (1-MP2, 3).
    constexpr double a = 1.0625, b = 3;
    const double gap = std::hypot(b - a, 0.5);
    EXPECT_NEAR(request.result.e_corr_mp2_ha, -0.0625, 1e-13);
    ASSERT_EQ(request.result.energy_ev.size(), 2u);
    EXPECT_NEAR(request.result.energy_ev[0],
                0.5 * (a + b - gap) * ATV::units::kHartreeInEv, 1e-11);
    EXPECT_NEAR(request.result.energy_ev[1],
                0.5 * (a + b + gap) * ATV::units::kHartreeInEv, 1e-11);
}

TEST_F(IpAdcDevice, EvaluateSkipsNegativeRootsAndRejectsShortSpectrum) {
    input[4] = 0.25; // Zero coupling gives eigenvalues -0.25 and 0.5 Ha.
    ATV_CUDA_CHECK(
        cudaMemcpy(device, input, sizeof(input), cudaMemcpyHostToDevice));
    for (int core : {0, 1}) {
        internal::IpRequest request{core, 1, {}};
        internal::IpAdcDevice adc(ws, request, {nullptr, frame, 0});
        adc.evaluate(ws);
        ASSERT_EQ(request.result.energy_ev.size(), 1u);
        EXPECT_NEAR(request.result.energy_ev.front(),
                    0.5 * ATV::units::kHartreeInEv, 1e-11);
    }
    internal::IpRequest both{1, 2, {}};
    internal::IpAdcDevice adc(ws, both, {nullptr, frame, 0});
    EXPECT_THROW(adc.evaluate(ws), std::runtime_error);
}

TEST_F(IpAdcDevice, EvaluateRejectsZeroDenominator) {
    input[5] = input[4];
    ATV_CUDA_CHECK(
        cudaMemcpy(device, input, sizeof(input), cudaMemcpyHostToDevice));
    internal::IpRequest request{1, 1, {}};
    internal::IpAdcDevice adc(ws, request, {nullptr, frame, 0});
    EXPECT_THROW(adc.evaluate(ws), std::runtime_error);
}
} // namespace
