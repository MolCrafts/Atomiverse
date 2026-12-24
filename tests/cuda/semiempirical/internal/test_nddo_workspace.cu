/// @file tests/cuda/semiempirical/internal/test_nddo_workspace.cu
/// @brief cuda/semiempirical/internal/nddo_workspace.cuh: the density_residual
///        reduction (single calls; no SCF loop), the NddoWorkspace
///        constructor and the device-decided loop contract of its stages
///        and criterion (the loop itself runs in the solver tests).
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace {
namespace sei = ATV::cuda::semiempirical::internal;

// The fixture carries the suite name (CamelCase of the file stem, also the
// struct sei::NddoWorkspace); every test of the file uses it.
class NddoWorkspace : public ::testing::Test {
  protected:
    cudaStream_t stream = nullptr;
    double* data = nullptr;
    void* scratch = nullptr;
    std::size_t bytes = 0;
    void SetUp() override {
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  cudaSuccess);
        ASSERT_EQ(cudaMalloc(&data, 19 * sizeof(double)), cudaSuccess);
        bytes = ATV::cuda::semiempirical::internal::
            density_residual_workspace_bytes(3);
        ASSERT_EQ(cudaMalloc(&scratch, bytes), cudaSuccess);
    }
    void TearDown() override {
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(scratch);
        cudaFree(data);
        cudaStreamDestroy(stream);
    }
    double reduce(const std::array<double, 9>& a,
                  const std::array<double, 9>& b) {
        EXPECT_EQ(cudaMemcpyAsync(data, a.data(), sizeof(a),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(data + 9, b.data(), sizeof(b),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ATV::cuda::semiempirical::internal::density_residual(
            3, data, data + 9, data + 18, scratch, bytes, stream);
        double result = -1;
        EXPECT_EQ(cudaMemcpyAsync(&result, data + 18, sizeof(double),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return result;
    }
};
TEST_F(NddoWorkspace,
       DensityResidualReturnsMaximumComponentWithReusableScratch) {
    const std::array<double, 9> a{1, .2, -.3, .2, 2, .5, -.3, .5, 1};
    auto b = a;
    b[2] -= .125;
    b[6] -= .125;
    b[4] += .0625;
    EXPECT_DOUBLE_EQ(reduce(a, b), .125);
    EXPECT_DOUBLE_EQ(reduce(b, b), 0);
    EXPECT_DOUBLE_EQ(reduce(b, a), .125);
}
TEST_F(NddoWorkspace, DensityResidualReportsNonfiniteAsInfinite) {
    const std::array<double, 9> a{};
    auto b = a;
    b[4] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isinf(reduce(a, b)));
    b[4] = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isinf(reduce(a, b)));
    EXPECT_TRUE(std::isinf(reduce(b, b)));
    EXPECT_DOUBLE_EQ(reduce(a, a), 0);
}

TEST_F(NddoWorkspace, ConstructorRecordsExplicitMethod) {
    using ATV::semiempirical::SemiEmpiricalMethod;
    for (const auto method :
         {SemiEmpiricalMethod::AM1, SemiEmpiricalMethod::RM1,
          SemiEmpiricalMethod::MNDO, SemiEmpiricalMethod::PM3}) {
        sei::NddoWorkspace workspace(method);
        EXPECT_EQ(workspace.method, method);
        EXPECT_EQ(workspace.result.method, method);
        EXPECT_EQ(workspace.matrices, nullptr);
        EXPECT_FALSE(workspace.accepted);
        EXPECT_FALSE(workspace.pending);
    }
}

TEST_F(NddoWorkspace, StagesReplayInTheDeviceLoopKeyedByGeneration) {
    sei::NddoWorkspace workspace(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    EXPECT_TRUE(workspace.criterion.judges_on_device());
    EXPECT_TRUE(workspace.criterion.contributes_to_convergence());
    for (const auto& stage : workspace.stages) {
        EXPECT_TRUE(stage.graph_capturable());
        const auto before = stage.graph_epoch();
        ++workspace.generation;
        EXPECT_NE(stage.graph_epoch(), before);
    }
    EXPECT_EQ(sei::kDeviceEigenOrderLimit, 512);
}

TEST_F(NddoWorkspace, ConstructorRejectsInvalidMethod) {
    using ATV::semiempirical::SemiEmpiricalMethod;
    EXPECT_THROW(sei::NddoWorkspace(static_cast<SemiEmpiricalMethod>(-1)),
                 std::invalid_argument);
}
} // namespace
