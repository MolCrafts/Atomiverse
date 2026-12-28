/// @file tests/cuda/scf/internal/test_hf_control.cu
/// @brief `cuda::scf::internal::HfControl`: acceptance of prescribed
///        convergence flags; no SCF matrices are solved.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/hf_control.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {
using namespace ATV::cuda::scf;

/// One orbital per spin. Iteration `i` writes i + 1 into every matrix.
class HfControl : public ::testing::Test {
  protected:
    SCFWorkspace ws;
    internal::UhfBeta beta{};
    double* data = nullptr;
    internal::HfControl control{1, 2, nullptr};

    void SetUp() override {
        ATV_CUDA_CHECK(cudaMalloc(&data, 7 * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&ws.d_converged, sizeof(int)));
        ws.n = 1;
        ws.C = data;
        ws.P = data + 1;
        ws.eig = data + 2;
        beta.C = data + 3;
        beta.P = data + 4;
        beta.eig = data + 5;
    }
    void TearDown() override {
        cudaFree(data);
        cudaFree(ws.d_converged);
    }
    internal::HfStatus solve(const std::vector<int>& converged) {
        control.begin();
        return control.iterate(
            ws, &beta, data + 6, converged.size(), [&](int i) {
                const std::vector<double> values(7, i + 1);
                ATV_CUDA_CHECK(cudaMemcpy(data, values.data(),
                                          7 * sizeof(double),
                                          cudaMemcpyHostToDevice));
                ATV_CUDA_CHECK(cudaMemcpy(ws.d_converged, &converged[i],
                                          sizeof(int), cudaMemcpyHostToDevice));
                control.accept(ws, &beta, data + 6, i);
            });
    }
    void expect_state(double value) {
        double got[7];
        ATV_CUDA_CHECK(
            cudaMemcpy(got, data, sizeof(got), cudaMemcpyDeviceToHost));
        for (double x : got)
            EXPECT_EQ(x, value);
    }
};

TEST_F(HfControl, IterateRestoresTheConfirmedIteration) {
    // Iterations submitted after the accepted one cannot replace it.
    const auto status = solve({0, 1, 1, 1, 1, 1});
    EXPECT_EQ(status.iterations, 3);
    EXPECT_EQ(status.energy, 3);
    expect_state(3);
}

TEST_F(HfControl, IterateNeedsTwoConsecutiveConvergedIterations) {
    EXPECT_EQ(solve({1, 0, 1, 0, 1, 1}).iterations, 6);
    expect_state(6);
}

TEST_F(HfControl, BeginDiscardsTheResultOfTheLastSolve) {
    EXPECT_EQ(solve({1, 1}).iterations, 2);
    EXPECT_EQ(solve({0, 0, 1, 1}).iterations, 4);
    expect_state(4);
}

TEST_F(HfControl, IterateThrowsWithoutAcceptedIteration) {
    EXPECT_THROW(solve({0, 0, 1}), std::runtime_error);
    EXPECT_EQ(solve({1, 1}).iterations, 2);
}

TEST_F(HfControl, IterateThrowsOnSolverError) {
    control.begin();
    const int error = 7;
    ATV_CUDA_CHECK(cudaMemcpy(&control.status()->failed, &error, sizeof(error),
                              cudaMemcpyHostToDevice));
    const int converged = 1;
    ATV_CUDA_CHECK(cudaMemcpy(ws.d_converged, &converged, sizeof(int),
                              cudaMemcpyHostToDevice));
    try {
        control.iterate(ws, &beta, data + 6, 10,
                        [&](int i) { control.accept(ws, &beta, data + 6, i); });
        FAIL() << "expected the solver error";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("status 7"), std::string::npos);
    }
}
} // namespace
