#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
using ATV::cuda::linalg::EigenSolver;
TEST(EigenSolver, BuildRejectsReadbackForResidentCalls) {
    EigenSolver solver;
    double dummy;
    EXPECT_THROW(
        solver.build(EigenSolver::jacobi_limit + 1, &dummy, &dummy, nullptr),
        std::invalid_argument);
}

TEST(EigenSolver, LaunchKeepsFirstErrorUntilIndependentRun) {
    for (int n : {2, 33}) {
        EigenSolver solver;
        double* data;
        int* info;
        ATV_CUDA_CHECK(cudaMalloc(&data, (2 * n * n + n) * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&info, 3 * sizeof(int)));
        auto* vectors = data + n * n;
        auto* values = vectors + n * n;
        solver.build(n, vectors, values, nullptr);
        std::vector<double> h(n * n);
        for (int i = 0; i < n; ++i)
            h[i * (n + 1)] = n - i;
        h[0] = std::numeric_limits<double>::quiet_NaN();
        ATV_CUDA_CHECK(cudaMemset(info, 0, 3 * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemcpy(data, h.data(), n * n * sizeof(double),
                                  cudaMemcpyHostToDevice));
        solver.launch(n, data, vectors, values, nullptr, info, info + 2);
        h[0] = n;
        ATV_CUDA_CHECK(
            cudaMemcpy(data, h.data(), sizeof(double), cudaMemcpyHostToDevice));
        for (int run = 0; run < 2; ++run) {
            if (run)
                ATV_CUDA_CHECK(cudaMemset(info + 2, 0, sizeof(int)));
            solver.launch(n, data, vectors, values, nullptr, info, info + 2);
            int status[3];
            ATV_CUDA_CHECK(cudaMemcpy(status, info, sizeof(status),
                                      cudaMemcpyDeviceToHost));
            EXPECT_EQ(status[0], 0);
            EXPECT_EQ(status[1], 0);
            EXPECT_EQ(status[2], run ? 0 : n + 2);
            ATV_CUDA_CHECK(cudaMemcpy(h.data(), values, n * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(h[i], i + 1, 1e-12);
        }
        ATV_CUDA_CHECK(cudaFree(info));
        ATV_CUDA_CHECK(cudaFree(data));
    }
}
} // namespace
