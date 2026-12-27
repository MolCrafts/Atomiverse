#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
using ATV::cuda::linalg::EigenSolver;
TEST(EigenSolver, BuildRejectsMatrixIndexOverflow) {
    EigenSolver solver;
    double dummy;
    EXPECT_THROW(solver.build(46341, &dummy, &dummy, nullptr),
                 std::invalid_argument);
}

TEST(EigenSolver, LaunchSolvesOrthogonalizedGeneralizedProblem) {
    // S=diag(4,1), H={{8,2},{2,2}}, X=S^(-1/2). Check H C=S C e
    // after the X backtransform, without assuming eigenvector signs.
    double host[10] = {2, 1, 1, 2};
    double* data;
    int* info;
    ATV_CUDA_CHECK(cudaMalloc(&data, sizeof(host)));
    ATV_CUDA_CHECK(cudaMalloc(&info, 2 * sizeof(int)));
    ATV_CUDA_CHECK(
        cudaMemcpy(data, host, sizeof(host), cudaMemcpyHostToDevice));
    EigenSolver solver;
    solver.build(2, data + 4, data + 8, nullptr);
    solver.launch(2, data, data + 4, data + 8, nullptr, info);
    ATV_CUDA_CHECK(
        cudaMemcpy(host, data, sizeof(host), cudaMemcpyDeviceToHost));
    for (int j = 0; j < 2; ++j) {
        double x = 0.5 * host[4 + 2 * j], y = host[5 + 2 * j], e = host[8 + j];
        EXPECT_NEAR(e, 1 + 2 * j, 1e-13);
        EXPECT_NEAR(8 * x + 2 * y, 4 * x * e, 1e-13);
        EXPECT_NEAR(2 * x + 2 * y, y * e, 1e-13);
        EXPECT_NEAR(4 * x * x + y * y, 1, 1e-13);
    }
    EXPECT_NEAR(host[4] * host[6] + host[5] * host[7], 0, 1e-13);
    ATV_CUDA_CHECK(cudaFree(data));
    ATV_CUDA_CHECK(cudaFree(info));
}

TEST(EigenSolver, LaunchResolvesRepeatedIllConditionedPairsBeyondHfRange) {
    // Each 2x2 block has eigenvalues delta and 2+delta. An unpaired
    // unit entry exercises the bye in the odd-order rotation schedule.
    constexpr int n = 257;
    constexpr double delta = 1e-10;
    std::vector<double> h(n * n);
    for (int i = 0; i < n - 1; i += 2) {
        h[i * (n + 1)] = h[(i + 1) * (n + 1)] = 1 + delta;
        h[i * (n + 1) + 1] = 1;
    }
    h.back() = 1;
    // A sub-threshold coupling between blocks must not mix degenerate
    // eigenspaces while the order-one pivots are still being resolved.
    h[2] = 1e-18;
    double* data;
    int* info;
    ATV_CUDA_CHECK(cudaMalloc(&data, (2 * n * n + n) * sizeof(double)));
    ATV_CUDA_CHECK(cudaMalloc(&info, 2 * sizeof(int)));
    auto* vectors = data + n * n;
    auto* values = vectors + n * n;
    EigenSolver solver;
    solver.build(n, vectors, values, nullptr);
    ATV_CUDA_CHECK(cudaMemcpy(data, h.data(), n * n * sizeof(double),
                              cudaMemcpyHostToDevice));
    // An accepted projector leaves the caller's storage intact.
    int* predicate;
    ATV_CUDA_CHECK(cudaMalloc(&predicate, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(predicate, 0, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(info, -1, 2 * sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(vectors, 0, (n * n + n) * sizeof(double)));
    solver.launch(n, data, vectors, values, nullptr, info, nullptr, predicate);
    int skipped[2];
    ATV_CUDA_CHECK(
        cudaMemcpy(skipped, info, sizeof(skipped), cudaMemcpyDeviceToHost));
    EXPECT_EQ(skipped[0], 0);
    EXPECT_EQ(skipped[1], 0);
    double last;
    ATV_CUDA_CHECK(cudaMemcpy(&last, values + n - 1, sizeof(double),
                              cudaMemcpyDeviceToHost));
    EXPECT_EQ(last, 0.);
    ATV_CUDA_CHECK(cudaMemset(predicate, 1, sizeof(int)));
    solver.launch(n, data, vectors, values, nullptr, info, nullptr, predicate);
    ATV_CUDA_CHECK(cudaFree(predicate));
    int status[2];
    ATV_CUDA_CHECK(
        cudaMemcpy(status, info, sizeof(status), cudaMemcpyDeviceToHost));
    EXPECT_EQ(status[0], 0);
    EXPECT_EQ(status[1], 0);
    ATV_CUDA_CHECK(cudaMemcpy(h.data(), values, n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(h[i],
                    i < n / 2    ? delta
                    : i == n / 2 ? 1.
                                 : 2 + delta,
                    1e-13);
    ATV_CUDA_CHECK(cudaMemcpy(h.data(), vectors, n * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    for (int col = 0; col < n; ++col) {
        double norm2 = 0;
        int block = -1;
        for (int row = 0; row < n; ++row) {
            const double x = h[col * n + row];
            if (x == 0)
                continue;
            if (block < 0)
                block = row / 2;
            EXPECT_EQ(row / 2, block);
            norm2 += x * x;
        }
        EXPECT_NEAR(norm2, 1., 1e-14);
    }
    ATV_CUDA_CHECK(cudaFree(info));
    ATV_CUDA_CHECK(cudaFree(data));
}

TEST(EigenSolver, LaunchKeepsFirstErrorUntilIndependentRun) {
    for (int n : {2, 33, 257}) {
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
