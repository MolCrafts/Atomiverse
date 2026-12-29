/// @file tests/cuda/scf/internal/test_eigen_solver.cu
/// @brief `cuda::scf::internal::EigenSolver`: single-method Jacobi
///        eigensolver tests against analytic spectra.
///
/// The matrix order selects the dispatch path, so each check runs over the
/// orders that sit on either side of a path boundary: 10 / 43 (UHF / RHF
/// scale), 32 / 33 (library / device boundary), 64, 65, 112, 116 / 117
/// (even and odd orders) and 215 (dense HF index limit).
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"

namespace
{

/// One built solver of order `n` with its device H / C / eig buffers.
struct Harness
{
    int n;
    ATV::cuda::Frame frame;
    ATV::cuda::scf::SCFWorkspace ws;
    ATV::cuda::scf::internal::EigenSolver solver;
    cudaStream_t stream = nullptr;

    explicit Harness(int order) : n(order)
    {
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ws.n = n;
        ATV_CUDA_CHECK(cudaMalloc(&ws.H, n * n * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&ws.C, n * n * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&ws.eig, n * sizeof(double)));
        solver.build({stream, frame, 0}, ws);
    }
    ~Harness()
    {
        cudaStreamSynchronize(stream);
        solver.destroy();
        cudaFree(ws.H);
        cudaFree(ws.C);
        cudaFree(ws.eig);
        cudaStreamDestroy(stream);
    }
    Harness(const Harness&) = delete;
    Harness& operator=(const Harness&) = delete;

    /// Enqueue one solve and return its device status.
    int solve()
    {
        const int* device = solver.enqueue({stream, frame, 0}, ws);
        int status[2] = {-1, -1};
        ATV_CUDA_CHECK(cudaMemcpyAsync(status, device, sizeof(status), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        return status[0] ? status[0] : status[1];
    }

    void check(const std::vector<double>& matrix, const std::vector<double>& expected, double input_scale = 1)
    {
        std::vector<double> scaled(matrix);
        for (double& value : scaled)
            value *= input_scale;
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.H, scaled.data(), n * n * sizeof(double), cudaMemcpyHostToDevice, stream));
        EXPECT_EQ(solve(), 0);
        std::vector<double> eig(n);
        std::vector<double> vectors(n * n);
        ATV_CUDA_CHECK(cudaMemcpyAsync(eig.data(), ws.eig, n * sizeof(double), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(vectors.data(), ws.C, n * n * sizeof(double), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int j = 0; j < n; ++j)
        {
            const double lambda = eig[j] / input_scale;
            EXPECT_NEAR(lambda, expected[j], 5e-13) << "eigenvalue " << j;
            for (int i = 0; i < n; ++i)
            {
                double av = 0;
                double overlap = 0;
                for (int k = 0; k < n; ++k)
                {
                    av += matrix[i + k * n] * vectors[k + j * n];
                    overlap += vectors[k + i * n] * vectors[k + j * n];
                }
                EXPECT_NEAR(av, lambda * vectors[i + j * n], 5e-13) << "residual " << i << ',' << j;
                EXPECT_NEAR(overlap, i == j ? 1.0 : 0.0, 5e-13) << "orthogonality " << i << ',' << j;
            }
        }
    }
    void check_core_valence_spectrum()
    {
        // An analytic orthogonal similarity makes a dense Fock-like matrix:
        // core levels ~-30 Ha, valence ~-1 Ha, repeated virtual levels >0.
        // Q=I-2vv^T/(v^Tv), A=Q diag(expected) Q^T, so the exact spectrum
        // is prescribed without another eigensolver or a saved ATV result.
        std::vector<double> matrix(n * n, 0);
        std::vector<double> expected(n);
        std::vector<double> v(n);
        double ss = 0;
        double weighted_ss = 0;
        const int low = n / 5;
        const int middle = n / 2;
        for (int i = 0; i < n; ++i)
        {
            // Levels in groups of two, two and three.
            const int group = i < low ? i / 2 : i < middle ? (i - low) / 2 : (i - middle) / 3;
            expected[i] = i < low      ? -30.0 + 0.5 * group
                          : i < middle ? -1.0 + (n > 64 ? 0.01 : 0.05) * group
                                       : 0.2 + 0.01 * group;
            v[i] = std::sin(static_cast<double>(i + 1));
            ss += v[i] * v[i];
            weighted_ss += expected[i] * v[i] * v[i];
        }
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                matrix[i + j * n] = (i == j ? expected[i] : 0) - 2 * v[i] * v[j] * (expected[i] + expected[j]) / ss +
                                    4 * weighted_ss * v[i] * v[j] / (ss * ss);
            }
        }
        check(matrix, expected);
    }
    void check_tridiagonal(double input_scale = 1)
    {
        std::vector<double> matrix(n * n, 0);
        std::vector<double> expected(n);
        const double pi = std::acos(-1.0);
        for (int i = 0; i < n; ++i)
        {
            matrix[i + i * n] = 2;
            if (i + 1 < n)
            {
                matrix[i + (i + 1) * n] = -1;
                matrix[i + 1 + i * n] = -1;
            }
            expected[i] = 2 - 2 * std::cos((i + 1) * pi / (n + 1));
        }
        check(matrix, expected, input_scale);
    }
};

std::string order_trace(int n) { return "order n=" + std::to_string(n); }

} // namespace

#ifndef ATV_GPU_HIP
TEST(EigenSolver, EnqueueDistributesJacobiAcrossResidentBlocks)
{
    for (int n : {33, 65, 215})
    {
        SCOPED_TRACE(order_trace(n));
        Harness h(n);
        cudaGraph_t graph = nullptr;
        ATV_CUDA_CHECK(cudaStreamBeginCapture(h.stream, cudaStreamCaptureModeThreadLocal));
        h.solver.enqueue({h.stream, h.frame, 0}, h.ws);
        ATV_CUDA_CHECK(cudaStreamEndCapture(h.stream, &graph));
        cudaGraphNode_t node = nullptr;
        std::size_t count = 1;
        ATV_CUDA_CHECK(cudaGraphGetNodes(graph, &node, &count));
        cudaKernelNodeParams params{};
        ATV_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
        ATV_CUDA_CHECK(cudaGraphDestroy(graph));
        EXPECT_GT(params.gridDim.x, 1u);
    }
}
#endif

TEST(EigenSolver, EnqueueSolvesTridiagonalSpectrumAndEigenvectors)
{
    for (int n : {32, 33, 64, 65, 116, 117, 215})
    {
        SCOPED_TRACE(order_trace(n));
        Harness h(n);
        h.check_tridiagonal();
    }
}

TEST(EigenSolver, EnqueueSolvesDenseCoreValenceAndRepeatedSpectrum)
{
    for (int n : {10, 43, 65, 112, 215})
    {
        SCOPED_TRACE(order_trace(n));
        Harness h(n);
        h.check_core_valence_spectrum();
    }
}

TEST(EigenSolver, EnqueueRestoresHugeAndTinyFiniteScale)
{
    // Compare the same normalized analytic eigenpair gates after restoring
    // units. The scaled inputs exercise overflow/underflow-safe norm control.
    for (int n : {65, 112})
    {
        SCOPED_TRACE(order_trace(n));
        Harness h(n);
        h.check_tridiagonal(1e150);
        h.check_tridiagonal(1e-150);
    }
}

TEST(EigenSolver, EnqueueReportsNonfiniteInput)
{
    Harness h(65);
    const int n = h.n;
    std::vector<double> matrix(n * n, 0);
    matrix[0] = std::numeric_limits<double>::quiet_NaN();
    ATV_CUDA_CHECK(cudaMemcpyAsync(h.ws.H, matrix.data(), n * n * sizeof(double), cudaMemcpyHostToDevice, h.stream));
    EXPECT_NE(h.solve(), 0);
}

TEST(EigenSolver, EnqueueKeepsRepeatedEigenvaluesOrthonormal)
{
    Harness h(33);
    const int n = h.n;
    std::vector<double> matrix(n * n, 0);
    std::vector<double> expected(n);
    for (int i = 0; i < n; ++i)
    {
        const int group = i / 3;
        expected[i] = group;
        matrix[i + i * n] = expected[i];
    }
    h.check(matrix, expected);
    // A second solve reuses the same configured library state and scratch.
    h.check(matrix, expected);
}

TEST(EigenSolver, EnqueueRejectsChangedWorkspaceBeforeSolverDispatch)
{
    Harness h(33);
    h.ws.n = h.n + 1;
    EXPECT_THROW(h.solver.enqueue({h.stream, h.frame, 0}, h.ws), std::logic_error);
    h.ws.n = h.n;
}
