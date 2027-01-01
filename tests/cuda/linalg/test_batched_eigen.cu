#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/linalg/batched_eigen.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include <complex>
#include <gtest/gtest.h>
#include <random>
#include <type_traits>
#include <vector>

namespace
{
using ATV::cuda::linalg::BatchedEigen;
using ATV::cuda::linalg::EigenSolver;

/// A stream with its solver, and device memory that is freed at the end.
struct Device
{
    cudaStream_t stream = nullptr;
    cusolverDnHandle_t solver = nullptr;
    std::vector<void*> memory;
    Device()
    {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        ATV::cuda::check_solver(cusolverDnCreate(&solver));
        ATV::cuda::check_solver(cusolverDnSetStream(solver, stream));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device()
    {
        for (void* p : memory)
            cudaFree(p);
        cusolverDnDestroy(solver);
        cudaStreamDestroy(stream);
    }
    template <class T>
    T* allocate(std::size_t count)
    {
        void* p = nullptr;
        ATV_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        memory.push_back(p);
        return static_cast<T*>(p);
    }
    /// Record the work in a graph and run that twice.
    template <class Work>
    void replay(Work&& work)
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ASSERT_NO_THROW(work());
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        for (int launch = 0; launch < 2; ++launch)
            ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
};

/// Random Hermitian matrices, column major. Only the lower triangle is right: the solver must not read the other.
template <class T>
std::vector<T> lower_matrices(int n, int count)
{
    std::mt19937 random(7);
    std::uniform_real_distribution<double> element(-1, 1);
    std::vector<T> a(static_cast<std::size_t>(count) * n * n, T(1e3));
    for (int b = 0; b < count; ++b)
    {
        for (int j = 0; j < n; ++j)
        {
            a[((b * n + j) * n) + j] = element(random);
            for (int i = j + 1; i < n; ++i)
            {
                T& value = a[((b * n + j) * n) + i];
                if constexpr (std::is_same_v<T, double>)
                {
                    value = element(random);
                }
                else
                {
                    value = {element(random), element(random)};
                }
            }
        }
    }
    return a;
}

double conjugate(double v) { return v; }
std::complex<double> conjugate(std::complex<double> v) { return std::conj(v); }

/// A V = V e, V^H V = 1 and ascending e.
template <class T>
void expect_eigenpairs(int n, const T* a, const T* v, const double* e)
{
    for (int k = 0; k < n; ++k)
    {
        if (k)
            EXPECT_LE(e[k - 1], e[k]);
        for (int i = 0; i < n; ++i)
        {
            T product{};
            T overlap{};
            for (int j = 0; j < n; ++j)
            {
                product += (i >= j ? a[i + (j * n)] : conjugate(a[j + (i * n)])) * v[j + (k * n)];
                overlap += conjugate(v[j + (i * n)]) * v[j + (k * n)];
            }
            EXPECT_NEAR(std::abs(product - (e[k] * v[i + (k * n)])), 0, 1e-12 * n);
            EXPECT_NEAR(std::abs(overlap - T(i == k ? 1. : 0.)), 0, 1e-12 * n);
        }
    }
}

template <class T>
void solve_in_graph(std::initializer_list<int> orders, int count)
{
    Device device;
    BatchedEigen eigen;
    for (int n : orders)
        eigen.reserve(device.solver, !std::is_same_v<T, double>, n, count);
    for (int n : orders)
    {
        SCOPED_TRACE(::testing::Message() << count << " of order " << n);
        const auto a = lower_matrices<T>(n, count);
        auto* input = device.allocate<T>(a.size());
        auto* matrices = device.allocate<T>(a.size());
        auto* levels = device.allocate<double>(static_cast<std::size_t>(count) * n);
        auto* status = device.allocate<int>(count);
        ATV_CUDA_CHECK(cudaMemcpy(input, a.data(), a.size() * sizeof(T), cudaMemcpyHostToDevice));
        device.replay([&] {
            ATV_CUDA_CHECK(
                cudaMemcpyAsync(matrices, input, a.size() * sizeof(T), cudaMemcpyDeviceToDevice, device.stream));
            eigen.launch(device.solver, n, matrices, levels, status, device.stream);
        });
        std::vector<T> v(a.size());
        std::vector<double> e(static_cast<std::size_t>(count) * n);
        std::vector<int> info(count, -1);
        ATV_CUDA_CHECK(cudaMemcpy(v.data(), matrices, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(e.data(), levels, e.size() * sizeof(double), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(info.data(), status, info.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int b = 0; b < count; ++b)
        {
            EXPECT_EQ(info[b], 0);
            const std::size_t start = static_cast<std::size_t>(b) * n * n;
            expect_eigenpairs(n, a.data() + start, v.data() + start, e.data() + (static_cast<std::size_t>(b) * n));
        }
    }
}

TEST(BatchedEigen, LaunchSolvesOneRealMatrixOfEachReservedOrderInAGraph)
{
    solve_in_graph<double>({1, 2, 7, 40, 5}, 1);
}

TEST(BatchedEigen, LaunchSolvesOneHermitianMatrixOfEachReservedOrderInAGraph)
{
    solve_in_graph<std::complex<double>>({1, 2, 7, 40, 5}, 1);
}

TEST(BatchedEigen, LaunchSolvesSeveralMatricesInAGraph)
{
    solve_in_graph<double>({1, 6}, 2);
    solve_in_graph<std::complex<double>>({1, 6}, 3);
}

TEST(BatchedEigen, ReserveRejectsAnotherBatch)
{
    Device device;
    BatchedEigen eigen;
    EXPECT_THROW(eigen.launch(device.solver, 2, nullptr, nullptr, nullptr, device.stream), std::logic_error);
    eigen.reserve(device.solver, false, 3, 1);
    EXPECT_THROW(eigen.reserve(device.solver, false, 3, 2), std::invalid_argument);
    EXPECT_THROW(eigen.reserve(device.solver, true, 3, 1), std::invalid_argument);
    EXPECT_THROW(eigen.reserve(device.solver, false, 0, 1), std::invalid_argument);
}

TEST(EigenSolver, LaunchIsRecordedForEverySolverPath)
{
    for (int n : {1, 2, 32, 33, 216})
    {
        SCOPED_TRACE(n);
        Device device;
        const auto a = lower_matrices<double>(n, 1);
        auto* matrix = device.allocate<double>(a.size());
        auto* vectors = device.allocate<double>(a.size());
        auto* levels = device.allocate<double>(n);
        auto* status = device.allocate<int>(2);
        ATV_CUDA_CHECK(cudaMemcpy(matrix, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice));
        EigenSolver solver;
        solver.build(n, device.stream);
        device.replay([&] { solver.launch(n, matrix, vectors, levels, device.stream, status); });
        std::vector<double> v(a.size());
        std::vector<double> e(n);
        ATV_CUDA_CHECK(cudaMemcpy(v.data(), vectors, v.size() * sizeof(double), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(e.data(), levels, e.size() * sizeof(double), cudaMemcpyDeviceToHost));
        expect_eigenpairs(n, a.data(), v.data(), e.data());
    }
}
} // namespace
