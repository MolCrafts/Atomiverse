/// @file tests/cuda/driver/test_device_loop.cu
/// @brief Unit tests of `cuda::DeviceLoop` (cuda/driver/device_loop.cuh): the
///        WHILE-graph iteration control of a device-decided driver loop.
///        The body is a counter kernel and two vote kernels; no driver.

#include <gtest/gtest.h>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/device_loop.cuh"

namespace {

using ATV::Verdict;
using ATV::cuda::DeviceLoop;

__global__ void count_k(int* counter) { ++*counter; }

/// Votes `hit` once the counter reached `at`, else Continue.
__global__ void vote_k(const int* counter, int at, int hit, int* vote) {
    *vote = *counter >= at ? hit : static_cast<int>(Verdict::Continue);
}

struct Fixture {
    cudaStream_t stream = nullptr;
    int* counter = nullptr;
    Fixture() {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ATV_CUDA_CHECK(cudaMalloc(&counter, sizeof(int)));
    }
    ~Fixture() {
        cudaFree(counter);
        cudaStreamDestroy(stream);
    }
    void zero() {
        ATV_CUDA_CHECK(cudaMemsetAsync(counter, 0, sizeof(int), stream));
    }
    int read() {
        int value = 0;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&value, counter, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        return value;
    }
};

/// Runs one loop of two criteria: a convergence requirement that passes at
/// `converge_at` and a guard that votes `guard_vote` at `guard_at`.
ATV::cuda::LoopControl run(DeviceLoop& loop, Fixture& f, int budget,
                           int converge_at, int guard_at, Verdict guard_vote,
                           std::uintptr_t key = 1) {
    f.zero();
    loop.launch(f.stream, {key}, budget, {true, false}, [&] {
        count_k<<<1, 1, 0, f.stream>>>(f.counter);
        vote_k<<<1, 1, 0, f.stream>>>(f.counter, converge_at,
                                      static_cast<int>(Verdict::Converged),
                                      loop.votes());
        vote_k<<<1, 1, 0, f.stream>>>(f.counter, guard_at,
                                      static_cast<int>(guard_vote),
                                      loop.votes() + 1);
    });
    loop.enqueue_retrieve(f.stream);
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    return loop.control();
}

TEST(DeviceLoop, LaunchStopsOnTheConvergedIteration) {
    Fixture f;
    DeviceLoop loop;
    const auto c = run(loop, f, 100, 7, 1000, Verdict::Stop);
    EXPECT_EQ(c.verdict, static_cast<int>(Verdict::Converged));
    EXPECT_EQ(c.iterations, 7);
    EXPECT_EQ(c.converged, 0);
    EXPECT_EQ(c.stop, -1);
    EXPECT_EQ(f.read(), 7);
    // The same key replays the cached graph: the arguments baked at capture
    // (converge at 7) still hold, so an argument change needs a new key.
    const auto again = run(loop, f, 100, 3, 1000, Verdict::Stop);
    EXPECT_EQ(again.verdict, static_cast<int>(Verdict::Converged));
    EXPECT_EQ(again.iterations, 7);
    EXPECT_EQ(f.read(), 7);
}

TEST(DeviceLoop, LaunchEndsAtTheBudgetWithoutAVerdict) {
    Fixture f;
    DeviceLoop loop;
    const auto c = run(loop, f, 4, 1000, 1000, Verdict::Stop);
    EXPECT_EQ(c.verdict, static_cast<int>(Verdict::Continue));
    EXPECT_EQ(c.iterations, 4);
    EXPECT_EQ(f.read(), 4);
}

TEST(DeviceLoop, LaunchStopOutranksConvergence) {
    Fixture f;
    DeviceLoop loop;
    const auto c = run(loop, f, 100, 5, 5, Verdict::Stop);
    EXPECT_EQ(c.verdict, static_cast<int>(Verdict::Stop));
    EXPECT_EQ(c.stop, 1);
    EXPECT_EQ(c.iterations, 5);
}

TEST(DeviceLoop, LaunchFlagsAGuardThatConverges) {
    Fixture f;
    DeviceLoop loop;
    const auto c = run(loop, f, 100, 1000, 2, Verdict::Converged);
    EXPECT_EQ(c.verdict, static_cast<int>(Verdict::Stop));
    EXPECT_EQ(c.invalid, 1);
    EXPECT_EQ(c.iterations, 2);
}

TEST(DeviceLoop, LaunchRecapturesWhenTheKeyChanges) {
    Fixture f;
    DeviceLoop loop;
    EXPECT_EQ(run(loop, f, 100, 2, 1000, Verdict::Stop, 1).iterations, 2);
    EXPECT_EQ(run(loop, f, 100, 6, 1000, Verdict::Stop, 2).iterations, 6);
}

TEST(DeviceLoop, LaunchRejectsAnEmptyBudget) {
    Fixture f;
    DeviceLoop loop;
    EXPECT_THROW(loop.launch(f.stream, {1}, 0, {true}, [] {}),
                 std::invalid_argument);
    EXPECT_THROW(loop.launch(f.stream, {1}, 1, {}, [] {}),
                 std::invalid_argument);
}

} // namespace
