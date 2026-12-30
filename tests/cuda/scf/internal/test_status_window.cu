/// @file tests/cuda/scf/internal/test_status_window.cu
/// @brief `cuda::scf::internal::StatusWindow`: end of a device-decided loop.
#include "atomiverse/cuda/scf/internal/status_window.cuh"
#include <gtest/gtest.h>

namespace
{
struct Status
{
    int iterations, failed;
    [[nodiscard]] bool ended() const { return (iterations != 0) || (failed != 0); }
};

TEST(StatusWindow, NextStopsWithinTwoPublishedRecords)
{
    ATV::cuda::scf::internal::StatusWindow<Status> window(nullptr);
    Status* device = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(Status)));
    // The second pass starts from the finished state of the first.
    for (int pass = 0; pass < 2; ++pass)
    {
        const Status done{3 + pass, 0};
        ATV_CUDA_CHECK(cudaMemcpy(device, &done, sizeof(done), cudaMemcpyHostToDevice));
        window.reopen();
        EXPECT_TRUE(window.next());
        window.publish(device);
        if (window.next())
            window.publish(device);
        EXPECT_FALSE(window.next());
        EXPECT_EQ(window.finish().iterations, 3 + pass);
    }
    ATV_CUDA_CHECK(cudaFree(device));
}

TEST(StatusWindow, FinishReturnsUnfinishedRecordAtTheLimit)
{
    ATV::cuda::scf::internal::StatusWindow<Status> window(nullptr);
    Status* device = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(Status)));
    ATV_CUDA_CHECK(cudaMemset(device, 0, sizeof(Status)));
    for (int i = 0; i < 5; ++i)
    {
        ASSERT_TRUE(window.next());
        window.publish(device);
    }
    EXPECT_EQ(window.finish().iterations, 0);
    ATV_CUDA_CHECK(cudaFree(device));
}
} // namespace
