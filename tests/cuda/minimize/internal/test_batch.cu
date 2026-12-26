/// @file tests/cuda/minimize/internal/test_batch.cu
/// @brief Stream-ordered trace delivery independent of criterion polling.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
namespace control = ATV::cuda::minimizer::internal;

TEST(Batch, PublishRetainsOnlyWrittenRecordsAcrossSlotReuse) {
    control::Batch batch;
    std::vector<minimizer::OptRecord> trace;
    batch.trace = &trace;
    batch.prepare(true, nullptr);
    control::State state{};
    ATV_CUDA_CHECK(cudaMemcpy(batch.device, &state, sizeof(state),
                              cudaMemcpyHostToDevice));
    constexpr BigInt wide = BigInt{1} << 40;
    constexpr auto n = control::TraceBlock::capacity;
    control::TraceBlock block{};
    block.size = n;
    for (int i = 0; i < n; ++i)
        block.records[i].step = wide - n + i;
    ATV_CUDA_CHECK(
        cudaMemcpy(batch.block, &block, sizeof(block), cudaMemcpyHostToDevice));
    EXPECT_EQ(batch.next_chunk(wide), n);
    batch.publish(nullptr);
    EXPECT_EQ(batch.next_chunk(3), 3);
    block.size = 1;
    block.records[0].step = wide;
    ATV_CUDA_CHECK(
        cudaMemcpy(batch.block, &block, sizeof(block), cudaMemcpyHostToDevice));
    batch.publish(nullptr);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ASSERT_EQ(trace.size(), n + 1);
    for (int i = 0; i <= n; ++i)
        EXPECT_EQ(trace[i].step, wide - n + i);
}

TEST(Batch, NextChunkStopsAfterTerminalEvenIfLaterPublicationIsEnabled) {
    control::Batch batch;
    batch.prepare(false, nullptr);
    ASSERT_EQ(batch.block, nullptr);
    control::State state{};
    for (int enabled : {0, 1}) {
        state.enabled = enabled;
        ATV_CUDA_CHECK(cudaMemcpy(batch.device, &state, sizeof(state),
                                  cudaMemcpyHostToDevice));
        batch.publish(nullptr);
    }
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(batch.next_chunk(BigInt{1} << 40), 0);
}

TEST(Batch, NextChunkLimitsHostComponentsToOneLaunch) {
    control::Batch batch;
    batch.single_step = true;
    batch.prepare(false, nullptr);
    constexpr BigInt wide = BigInt{1} << 40;
    ASSERT_EQ(batch.next_chunk(wide), 1);
    ATV_CUDA_CHECK(cudaMemset(batch.device, 0, sizeof(control::State)));
    batch.publish(nullptr);
    EXPECT_EQ(batch.next_chunk(wide), 0);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
}

TEST(Batch, PublishRetiresFailedDeliveryAndPreservesError) {
    control::Batch batch;
    batch.prepare(true, nullptr);
    control::State state{};
    ATV_CUDA_CHECK(cudaMemcpy(batch.device, &state, sizeof(state),
                              cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemset(batch.block, 0xff, sizeof(int)));
    batch.publish(nullptr);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(batch.next_chunk(1), 0);
    ASSERT_TRUE(batch.delivery_error);
    EXPECT_THROW(std::rethrow_exception(batch.delivery_error),
                 std::logic_error);
}
} // namespace
