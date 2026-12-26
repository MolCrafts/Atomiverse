/// @file tests/cuda/minimize/internal/test_batch.cu
/// @brief Stream-ordered trace delivery independent of criterion polling.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
namespace control = ATV::cuda::minimizer::internal;

TEST(Batch, SubmitTraceRetainsOnlyWrittenRecordsAcrossSlotReuse) {
    control::Batch batch;
    std::vector<minimizer::OptRecord> trace;
    batch.trace = &trace;
    batch.prepare_trace(nullptr);
    constexpr BigInt wide = BigInt{1} << 40;
    constexpr auto n = control::TraceBlock::capacity;
    control::TraceBlock block{};
    block.size = n;
    for (int i = 0; i < n; ++i)
        block.records[i].step = wide - n + i;
    ATV_CUDA_CHECK(
        cudaMemcpy(batch.block, &block, sizeof(block), cudaMemcpyHostToDevice));
    batch.submit_trace(wide - 1, wide + 3, nullptr);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_TRUE(trace.empty());
    batch.submit_trace(wide, wide + 3, nullptr);
    block.size = 1;
    block.records[0].step = wide;
    ATV_CUDA_CHECK(
        cudaMemcpy(batch.block, &block, sizeof(block), cudaMemcpyHostToDevice));
    batch.submit_trace(wide + 3, wide + 3, nullptr);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ASSERT_EQ(trace.size(), n + 1);
    for (int i = 0; i <= n; ++i)
        EXPECT_EQ(trace[i].step, wide - n + i);
}
} // namespace
