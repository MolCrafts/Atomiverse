/// @file tests/cuda/semiempirical/internal/test_nddo_rows.cu
/// @brief Complete molecular rows across a cluster boundary and after motion.
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_rows.cuh"
#include <gtest/gtest.h>
#include <set>
#include <utility>
#include <vector>

namespace
{
using ATV::cuda::semiempirical::internal::NddoRows;

TEST(NddoRows, PackRejectsMissingRowsAndRecoversAfterMotion)
{
    constexpr int count = ATV::cuda::kNeighborClusterSize + 1;
    ATV::cpu::Frame host(count);
    for (int i = 0; i < count; ++i)
    {
        host.span(ATV::kAtom_x)[i] = i;
        host.span(ATV::kAtom_y)[i] = host.span(ATV::kAtom_z)[i] = 0;
    }
    auto frame = ATV::cpu::to_cuda(host);
    ATV::cuda::Context ctx{};
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ctx.stream = stream;
    NddoRows rows;
    rows.reserve(count);
    EXPECT_THROW(rows.pack(ctx.md.pair_list, stream), std::invalid_argument);
    ATV::cuda::NeighborList provider(count, 0.);
    provider.build({ctx, frame});
    rows.require(ctx.md.pair_list);
    EXPECT_THROW(rows.pack(ctx.md.pair_list, stream), std::invalid_argument); // Built but never launched.
    auto check = [&](bool complete) {
        rows.pack(ctx.md.pair_list, stream);
        int invalid = -1;
        ASSERT_EQ(cudaMemcpyAsync(&invalid, rows.view().invalid, sizeof(int), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(invalid, complete ? 0 : 1);
        if (!complete)
            return;
        std::vector<int2> pairs(rows.size());
        ASSERT_EQ(cudaMemcpy(pairs.data(), rows.view().entries, pairs.size() * sizeof(int2), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        std::set<std::pair<int, int>> distinct;
        for (auto pair : pairs)
        {
            EXPECT_GT(pair.x, pair.y);
            EXPECT_GE(pair.y, 0);
            EXPECT_LT(pair.x, count);
            distinct.emplace(pair.x, pair.y);
        }
        EXPECT_EQ(distinct.size(), count * (count - 1) / 2);
    };
    for (double position : {32., 33.5, 67., 31.5})
    {
        const auto x = static_cast<ATV::cuda::pos_t>(position);
        ASSERT_EQ(cudaMemcpyAsync(frame.atoms.x + count - 1, &x, sizeof(x), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        provider.launch({ctx, frame});
        check(x < count); // One missing partner, then an entire tile missing.
    }
    // Change only the reverse direction. A half-list check would miss it.
    auto list = provider.pairs();
    ASSERT_EQ(cudaMemsetAsync(const_cast<std::uint64_t*>(list.cl_mask), 0, sizeof(std::uint32_t), stream), cudaSuccess);
    check(false);
    provider.destroy({ctx, frame});
    ATV::cuda::destroy(frame);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
} // namespace
