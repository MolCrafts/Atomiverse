#include "atomiverse/cuda/scf/internal/uccsd.cuh"
#include <gtest/gtest.h>
#include <set>
#include <tuple>
namespace {
using ATV::cuda::scf::internal::Excitation;
TEST(Excitation, UnpackCoversEachAllowedAmplitudeOnce) {
    // Five orbitals, three alpha and two beta occupied.
    std::set<std::tuple<int, int, int, int>> seen;
    for (int k = 0; k < 54; ++k) {
        auto [i, j, a, b] = Excitation::unpack(k, 5, 3, 2);
        ASSERT_TRUE(i >= 0 && i < 5 && a >= 0 && a < 5);
        EXPECT_EQ(i < 3, a < 2);
        if (j == -1)
            EXPECT_EQ(b, -1);
        else {
            ASSERT_TRUE(j >= 0 && j < 5 && b >= 0 && b < 5);
            EXPECT_EQ(j < 3, b < 2);
            if ((i < 3) == (j < 3))
                EXPECT_TRUE(i > j && a > b);
            else
                EXPECT_TRUE(i < 3);
        }
        EXPECT_TRUE(seen.emplace(i, j, a, b).second);
    }
}
TEST(UccsdWindow, NextStopsWithinTwoPublishedChunks) {
    struct Status {
        int iterations, failed;
    };
    ATV::cuda::scf::internal::UccsdWindow<Status> window(nullptr);
    Status* device = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(Status)));
    ATV_CUDA_CHECK(cudaMemset(device, 1, sizeof(Status)));
    EXPECT_TRUE(window.next());
    window.publish(device);
    if (window.next())
        window.publish(device);
    EXPECT_FALSE(window.next());
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV_CUDA_CHECK(cudaFree(device));
}
} // namespace
