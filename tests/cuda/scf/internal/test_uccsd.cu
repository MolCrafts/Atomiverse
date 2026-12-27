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
TEST(Excitation, UnpackPreservesSectorOffsetsWhenPairsAreAbsent) {
    auto entry = [](int rank, int n, int na, int nb) {
        auto [i, j, a, b] = Excitation::unpack(rank, n, na, nb);
        return std::tuple{i, j, a, b};
    };
    // In CPU packing order the 5-orbital sectors have sizes 6,3,6,3,36.
    EXPECT_EQ(entry(5, 5, 3, 2), std::make_tuple(2, -1, 1, -1));
    EXPECT_EQ(entry(6, 5, 3, 2), std::make_tuple(1, 0, 1, 0));
    EXPECT_EQ(entry(8, 5, 3, 2), std::make_tuple(2, 1, 1, 0));
    EXPECT_EQ(entry(9, 5, 3, 2), std::make_tuple(3, -1, 2, -1));
    EXPECT_EQ(entry(15, 5, 3, 2), std::make_tuple(4, 3, 3, 2));
    EXPECT_EQ(entry(17, 5, 3, 2), std::make_tuple(4, 3, 4, 3));
    EXPECT_EQ(entry(18, 5, 3, 2), std::make_tuple(0, 3, 0, 2));
    EXPECT_EQ(entry(53, 5, 3, 2), std::make_tuple(2, 4, 1, 4));
    EXPECT_EQ(entry(2, 2, 1, 1), std::make_tuple(0, 1, 0, 1));
    EXPECT_EQ(entry(0, 3, 3, 1), std::make_tuple(3, -1, 0, -1));
    EXPECT_EQ(entry(0, 3, 1, 0), std::make_tuple(0, -1, 0, -1));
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
