/// @file tests/cuda/device/test_device_manager.cu
/// @brief cuda::DeviceManager — enumeration, per-device streams, P2P enable.

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/cuda/device/device_manager.cuh"

using namespace ATV;

TEST(DeviceManager, ConstructorEnumeratesDevicesAndCreatesStreams) {
    cuda::DeviceManager dm; // all visible GPUs
    EXPECT_GE(dm.count(), 1);
    for (int i = 0; i < dm.count(); ++i) {
        EXPECT_EQ(dm.device_id(i), i);
        EXPECT_NE(dm.stream(i), nullptr);
        EXPECT_NE(dm.defer_stream(i), nullptr);
        EXPECT_NO_THROW(dm.set_device(i));
        EXPECT_TRUE(dm.peer_enabled(i, i)); // self is always "enabled"
    }
}

TEST(DeviceManager, ConstructorRespectsRequestedCount) {
    cuda::DeviceManager dm(1);
    EXPECT_EQ(dm.count(), 1);
}

// Registered only on hosts with >= 2 GPUs (ATV_TEST_GPUS).
TEST(DeviceManager, AllPeersEnabledReportsPeerCapabilityOnTwoGpus) {
    cuda::DeviceManager dm;
    ASSERT_GE(dm.count(), 2);
    // Peer access is enabled exactly where the topology offers it (every
    // ordered pair of an NVLink mesh; none across a PCIe switch without P2P).
    bool every_pair = true;
    for (int a = 0; a < dm.count(); ++a)
        for (int b = 0; b < dm.count(); ++b) {
            if (a == b)
                continue;
            int can = 0;
            ASSERT_EQ(
                cudaDeviceCanAccessPeer(&can, dm.device_id(a), dm.device_id(b)),
                cudaSuccess);
            EXPECT_EQ(dm.peer_enabled(a, b), can != 0) << a << " -> " << b;
            every_pair = every_pair && can != 0;
        }
    EXPECT_EQ(dm.all_peers_enabled(), every_pair);
    // A peer copy between slot 0 and slot 1 is exact either way (direct
    // P2P, or staged through the host without it).
    cuda::DeviceManager& d = dm;
    const size_t N = 1u << 20;
    int *a0 = nullptr, *a1 = nullptr;
    d.set_device(0);
    ASSERT_EQ(cudaMalloc(&a0, N * sizeof(int)), cudaSuccess);
    d.set_device(1);
    ASSERT_EQ(cudaMalloc(&a1, N * sizeof(int)), cudaSuccess);
    std::vector<int> host(N), back(N);
    for (size_t k = 0; k < N; ++k)
        host[k] = static_cast<int>(k * 2654435761u);
    d.set_device(0);
    ASSERT_EQ(
        cudaMemcpy(a0, host.data(), N * sizeof(int), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpyPeer(a1, 1, a0, 0, N * sizeof(int)), cudaSuccess);
    d.set_device(1);
    ASSERT_EQ(
        cudaMemcpy(back.data(), a1, N * sizeof(int), cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(host, back);
    cudaFree(a0);
    cudaFree(a1);
}
