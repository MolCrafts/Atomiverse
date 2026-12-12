#include <gtest/gtest.h>

#include <vector>

#include "../../../src/cuda/neighbor/nlist_impl.cuh"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend.cuh"

namespace ATV::cuda::md::nlist {
namespace {

template <typename T>
std::vector<T> read_device(const T* data, std::size_t count) {
    std::vector<T> host(count);
    ATV_CUDA_CHECK(cudaMemcpy(host.data(), data, count * sizeof(T),
                              cudaMemcpyDeviceToHost));
    return host;
}

TEST(SortAndCluster, LaunchRadixSortPreservesTieOrderAcrossTiles) {
    constexpr int count = 3073;
    constexpr int distinct_keys = 17;
    std::vector<std::uint32_t> keys(count);
    std::vector<int> values(count), expected;
    for (int i = 0; i < count; ++i) {
        keys[i] = (count - i) % distinct_keys;
        values[i] = i;
    }
    for (unsigned key = 0; key < distinct_keys; ++key)
        for (int i = 0; i < count; ++i)
            if (keys[i] == key)
                expected.push_back(i);
    DeviceVector<std::uint32_t> keys_in(count), keys_out(count);
    DeviceVector<int> values_in(count), values_out(count), gate(1);
    DeviceVector<char> library_temp;
    ATV_CUDA_CHECK(cudaMemcpy(keys_in.data(), keys.data(),
                              count * sizeof(keys[0]), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(values_in.data(), values.data(),
                              count * sizeof(int), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemset(values_out.data(), 0xff, count * sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(gate.data(), 0, sizeof(int)));
    launch_radix_sort(keys_in.data(), keys_out.data(), values_in.data(),
                      values_out.data(), count, library_temp, nullptr,
                      gate.data());
    EXPECT_EQ(read_device(values_out.data(), count),
              std::vector<int>(count, -1));
    ATV_CUDA_CHECK(cudaMemset(gate.data(), 1, sizeof(int)));
    launch_radix_sort(keys_in.data(), keys_out.data(), values_in.data(),
                      values_out.data(), count, library_temp, nullptr,
                      gate.data());
    EXPECT_EQ(read_device(values_out.data(), count), expected);
}

} // namespace
} // namespace ATV::cuda::md::nlist
