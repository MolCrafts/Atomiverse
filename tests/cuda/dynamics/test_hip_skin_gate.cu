#include <gtest/gtest.h>

#include <vector>

#include "../../../src/cuda/neighbor/nlist_impl.cuh"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend.cuh"

namespace {
thread_local int* forbidden_calls = nullptr;

class SyncAudit {
  public:
    SyncAudit() { forbidden_calls = &calls; }
    ~SyncAudit() { forbidden_calls = nullptr; }
    int calls = 0;
};

void record_sync() {
    if (forbidden_calls)
        ++*forbidden_calls;
}
} // namespace

extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    record_sync();
    return __real_hipStreamSynchronize(stream);
}

extern "C" hipError_t __real_hipEventSynchronize(hipEvent_t);
extern "C" hipError_t __wrap_hipEventSynchronize(hipEvent_t event) {
    record_sync();
    return __real_hipEventSynchronize(event);
}

extern "C" hipError_t __real_hipDeviceSynchronize();
extern "C" hipError_t __wrap_hipDeviceSynchronize() {
    record_sync();
    return __real_hipDeviceSynchronize();
}

extern "C" hipError_t __real_hipMemcpy(void*, const void*, size_t,
                                       hipMemcpyKind);
extern "C" hipError_t __wrap_hipMemcpy(void* dst, const void* src, size_t bytes,
                                       hipMemcpyKind kind) {
    record_sync();
    return __real_hipMemcpy(dst, src, bytes, kind);
}

namespace ATV::cuda::md::nlist {
namespace {

template <typename T>
std::vector<T> read_device(const T* data, std::size_t count) {
    std::vector<T> host(count);
    ATV_CUDA_CHECK(cudaMemcpy(host.data(), data, count * sizeof(T),
                              cudaMemcpyDeviceToHost));
    return host;
}

TEST(HipSkinGateTest,
     ClearGatePreservesListAndSetGateRebuildsInSameEvaluation) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10.0);
    frame.span(kAtom_x)[1] = 3.5;
    Backend backend;
    backend.init();
    backend.materialize(frame);
    NeighborList list{2.8, 1.0};
    list.build({backend.context(), backend.frame()});
    const auto launch = [&](int step) {
        {
            SyncAudit audit;
            list.launch({backend.context(), backend.frame(), 0, step});
            EXPECT_EQ(audit.calls, 0);
        }
        backend.sync();
    };

    launch(0);
    ASSERT_EQ(list.rebuild_count(), 1);
    const auto& pairs = list.pairs();
    const auto rows = read_device(pairs.cl_row_ptr, pairs.num_clusters + 1);
    const auto cols = read_device(pairs.cl_col_idx, rows.back());
    const auto masks = read_device(pairs.cl_mask, rows.back() * kMaskWords);
    const auto ids =
        read_device(pairs.cl_orig_index, pairs.num_clusters * kClusterSize);
    const auto generation = read_device(pairs.generation, 1);

    frame.span(kAtom_x)[1] += 0.3;
    backend.materialize(frame);
    launch(1);
    EXPECT_EQ(read_device(pairs.rebuilt, 1).front(), 0);
    EXPECT_EQ(list.rebuild_count(), 1);
    EXPECT_EQ(read_device(pairs.cl_row_ptr, rows.size()), rows);
    EXPECT_EQ(read_device(pairs.cl_col_idx, cols.size()), cols);
    EXPECT_EQ(read_device(pairs.cl_mask, masks.size()), masks);
    EXPECT_EQ(read_device(pairs.cl_orig_index, ids.size()), ids);
    EXPECT_EQ(read_device(pairs.generation, 1), generation);

    frame.span(kAtom_x)[1] += 0.3;
    backend.materialize(frame);
    launch(2);
    EXPECT_EQ(read_device(pairs.rebuilt, 1).front(), 1);
    EXPECT_EQ(list.rebuild_count(), 2);
    EXPECT_GT(read_device(pairs.generation, 1).front(), generation.front());
    ASSERT_EQ(read_device(pairs.cl_row_ptr, rows.size()), rows);
    EXPECT_NE(read_device(pairs.cl_mask, masks.size()), masks);
    list.destroy({backend.context(), backend.frame()});
    backend.shutdown();
}

TEST(HipSkinGateTest, GatedSpatialSortPreservesTieOrderAcrossTiles) {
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
