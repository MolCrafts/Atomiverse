/// @file tests/cuda/neighbor/test_nlist_impl.cu
/// @brief Unit tests of the device kernels declared in the private header
///        src/cuda/neighbor/nlist_impl.cuh, each launched on hand-built inputs:
///        `launch_large_cluster_bounds`, `launch_count_cluster_pairs`,
///        `launch_fill_cluster_pairs`, `launch_bake_csr_exclusions` and
///        `launch_skin_gate` (OpenMM CS=32 cluster pairs with real
///        interaction masks).
///
/// The suite is `NlistImpl`: the header declares free functions.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../../src/cuda/neighbor/nlist_impl.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"

namespace {

// Kernel inputs with a wide cluster whose center is far from its nearest
// neighbor, and a partial final hierarchy group (35 clusters / 32).
struct WideClusterBounds {
    static constexpr int count = 35;
    static constexpr int groups = 2;
    ATV::cuda::md::nlist::DeviceVector<ATV::cuda::force_t> atoms{6 * count};
    ATV::cuda::md::nlist::DeviceVector<ATV::cuda::force_t> large{6 * groups};
    ATV::cuda::Box box{};

    WideClusterBounds() {
        using ATV::cuda::force_t;
        std::vector<force_t> host(6 * count);
        for (int i = 0; i < count; ++i) {
            force_t x = i == 0   ? force_t(0)
                        : i == 1 ? force_t(100.5)
                                 : force_t(100 + 10 * i);
            host[i] = x;
            host[3 * count + i] = i == 0 ? force_t(100) : x;
        }
        std::vector<force_t> coarse(6 * groups);
        for (int group = 0; group < groups; ++group) {
            int begin = group * 32, end = std::min(begin + 32, count);
            for (int axis = 0; axis < 3; ++axis) {
                coarse[axis * groups + group] =
                    *std::min_element(host.begin() + axis * count + begin,
                                      host.begin() + axis * count + end);
                coarse[(axis + 3) * groups + group] =
                    *std::max_element(host.begin() + (axis + 3) * count + begin,
                                      host.begin() + (axis + 3) * count + end);
            }
        }
        cudaMemcpy(atoms.data(), host.data(), host.size() * sizeof(force_t),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(large.data(), coarse.data(), coarse.size() * sizeof(force_t),
                   cudaMemcpyHostToDevice);
        box.ortho = true;
    }

    ATV::cuda::md::nlist::ClusterBounds bounds() const {
        auto* p = atoms.data();
        return {p,
                p + count,
                p + 2 * count,
                p + 3 * count,
                p + 4 * count,
                p + 5 * count};
    }
};

struct ExclusionMaskInput {
    ATV::cuda::md::nlist::DeviceVector<int> rows{2}, columns{1}, index{32},
        slots{4};
    ATV::cuda::md::nlist::DeviceVector<int> offsets{5}, partners{4};
    ATV::cuda::md::nlist::DeviceVector<std::uint64_t> masks{16};
    std::vector<std::uint32_t> initial = std::vector<std::uint32_t>(32, 15);

    ExclusionMaskInput() {
        const int host_rows[] = {0, 1}, host_columns[] = {0};
        const int host_offsets[] = {0, 1, 2, 3, 4};
        const int host_partners[] = {3, 2, 1, 0};
        std::vector<int> host_index(32, -1);
        host_index[0] = 2;
        host_index[1] = 0;
        host_index[2] = 3;
        host_index[3] = 1;
        const int host_slots[] = {1, 3, 0, 2};
        for (int i = 0; i < 4; ++i)
            initial[i] &= ~(1u << i);
        cudaMemcpy(slots.data(), host_slots, sizeof(host_slots),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(rows.data(), host_rows, sizeof(host_rows),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(columns.data(), host_columns, sizeof(host_columns),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(index.data(), host_index.data(),
                   host_index.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(offsets.data(), host_offsets, sizeof(host_offsets),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(partners.data(), host_partners, sizeof(host_partners),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(masks.data(), initial.data(),
                   initial.size() * sizeof(std::uint32_t),
                   cudaMemcpyHostToDevice);
    }
};

} // namespace

TEST(NlistImpl, LaunchComputeCsrMasksKeepsDistinctCoincidentSites) {
    using namespace ATV::cuda::md::nlist;
    ExclusionMaskInput input;
    DeviceVector<ATV::cuda::pos_t> axis(32);
    ASSERT_EQ(cudaSuccess,
              cudaMemset(axis.data(), 0, 32 * sizeof(ATV::cuda::pos_t)));
    ATV::cuda::Box box{};
    box.ortho = true;
    launch_compute_csr_masks<ATV::cuda::force_t>(
        axis.data(), axis.data(), axis.data(), input.rows.data(),
        input.columns.data(), input.index.data(), 1, 1, 1, box,
        input.masks.data());
    std::vector<std::uint32_t> actual(32);
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(actual.data(), input.masks.data(),
                         32 * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 32; ++i)
        EXPECT_EQ(actual[i], i < 4 ? input.initial[i] : 0u);
}

TEST(NlistImpl, LaunchLargeClusterBoundsIncludesPartialFinalGroup) {
    using namespace ATV::cuda::md::nlist;
    WideClusterBounds input;
    DeviceVector<ATV::cuda::force_t> output(6 * WideClusterBounds::groups);
    launch_large_cluster_bounds(input.bounds(), WideClusterBounds::count,
                                output.data());
    std::vector<ATV::cuda::force_t> actual(output.size());
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(actual.data(), output.data(),
                         actual.size() * sizeof(ATV::cuda::force_t),
                         cudaMemcpyDeviceToHost));
    EXPECT_EQ(actual[0], 0);
    EXPECT_EQ(actual[1], 420);
    EXPECT_EQ(actual[6], 410);
    EXPECT_EQ(actual[7], 440);
    for (int i : {2, 3, 4, 5, 8, 9, 10, 11})
        EXPECT_EQ(actual[i], 0);
}

TEST(NlistImpl, LaunchCountClusterPairsCountsWideClustersBeyondCenterStencil) {
    using namespace ATV::cuda::md::nlist;
    WideClusterBounds input;
    DeviceVector<int> counts(WideClusterBounds::count);
    launch_count_cluster_pairs<ATV::cuda::force_t>(
        input.bounds(), input.large.data(), WideClusterBounds::count, false,
        ATV::cuda::force_t(1), input.box, counts.data());
    std::vector<int> actual(WideClusterBounds::count);
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(actual.data(), counts.data(),
                         actual.size() * sizeof(int), cudaMemcpyDeviceToHost));
    // Each cluster sees itself. The 0.5-Angstrom gap between the first wide
    // cluster and the next point adds both directed CSR entries.
    EXPECT_EQ(actual[0], 2);
    EXPECT_EQ(actual[1], 2);
    for (int i = 2; i < WideClusterBounds::count; ++i)
        EXPECT_EQ(actual[i], 1) << "cluster " << i;
}

TEST(NlistImpl, LaunchFillClusterPairsMatchesExactOffsets) {
    using namespace ATV::cuda::md::nlist;
    WideClusterBounds input;
    std::vector<int> rows(WideClusterBounds::count + 1, 0);
    for (int i = 0; i < WideClusterBounds::count; ++i)
        rows[i + 1] = rows[i] + (i < 2 ? 2 : 1);
    DeviceVector<int> device_rows(rows.size()), columns(rows.back());
    cudaMemcpy(device_rows.data(), rows.data(), rows.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    DeviceVector<int> overflow(1);
    ASSERT_EQ(cudaSuccess, cudaMemset(overflow.data(), 0, sizeof(int)));
    launch_fill_cluster_pairs<ATV::cuda::force_t>(
        input.bounds(), input.large.data(), WideClusterBounds::count, false,
        ATV::cuda::force_t(1), input.box, device_rows.data(), columns.data(),
        overflow.data());
    std::vector<int> actual(rows.back());
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(actual.data(), columns.data(),
                         actual.size() * sizeof(int), cudaMemcpyDeviceToHost));
    EXPECT_EQ(actual[0], 0);
    EXPECT_EQ(actual[1], 1);
    EXPECT_EQ(actual[2], 0);
    EXPECT_EQ(actual[3], 1);
    for (int i = 2; i < WideClusterBounds::count; ++i)
        EXPECT_EQ(actual[rows[i]], i) << "cluster " << i;
}

TEST(NlistImpl, LaunchFillClusterPairsEmptiesCsrOnOverflow) {
    using namespace ATV::cuda::md::nlist;
    WideClusterBounds input;
    std::vector<int> rows(WideClusterBounds::count + 1, 0);
    for (int i = 0; i < WideClusterBounds::count; ++i)
        rows[i + 1] = rows[i] + (i < 2 ? 2 : 1);
    DeviceVector<int> device_rows(rows.size()), columns(rows.back());
    cudaMemcpy(device_rows.data(), rows.data(), rows.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    DeviceVector<int> overflow(1);
    // An outgrown reserve empties the CSR instead of writing past it.
    ASSERT_EQ(cudaSuccess, cudaMemset(overflow.data(), 1, sizeof(int)));
    launch_fill_cluster_pairs<ATV::cuda::force_t>(
        input.bounds(), input.large.data(), WideClusterBounds::count, false,
        ATV::cuda::force_t(1), input.box, device_rows.data(), columns.data(),
        overflow.data());
    std::vector<int> emptied(rows.size(), -1);
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(emptied.data(), device_rows.data(),
                         emptied.size() * sizeof(int), cudaMemcpyDeviceToHost));
    EXPECT_EQ(emptied, std::vector<int>(rows.size(), 0));
}

TEST(NlistImpl, LaunchBakeCsrExclusionsUsesOriginalIndicesAndClearsPadding) {
    ExclusionMaskInput input;
    EXPECT_TRUE(ATV::cuda::md::nlist::launch_bake_csr_exclusions(
        input.rows.data(), input.columns.data(), input.index.data(),
        input.slots.data(), 4, nullptr, 1, input.offsets.data(),
        input.partners.data(), 0.0, input.masks.data()));
    std::vector<std::uint32_t> actual(32);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), input.masks.data(),
                                      actual.size() * sizeof(std::uint32_t),
                                      cudaMemcpyDeviceToHost));
    EXPECT_EQ(actual[0], 6u);
    EXPECT_EQ(actual[1], 9u);
    EXPECT_EQ(actual[2], 9u);
    EXPECT_EQ(actual[3], 6u);
    for (int i = 4; i < 32; ++i)
        EXPECT_EQ(actual[i], 0u) << "padded slot " << i;
}

TEST(NlistImpl, LaunchBakeCsrExclusionsKeepsGeometricMaskForPartialScale) {
    ExclusionMaskInput input;
    EXPECT_FALSE(ATV::cuda::md::nlist::launch_bake_csr_exclusions(
        input.rows.data(), input.columns.data(), input.index.data(),
        input.slots.data(), 4, nullptr, 1, input.offsets.data(),
        input.partners.data(), 0.5, input.masks.data()));
    std::vector<std::uint32_t> actual(32);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(actual.data(), input.masks.data(),
                                      actual.size() * sizeof(std::uint32_t),
                                      cudaMemcpyDeviceToHost));
    EXPECT_EQ(actual, input.initial);
}

#ifndef ATV_GPU_HIP
TEST(NlistImpl, LaunchSkinGateDecidesCurrentPeriodicMotionOnDevice) {
    using namespace ATV::cuda::md::nlist;
    using ATV::cuda::force_t;
    constexpr int n = 257;
    // Slot k holds atom k; the slots of the last cluster past n are pads.
    constexpr int slots = ((n + 31) / 32) * 32;
    DeviceVector<force_t> x(n), ref(slots), zero(slots);
    DeviceVector<force_t> cl_x(slots), cl_y(slots), cl_z(slots);
    DeviceVector<int> orig(slots);
    DeviceVector<ATV::cuda::ClusterImage> images(slots / 32);
    std::vector<int> host_orig(slots, -1);
    for (int k = 0; k < n; ++k)
        host_orig[k] = k;
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(orig.data(), host_orig.data(), slots * sizeof(int),
                         cudaMemcpyHostToDevice));
    DeviceVector<Control> control(1);
    DeviceVector<int> body_ran(1);
    std::vector<force_t> host(n, 0), reference(slots, 0);
    reference[0] = force_t(9.9);
    host[0] = force_t(0.1);     // Only 0.2 A across the periodic face.
    host[n - 1] = force_t(0.6); // The partial final block must request rebuild.
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(ref.data(), reference.data(), slots * sizeof(force_t),
                         cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemset(zero.data(), 0, slots * sizeof(force_t)));
    ASSERT_EQ(cudaSuccess, cudaMemset(control.data(), 0, sizeof(Control)));
    ATV::cuda::Box box{};
    box.ortho = true;
    for (int d = 0; d < 3; ++d) {
        box.cell[4 * d] = 10;
        box.inv_l[d] = 0.1;
        box.periodic[d] = true;
    }

    // gate → IF(body): the body only records that it ran.
    cudaStream_t cs = nullptr;
    ASSERT_EQ(cudaSuccess,
              cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaSuccess, cudaGraphCreate(&graph, 0));
    cudaGraphConditionalHandle handle;
    ASSERT_EQ(cudaSuccess, cudaGraphConditionalHandleCreate(
                               &handle, graph, 0, cudaGraphCondAssignDefault));
    constexpr auto mode = cudaStreamCaptureModeThreadLocal;
    cudaGraph_t captured = nullptr;
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCaptureToGraph(cs, graph, nullptr,
                                                         nullptr, 0, mode));
    ClusterSlots cluster;
    cluster.orig_index = orig.data();
    cluster.num_slots = slots;
    cluster.ref_x = ref.data();
    cluster.ref_y = zero.data();
    cluster.ref_z = zero.data();
    cluster.cl_x = cl_x.data();
    cluster.cl_y = cl_y.data();
    cluster.cl_z = cl_z.data();
    cluster.images = images.data();
    cluster.image_cut = 1.0;
    launch_skin_gate<force_t>(cluster, x.data(), zero.data(), zero.data(), 1.0,
                              box, nullptr, control.data(), handle, cs);
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(cs, &captured));
    cudaGraphNode_t gate = nullptr;
    std::size_t roots = 1;
    ASSERT_EQ(cudaSuccess, cudaGraphGetRootNodes(graph, &gate, &roots));
    ASSERT_EQ(roots, 1u);
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeIf;
    params.conditional.size = 1;
    cudaGraphNode_t branch = nullptr;
    ASSERT_EQ(cudaSuccess,
              cudaGraphAddNode(&branch, graph, &gate, nullptr, 1, &params));
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCaptureToGraph(
                               cs, params.conditional.phGraph_out[0], nullptr,
                               nullptr, 0, mode));
    ASSERT_EQ(cudaSuccess,
              cudaMemsetAsync(body_ran.data(), 1, sizeof(int), cs));
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(cs, &captured));
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&exec, graph, 0));

    for (int pass = 0; pass < 2; ++pass) {
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(x.data(), host.data(), n * sizeof(force_t),
                             cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemset(body_ran.data(), 0, sizeof(int)));
        ASSERT_EQ(cudaSuccess, cudaGraphLaunch(exec, cs));
        ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(cs));
        Control c{};
        int ran = 0;
        ASSERT_EQ(cudaSuccess, cudaMemcpy(&c, control.data(), sizeof(Control),
                                          cudaMemcpyDeviceToHost));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(&ran, body_ran.data(), sizeof(int),
                                          cudaMemcpyDeviceToHost));
        // Pass 0: only the tail atom moved past skin/2 (the periodic crossing
        // is 0.2 A). Pass 1: nothing moved; the gate re-arms itself.
        EXPECT_EQ(c.rebuilt, pass == 0 ? 1 : 0);
        EXPECT_EQ(ran != 0, pass == 0);
        EXPECT_EQ(c.rebuilds, 1);
        EXPECT_GT(c.generation, 0ULL);
        EXPECT_EQ(c.motion, 0);
        EXPECT_EQ(c.done, 0u);
        // The same read published every slot's live position.
        std::vector<force_t> published(n);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(published.data(), cl_x.data(), n * sizeof(force_t),
                             cudaMemcpyDeviceToHost));
        EXPECT_EQ(published, host);
        host[n - 1] = 0;
    }
    ASSERT_EQ(cudaSuccess, cudaGraphExecDestroy(exec));
    ASSERT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    ASSERT_EQ(cudaSuccess, cudaStreamDestroy(cs));
}
#endif
