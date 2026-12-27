#include "../../../../src/cuda/gpw/internal/compact_grid.cuh"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include <algorithm>
#include <gtest/gtest.h>
#include <vector>

namespace {
using namespace ATV::cuda::gpw::internal;
TEST(CompactGrid, CompactPotentialKernelMirrorsSignedSparseContributions) {
    constexpr int n = 3, points = 1031;
    ATV::cpu::gpw::CompactBasisGrid grid;
    grid.npts = points;
    grid.weight = 0.25;
    grid.off.push_back(0);
    std::vector<double> v;
    for (int i = 0; i < points; ++i) {
        grid.gidx.push_back(i);
        grid.fu.insert(grid.fu.end(), {i % 2, 2});
        grid.fv.insert(grid.fv.end(), {1., -0.5});
        grid.off.push_back(grid.fu.size());
        // All partial sums are exact in FP64 regardless of block order.
        v.push_back(i % 3 == 0 ? 0x1p40 : i % 3 == 1 ? 1. : -0x1p40);
    }
    const auto expected = ATV::cpu::gpw::integrate_potential(grid, n, v);
    struct Data {
        long index[points];
        std::size_t off[points + 1];
        int fu[2 * points];
        double fv[2 * points], v[points], matrix[n * n];
    } host{}, *device;
    std::copy(grid.gidx.begin(), grid.gidx.end(), host.index);
    std::copy(grid.off.begin(), grid.off.end(), host.off);
    std::copy(grid.fu.begin(), grid.fu.end(), host.fu);
    std::copy(grid.fv.begin(), grid.fv.end(), host.fv);
    std::copy(v.begin(), v.end(), host.v);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, sizeof(host)));
    ATV_CUDA_CHECK(
        cudaMemcpy(device, &host, sizeof(host), cudaMemcpyHostToDevice));
    DeviceCbgView view{device->index, device->off, device->fu, device->fv,
                       nullptr,       points,      points};
    compact_potential_kernel<<<(points - 1) / compact_warps + 1,
                               dim3(32, compact_warps)>>>(
        view, n, grid.weight, device->v, {device->matrix, nullptr});
    ATV_CUDA_CHECK(cudaGetLastError());
    complete_symmetric_kernel<<<1, 32>>>(n, device->matrix);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpy(host.matrix, device->matrix, sizeof(host.matrix),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaFree(device));
    for (int i = 0; i < n * n; ++i)
        EXPECT_EQ(host.matrix[i], expected[i]);
}
} // namespace
