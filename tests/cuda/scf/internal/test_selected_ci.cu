#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/internal/selected_ci.cuh"
#include <gtest/gtest.h>

namespace {
constexpr std::uint64_t mask = 0x80201000000015ULL;
__global__ void signs(int* out) {
    int i = blockIdx.x, a = threadIdx.x;
    if ((mask >> i & 1) && !(mask >> a & 1))
        out[i * 56 + a] = ATV::cuda::scf::internal::excitation_sign(mask, i, a);
}
} // namespace

TEST(SelectedCI, ExcitationSignMatchesCpuAcrossWordBoundary) {
    int* device = nullptr;
    int host[56 * 56];
    ASSERT_EQ(ATV::cuda::device_malloc(&device, sizeof(host)), cudaSuccess);
    signs<<<56, 56>>>(device);
    auto status =
        cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost);
    EXPECT_EQ(cudaFree(device), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    for (int i = 0; i < 56; ++i)
        for (int a = 0; a < 56; ++a)
            if ((mask >> i & 1) && !(mask >> a & 1))
                EXPECT_EQ(host[i * 56 + a],
                          ATV::cpu::scf::jw_single_sign(mask, i, a));
}
