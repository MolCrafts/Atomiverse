#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/internal/cc_diis.cuh"
#include <gtest/gtest.h>

namespace {
__global__ void retry(double* out) {
    // Chronological slots 7,0,1. Oldest duplicates slot 0. Removing it
    // leaves orthogonal errors of norms 1 and 2 with weights .8 and .2.
    double gram[64]{}, history[8]{};
    gram[63] = gram[7] = gram[56] = gram[0] = 1;
    gram[9] = 4;
    history[7] = 100;
    history[0] = 2;
    history[1] = 7;
    int kept =
        ATV::cuda::scf::internal::mix_amplitudes(9, 3, 1, gram, history, out);
    if (!threadIdx.x)
        out[1] = kept;
}
} // namespace
TEST(CcDiis, MixAmplitudesDropsOldestSingularPairAcrossWrap) {
    double *device, host[2]{};
    ASSERT_EQ(cudaSuccess, ATV::cuda::device_malloc(&device, sizeof(host)));
    retry<<<1, 64>>>(device);
    EXPECT_EQ(cudaSuccess,
              cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    EXPECT_EQ(cudaSuccess, cudaFree(device));
    EXPECT_DOUBLE_EQ(host[0], 3.);
    EXPECT_EQ(host[1], 2);
}
