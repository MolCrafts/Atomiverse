#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/tdhf_integrals.cuh"
#include <gtest/gtest.h>

TEST(TdhfIntegrals, TransformKeepsCoulombAndExchangePairsDistinct) {
    using namespace ATV::cuda;
    scf::SCFWorkspace ws;
    ws.n = 2;
    ws.n_occ = 1;
    scf::internal::TdhfIntegrals integrals(ws);
    // Identity coefficients. The eightfold symmetric tensor has
    // (01|01)=3 and (00|11)=7, so crossing the first pair swaps J and K.
    const double data[] = {1, 0, 0, 1, 0, 0, 0, 7, 0, 3,
                           3, 0, 0, 3, 3, 0, 7, 0, 0, 0};
    ATV_CUDA_CHECK(device_malloc(
        &ws.C, sizeof(data) + (integrals.scratch_size() + 2) * sizeof(double)));
    ws.ERI = ws.C + 4;
    ATV_CUDA_CHECK(
        cudaMemcpy(ws.C, data, sizeof(data), cudaMemcpyHostToDevice));
    cublasHandle_t blas{};
    ASSERT_EQ(CUBLAS_STATUS_SUCCESS, cublasCreate(&blas));
    double* out = ws.ERI + 16;
    integrals.transform(blas, out + 2, out, out + 1);
    double values[2];
    ATV_CUDA_CHECK(
        cudaMemcpy(values, out, sizeof(values), cudaMemcpyDeviceToHost));
    cublasDestroy(blas);
    cudaFree(ws.C);
    EXPECT_DOUBLE_EQ(values[0], 3);
    EXPECT_DOUBLE_EQ(values[1], 7);
}
