#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;
using namespace ATV::cuda::scf::internal;

TEST(DeltaScf, SelectBreaksTiesByOriginalIndexAndRefreshesOnlyMom) {
    // Promote e0 to e1. A 45-degree rotation has equal projections.
    // A subsequent 75-degree rotation from e1 distinguishes live and frozen.
    cublasHandle_t handle;
    ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
    for (auto style : {cpu::scf::MomStyle::MOM, cpu::scf::MomStyle::IMOM}) {
        DeltaScf delta(2, 1, 0, style, nullptr);
        thrust::device_vector<double> data(24);
        auto* p = data.data().get();
        ATV::cuda::scf::SCFWorkspace ws{};
        UhfBeta beta{};
        ws.S = p;
        ws.C = beta.C = p;
        ws.P = p + 6;
        beta.P = p + 10;
        double identity[] = {1, 0, 0, 1};
        ATV_CUDA_CHECK(
            cudaMemcpy(p, identity, sizeof(identity), cudaMemcpyHostToDevice));
        delta.promote(handle, ws, beta, 0, 1);
        double x = std::sqrt(0.5);
        double first[] = {x, x, -x, x},
               second[] = {std::sin(1.31), std::cos(1.31), -std::cos(1.31),
                           std::sin(1.31)};
        for (auto* C : {first, second}) {
            ATV_CUDA_CHECK(
                cudaMemcpy(p + 14, C, sizeof(first), cudaMemcpyHostToDevice));
            ATV_CUDA_CHECK(
                cudaMemcpy(p + 18, C, sizeof(first), cudaMemcpyHostToDevice));
            auto* occupied = delta.select(0, handle, p + 14, p + 18, ws.S);
            double value;
            ATV_CUDA_CHECK(cudaMemcpy(&value, occupied, sizeof(double),
                                      cudaMemcpyDeviceToHost));
            EXPECT_DOUBLE_EQ(
                value,
                C[C == first || style == cpu::scf::MomStyle::MOM ? 0 : 2]);
        }
    }
    EXPECT_EQ(cublasDestroy(handle), CUBLAS_STATUS_SUCCESS);
}
} // namespace
