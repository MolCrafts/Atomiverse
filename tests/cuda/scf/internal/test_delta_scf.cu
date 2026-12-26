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
        ATV::cuda::Frame frame{};
        thrust::device_vector<SystemScalars> scalars(1);
        frame.scalars = scalars.data().get();
        thrust::device_vector<double> data(24);
        thrust::device_vector<int> flag(1, 1);
        auto* p = data.data().get();
        ATV::cuda::scf::SCFWorkspace ws{};
        UhfBeta beta{};
        ws.S = p;
        ws.C = beta.C = p;
        ws.eig = beta.eig = p + 4;
        ws.P = p + 6;
        beta.P = p + 10;
        ws.d_converged = flag.data().get();
        double identity[] = {1, 0, 0, 1};
        ATV_CUDA_CHECK(
            cudaMemcpy(p, identity, sizeof(identity), cudaMemcpyHostToDevice));
        delta.check({nullptr, frame, 0}, ws, beta);
        delta.check({nullptr, frame, 1}, ws, beta);
        // Later candidates cannot replace the accepted ground-state orbitals.
        double swapped[] = {0, 1, 1, 0};
        ATV_CUDA_CHECK(cudaMemcpy(p + 14, swapped, sizeof(swapped),
                                  cudaMemcpyHostToDevice));
        ws.C = p + 14;
        delta.check({nullptr, frame, 2}, ws, beta);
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
