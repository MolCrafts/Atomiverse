/// @file tests/cuda/scf/internal/test_rhf_density.cu
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/hermite_integrals.cuh"
#include "atomiverse/cuda/scf/internal/rhf_density.cuh"
#include <gtest/gtest.h>

TEST(RHFDensity,
     StepRestoresCoreNormalizationAndPairsPhysicalFockWithInputDensity) {
    using namespace ATV;
    ATV::cuda::Frame frame;
    for (bool sp : {false, true}) {
        SCOPED_TRACE(sp);
        ATV::cuda::scf::SCFWorkspace ws;
        ws.device_sp_shells = sp;
        if (!sp)
            ws.hermite =
                std::make_shared<ATV::cuda::scf::internal::HermiteIntegrals>();
        ws.n = 1;
        // One orbital with roundoff in its norm. Input P = 1, output P = 2.
        double values[] = {1 + 0x1p-47, 0, 1, 1, 0, -400, -300, 0, 10};
        double* data = nullptr;
        ATV_CUDA_CHECK(cudaMalloc(&data, sizeof(values)));
        ATV_CUDA_CHECK(
            cudaMemcpy(data, values, sizeof(values), cudaMemcpyHostToDevice));
        ws.C = data;
        ws.C_prime = data + 1;
        ws.X = data + 2;
        ws.P = data + 3;
        ws.P_old = data + 4;
        ws.Hcore = data + 5;
        ws.work = data + 6;
        ws.d_scalar_scratch = data + 7;
        ws.d_V_nuc = data + 8;
        ATV_CUDA_CHECK(cudaMalloc(&frame.scalars, sizeof(SystemScalars)));
        ATV::cuda::scf::internal::RHFDensity density{1};
        const ATV::cuda::scf::internal::SolverContext ctx{nullptr, frame, 1};
        density.build(ctx, ws);
        density.step(ctx, ws);
        double energy;
        ATV_CUDA_CHECK(
            cudaMemcpy(values, data, sizeof(values), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(&energy, &frame.scalars->energy,
                                  sizeof(energy), cudaMemcpyDeviceToHost));
        EXPECT_DOUBLE_EQ(values[3], 2.);
        // The s/p path extrapolates the Fock and uses the output density.
        EXPECT_DOUBLE_EQ(energy, (sp ? -690 : -340) * units::kHartreeInEv);
        density.destroy();
        cudaFree(frame.scalars);
        cudaFree(data);
    }
}

TEST(RHFDensity, StepCorrectsOccupiedVirtualResidualBeforeBackTransform) {
    using namespace ATV;
    ATV::cuda::Frame frame;
    ATV::cuda::scf::SCFWorkspace ws;
    ws.hermite = std::make_shared<ATV::cuda::scf::internal::HermiteIntegrals>();
    ws.n = 2;
    constexpr double error = 0x1p-42;
    double values[34] = {1., error, -error, 1.};
    values[8] = values[11] = 1.;
    values[28] = values[32] = -1.;
    values[31] = values[33] = 1.;
    double* data = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&data, sizeof(values)));
    ATV_CUDA_CHECK(
        cudaMemcpy(data, values, sizeof(values), cudaMemcpyHostToDevice));
    ws.C = data;
    ws.C_prime = data + 4;
    ws.X = data + 8;
    ws.P = data + 12;
    ws.P_old = data + 16;
    ws.Hcore = data + 20;
    ws.work = data + 24;
    ws.H = data + 28;
    ws.eig = data + 32;
    ATV::cuda::scf::internal::RHFDensity density{1};
    const ATV::cuda::scf::internal::SolverContext ctx{nullptr, frame, 1};
    density.build(ctx, ws);
    density.step(ctx, ws);
    ATV_CUDA_CHECK(
        cudaMemcpy(values, data, sizeof(values), cudaMemcpyDeviceToHost));
    EXPECT_DOUBLE_EQ(values[12], 2.);
    EXPECT_NEAR(values[13], 0., 1e-16);
    density.destroy();
    cudaFree(data);
}
