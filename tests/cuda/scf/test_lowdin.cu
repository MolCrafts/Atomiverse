#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/lowdin.cuh"

namespace {
namespace gpu = ATV::cuda;
class Lowdin : public ::testing::Test {
  protected:
    gpu::scf::SCFWorkspace ws;
    gpu::scf::internal::UhfBeta beta;
    void SetUp() override {
        ws.n = ws.natm = 2;
        ws.n_occ = beta.n_occ = 1;
        ATV_CUDA_CHECK(gpu::device_malloc(&ws.S, 8 * sizeof(double)));
        ws.C = ws.S + 4;
        beta.C = ws.C + 2;
        ATV_CUDA_CHECK(gpu::device_malloc(&ws.d_ao_shell, 6 * sizeof(int)));
        ws.d_shell_atom = ws.d_ao_shell + 2;
        ws.d_atom_Z = ws.d_shell_atom + 2;
        const int map[] = {1, 0, 0, 1, 1, 2};
        ATV_CUDA_CHECK(cudaMemcpy(ws.d_ao_shell, map, sizeof(map),
                                  cudaMemcpyHostToDevice));
        // Normalized overlap 0.6, so each column of its square root has
        // squared amplitudes 0.9 and 0.1. AO 0 belongs to atom 1.
        const double data[] = {4, 3.6, 3.6, 9, 0.5, 0, 0, 1. / 3};
        ATV_CUDA_CHECK(
            cudaMemcpy(ws.S, data, sizeof(data), cudaMemcpyHostToDevice));
    }
    void TearDown() override {
        cudaFree(ws.S);
        cudaFree(ws.d_ao_shell);
    }
};

TEST_F(Lowdin, EnqueueNormalizesOccupiedRowsAndCombinesSpinChannels) {
    gpu::scf::internal::Lowdin analysis;
    analysis.build(nullptr, ws, &beta);
    analysis.enqueue();
    double ao[4];
    ATV_CUDA_CHECK(cudaMemcpy(ao, analysis.ao_populations(), sizeof(ao),
                              cudaMemcpyDeviceToHost));
    const auto out = analysis.result();
    EXPECT_NEAR(ao[0], 1, 1e-13);
    EXPECT_NEAR(ao[1], 1, 1e-13);
    EXPECT_NEAR(ao[2], 0.8, 1e-13);
    EXPECT_NEAR(ao[3], -0.8, 1e-13);
    ATV::cpu::Frame frame(2);
    ATV::units::annotate(frame, "si");
    const auto q = gpu::lowdin_charge(out, frame);
    const auto spin = gpu::lowdin_spin(out, frame);
    EXPECT_NEAR(q[1] / ATV::units::elementary_charge_si, 1, 1e-13);
    EXPECT_NEAR(spin[0], -0.8, 1e-13);
    EXPECT_NEAR(out->charge[0], 0, 1e-13);
    EXPECT_NEAR(out->charge[1], 1, 1e-13);
    EXPECT_NEAR(out->spin[0], -0.8, 1e-13);
    EXPECT_NEAR(out->spin[1], 0.8, 1e-13);
}

TEST_F(Lowdin, ResultRejectsZeroSelfOverlap) {
    ATV_CUDA_CHECK(cudaMemset(ws.S, 0, sizeof(double)));
    gpu::scf::internal::Lowdin analysis;
    analysis.build(nullptr, ws, nullptr);
    analysis.enqueue();
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    EXPECT_THROW(analysis.result(), std::runtime_error);
}

TEST_F(Lowdin, ResultRejectsIndefiniteOverlap) {
    const double s[] = {4, 7, 7, 9};
    ATV_CUDA_CHECK(cudaMemcpy(ws.S, s, sizeof(s), cudaMemcpyHostToDevice));
    gpu::scf::internal::Lowdin analysis;
    analysis.build(nullptr, ws, nullptr);
    analysis.enqueue();
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    EXPECT_THROW(analysis.result(), std::runtime_error);
}
} // namespace
