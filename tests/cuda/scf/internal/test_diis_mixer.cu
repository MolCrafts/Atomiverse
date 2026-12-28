/// @file tests/cuda/scf/internal/test_diis_mixer.cu
/// @brief `cuda::scf::internal::DIISMixer`: analytic single-step tests of the
///        device Pulay mixer.
#include <array>
#include <gtest/gtest.h>
#include <stdexcept>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/diis_mixer.cuh"
#include "atomiverse/cuda/scf/internal/hermite_integrals.cuh"

namespace {
using ATV::cuda::prec_t;
namespace scfi = ATV::cuda::scf::internal;

// The fixture carries the class name; the class under test is scfi::DIISMixer.
class DIISMixer : public ::testing::Test {
  protected:
    ATV::cuda::Frame frame;
    ATV::cuda::scf::SCFWorkspace ws;
    cudaStream_t stream = nullptr;
    scfi::DIISMixer mixer{2, 0};

    void SetUp() override {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ws.n = 2;
        for (auto ptr : {&ws.S, &ws.X, &ws.P, &ws.work, &ws.H, &ws.F_prime})
            ATV_CUDA_CHECK(cudaMalloc(ptr, 4 * sizeof(prec_t)));
        const std::array<prec_t, 4> identity{1, 0, 0, 1};
        const std::array<prec_t, 4> density{2, 0, 0, 0};
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.S, identity.data(), sizeof(identity),
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.X, identity.data(), sizeof(identity),
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.P, density.data(), sizeof(density),
                                       cudaMemcpyHostToDevice, stream));
        // Setup's stack-backed input values must outlive their async copies.
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        mixer.build({stream, frame, 0}, ws);
    }

    void TearDown() override {
        cudaStreamSynchronize(stream);
        mixer.destroy();
        for (auto ptr : {ws.S, ws.X, ws.P, ws.work, ws.H, ws.F_prime})
            cudaFree(ptr);
        cudaStreamDestroy(stream);
    }

    std::array<prec_t, 4> step(const std::array<prec_t, 4>& fock,
                               int iteration) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.hermite ? ws.F_prime : ws.work,
                                       fock.data(), sizeof(fock),
                                       cudaMemcpyHostToDevice, stream));
        mixer.step({stream, frame, iteration}, ws);
        std::array<prec_t, 4> result{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(result.data(), ws.H, sizeof(result),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        return result;
    }

    void expect_matrix(const std::array<prec_t, 4>& got,
                       const std::array<prec_t, 4>& want) {
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(got[i], want[i], 2e-12) << "element " << i;
    }
};

TEST_F(DIISMixer, StepExtrapolatesAndOverwritesHistoryRing) {
    // With P=diag(2,0), the commutator is proportional to F_01.
    // Errors e and 2e give Pulay weights (2,-1), cancelling the error.
    const std::array<prec_t, 4> first{1, 1, 1, 2};
    const std::array<prec_t, 4> second{3, 2, 2, 4};
    expect_matrix(step(first, 0), first);
    expect_matrix(step(second, 1), {-1, 0, 0, 0});
    // The ring now contains 3e and 2e: weights (-2,3) in physical order.
    expect_matrix(step({5, 3, 3, 7}, 2), {-1, 0, 0, -2});
}

TEST_F(DIISMixer, StepPreservesPulayWeightsForTinyRaggedResiduals) {
    ws.hermite = std::make_shared<scfi::HermiteIntegrals>();
    ws.n_occ = 1;
    ws.C_prime = ws.X;
    // An AO contribution below one ulp of the core can still be resolved
    // after transformation. Never reconstruct the mixed F' from rounded F.
    const std::array<prec_t, 4> core{256, 256, 256, 256};
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.work, core.data(), sizeof(core),
                                   cudaMemcpyHostToDevice, stream));
    step({1, 1e-11, 1e-11, 2}, 0);
    expect_matrix(step({3, 2e-11, 2e-11, 4}, 1), {-1, 0, 0, 0});
    std::array<prec_t, 4> physical{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(physical.data(), ws.work, sizeof(physical),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_EQ(core, physical);
}

TEST_F(DIISMixer, CanonicalizeUsesTransformedResponseGradient) {
    ws.response_reference = true;
    ws.n_occ = 1;
    ws.C_prime = ws.X;
    // The occupied projector commutes with the rounded AO core. The
    // compensated transform still resolves a nonzero occupied-virtual block.
    const std::array<prec_t, 4> core{1, 0, 0, 2};
    const std::array<prec_t, 4> transformed{1, 1e-12, 1e-12, 2};
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.work, core.data(), sizeof(core),
                                   cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.F_prime, transformed.data(),
                                   sizeof(transformed), cudaMemcpyHostToDevice,
                                   stream));
    mixer.canonicalize({stream, frame, 1}, ws);
    std::array<prec_t, 4> error{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(error.data(), mixer.error(), sizeof(error),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_DOUBLE_EQ(error[1], 2e-12);
    EXPECT_DOUBLE_EQ(error[2], -2e-12);
}

TEST_F(DIISMixer, StepSharesWeightsAcrossOrthogonalSpinErrors) {
    // Equal residuals confined to different spins give joint weights (1/2,1/2).
    // Their squared norms are below the absolute LU pivot guard.
    auto beta = ws;
    for (auto ptr : {&beta.work, &beta.H, &beta.F_prime})
        ATV_CUDA_CHECK(cudaMalloc(ptr, 4 * sizeof(prec_t)));
    scfi::DIISMixer partner{2, 0};
    partner.build({stream, frame, 0}, beta);
    const std::array<prec_t, 4> first{1, 1e-9, 1e-9, 2}, second{3, 0, 0, 4};
    for (int i : {0, 1}) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.work, (i ? second : first).data(),
                                       sizeof(first), cudaMemcpyHostToDevice,
                                       stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(beta.work, (i ? first : second).data(),
                                       sizeof(first), cudaMemcpyHostToDevice,
                                       stream));
        mixer.step({stream, frame, i}, ws, &partner, &beta);
    }
    for (auto* H : {ws.H, beta.H}) {
        std::array<prec_t, 4> got{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), H, sizeof(got),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        expect_matrix(got, {2, 5e-10, 5e-10, 3});
    }
    partner.destroy();
    for (auto* ptr : {beta.work, beta.H, beta.F_prime})
        cudaFree(ptr);
}

TEST_F(DIISMixer, StepPreservesPulayWeightsForSmallResiduals) {
    // The Gram entries are below 1e-14 but the bordered system still
    // determines the unique weights (2, -1).
    step({1, 1e-9, 1e-9, 2}, 0);
    expect_matrix(step({3, 2e-9, 2e-9, 4}, 1), {-1, 0, 0, 0});
}

TEST_F(DIISMixer, StepRetainsLatestFockOnSingularHistory) {
    step({1, 1, 1, 2}, 0);
    // Equal commutators yield dependent Pulay rows, even though F differs.
    const std::array<prec_t, 4> latest{3, 1, 1, 4};
    expect_matrix(step(latest, 1), latest);
}

TEST_F(DIISMixer, ResetDiscardsHistory) {
    step({1, 1, 1, 2}, 0);
    step({3, 2, 2, 4}, 1);
    mixer.reset();
    const std::array<prec_t, 4> latest{5, 3, 3, 7};
    expect_matrix(step(latest, 0), latest);
}

TEST_F(DIISMixer, StepRejectsChangedOrderBeforeAccessingWorkspace) {
    ws.n = 3;
    EXPECT_THROW(mixer.step({stream, frame, 0}, ws), std::invalid_argument);
    ws.n = 2;
}

// TEST_F (not TEST) so that the suite keeps one fixture class.
TEST_F(DIISMixer, ConstructorRejectsNonpositiveHistory) {
    EXPECT_THROW(scfi::DIISMixer(0), std::invalid_argument);
    EXPECT_THROW(scfi::DIISMixer(-1), std::invalid_argument);
}

TEST_F(DIISMixer, StepRetainsFiniteFockOnZeroCommutator) {
    step({1, 0, 0, 2}, 0);
    const std::array<prec_t, 4> latest{3, 0, 0, 4};
    expect_matrix(step(latest, 1), latest);
}

TEST_F(DIISMixer, CanonicalizePreservesPhysicalFockAndHistory) {
    step({1, 1, 1, 2}, 0);
    const std::array<prec_t, 4> physical{7, 4, 4, 9};
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.work, physical.data(), sizeof(physical),
                                   cudaMemcpyHostToDevice, stream));
    mixer.canonicalize({stream, frame, 1}, ws);
    std::array<prec_t, 4> transformed{}, retained{}, error{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(transformed.data(), ws.H,
                                   sizeof(transformed), cudaMemcpyDeviceToHost,
                                   stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(retained.data(), ws.work, sizeof(retained),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(error.data(), mixer.error(), sizeof(error),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    expect_matrix(transformed, physical);
    expect_matrix(retained, physical);
    expect_matrix(error, {0, 8, -8, 0});
    // Canonicalization did not push its 4e error into the two-entry history:
    // the following ordinary step still combines the original e with 2e.
    expect_matrix(step({3, 2, 2, 4}, 2), {-1, 0, 0, 0});
}

TEST_F(DIISMixer, StepReturnsBareFockWhilePolishing) {
    // Without the flag this step extrapolates to {-1, 0, 0, 0} and shifts the
    // virtual level. The flag is decided on the device.
    scfi::DIISMixer shifted{2, 0, 0.5};
    const std::array<prec_t, 4> identity{1, 0, 0, 1};
    const std::array<prec_t, 4> first{1, 1, 1, 2}, second{3, 2, 2, 4};
    ws.n_occ = 1;
    ATV_CUDA_CHECK(cudaMalloc(&ws.C_prime, sizeof(identity)));
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.C_prime, identity.data(),
                                   sizeof(identity), cudaMemcpyHostToDevice,
                                   stream));
    int* flag = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&flag, sizeof(int)));
    shifted.build({stream, frame, 0}, ws);
    for (int polishing : {0, 1}) {
        SCOPED_TRACE(polishing);
        shifted.reset();
        ATV_CUDA_CHECK(cudaMemcpyAsync(flag, &polishing, sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        for (int i : {0, 1}) {
            ATV_CUDA_CHECK(cudaMemcpyAsync(ws.work, (i ? second : first).data(),
                                           sizeof(first),
                                           cudaMemcpyHostToDevice, stream));
            shifted.step({stream, frame, i}, ws, nullptr, nullptr, flag);
        }
        std::array<prec_t, 4> got{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), ws.H, sizeof(got),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        expect_matrix(got, polishing ? second
                                     : std::array<prec_t, 4>{-1, 0, 0, 0.5});
    }
    shifted.destroy();
    cudaFree(flag);
    cudaFree(ws.C_prime);
    ws.C_prime = nullptr;
}

TEST_F(DIISMixer, CanonicalizeNeverAppliesVirtualLevelShift) {
    scfi::DIISMixer shifted{2, 0, 0.5};
    const std::array<prec_t, 4> identity{1, 0, 0, 1};
    const std::array<prec_t, 4> physical{1, 0, 0, 2};
    ws.n_occ = 1;
    ATV_CUDA_CHECK(cudaMalloc(&ws.C_prime, sizeof(identity)));
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.C_prime, identity.data(),
                                   sizeof(identity), cudaMemcpyHostToDevice,
                                   stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(ws.work, physical.data(), sizeof(physical),
                                   cudaMemcpyHostToDevice, stream));
    shifted.build({stream, frame, 0}, ws);
    shifted.canonicalize({stream, frame, 1}, ws);
    std::array<prec_t, 4> canonical{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(canonical.data(), ws.H, sizeof(canonical),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    expect_matrix(canonical, physical);
    shifted.destroy();
    cudaFree(ws.C_prime);
    ws.C_prime = nullptr;
}
} // namespace
