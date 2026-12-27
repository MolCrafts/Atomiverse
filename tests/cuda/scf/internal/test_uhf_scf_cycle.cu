#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"

#include "atomiverse/cuda/device/error.cuh"

#include <gtest/gtest.h>

TEST(UhfScfCycle, StepMixKeepsCommonCoulombShiftAcrossSpins) {
    // Two s functions on one center. Supply the mixing stage with an
    // orthonormal basis and a fixed occupied projector in each spin.
    ATV::cuda::Frame frame;
    frame.n_atoms_ = 1;
    const int z = 2;
    ATV_CUDA_CHECK(cudaMalloc(&frame.atoms.atomic_number, sizeof(z)));
    ATV_CUDA_CHECK(cudaMemcpy(frame.atoms.atomic_number, &z, sizeof(z),
                              cudaMemcpyHostToDevice));
    const double center[3]{}, exponents[]{1.0, 0.25}, coefficients[]{1.0, 1.0};
    const int angular[]{0, 0}, atoms[]{0, 0};
    ATV::cuda::scf::internal::UhfScfCycle cycle(2, 2, 1, exponents,
                                                coefficients, angular, atoms, 1,
                                                1, 1e-12, 200, 0, &z, 1);
    ATV::cuda::scf::internal::EriPairOrder order;
    order.reserve(nullptr);
    cycle.build(nullptr, frame, order, center);
    const auto& alpha = cycle.workspace();
    const auto& beta = cycle.beta();
    const double identity[]{1, 0, 0, 1}, occupied[]{1, 0, 0, 0};
    for (auto* matrix : {alpha.S, alpha.X})
        ATV_CUDA_CHECK(cudaMemcpy(matrix, identity, sizeof(identity),
                                  cudaMemcpyHostToDevice));
    for (auto* matrix : {alpha.P, beta.P})
        ATV_CUDA_CHECK(cudaMemcpy(matrix, occupied, sizeof(occupied),
                                  cudaMemcpyHostToDevice));

    // The error is in alpha alone, then beta alone. Equal norms give
    // weights (1/2, 1/2). Independent solves would select opposite slots.
    const double first[]{1, 1, 1, 2}, second[]{3, 0, 0, 4};
    const double first_beta[]{1, 0, 0, 2}, second_beta[]{3, 1, 1, 4};
    for (int i : {1, 2}) {
        ATV_CUDA_CHECK(cudaMemcpy(alpha.work, i == 1 ? first : second,
                                  sizeof(first), cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(beta.work, i == 1 ? first_beta : second_beta,
                                  sizeof(first_beta), cudaMemcpyHostToDevice));
        cycle.step_mix(nullptr, frame, i);
    }
    for (const auto* fock : {alpha.H, beta.H}) {
        double got[4];
        ATV_CUDA_CHECK(
            cudaMemcpy(got, fock, sizeof(got), cudaMemcpyDeviceToHost));
        EXPECT_NEAR(got[0], 2, 2e-12);
        EXPECT_NEAR(got[1], 0.5, 2e-12);
        EXPECT_NEAR(got[2], 0.5, 2e-12);
        EXPECT_NEAR(got[3], 3, 2e-12);
    }
    cycle.destroy(nullptr, frame);
    ATV_CUDA_CHECK(cudaFree(frame.atoms.atomic_number));
}

TEST(UhfProgress, AdvanceResumesRingAfterRejectedPolishAndHonorsSolverStop) {
    ATV::cuda::scf::internal::UhfProgress progress{};
    const ATV::cuda::scf::internal::UhfAcceptance criterion{true};
    for (int i = 0; i < progress.last_variant; ++i)
        progress.advance(false);
    EXPECT_EQ(progress.variant, progress.last_variant);
    progress.decision = criterion.judge(progress.polish, true, progress.info);
    progress.advance(true);
    EXPECT_TRUE(progress.polish);
    EXPECT_EQ(progress.decision.result(), ATV::Verdict::Continue);
    progress.advance(false);
    EXPECT_FALSE(progress.polish);
    EXPECT_EQ(progress.variant, progress.history);
    progress.decision = criterion.judge(progress.polish, true, progress.info);
    progress.advance(true);
    auto failed = progress;
    failed.info[3] = 1;
    failed.decision = criterion.judge(failed.polish, true, failed.info);
    failed.advance(true);
    EXPECT_EQ(failed.decision.result(), ATV::Verdict::Stop);
    progress.decision = criterion.judge(progress.polish, true, progress.info);
    progress.advance(true);
    EXPECT_EQ(progress.decision.result(), ATV::Verdict::Converged);
    EXPECT_EQ(progress.count, progress.last_variant + 4);
}
