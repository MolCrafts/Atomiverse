#include "atomiverse/cuda/scf/internal/hf_graph.cuh"
#include <gtest/gtest.h>

TEST(HfProgress, AdvanceResumesRingAfterRejectedPolishAndHonorsSolverStop) {
    ATV::cuda::scf::internal::HfProgress progress{};
    const ATV::cuda::scf::internal::HfAcceptance criterion{true};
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
