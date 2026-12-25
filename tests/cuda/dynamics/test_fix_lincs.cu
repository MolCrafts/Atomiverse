/// @brief CUDA LINCS construction and one-step projection.
#include <gtest/gtest.h>

#include "cuda/dynamics/md_parity_helpers.h"

TEST(FixLincs, ConstructorRejectsNonpositiveOrder) {
    EXPECT_THROW(ATV::cuda::md::FixLincs(1., 1.e-4, 500, 0),
                 std::invalid_argument);
}

TEST(FixLincs, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("LincsXH");
}
