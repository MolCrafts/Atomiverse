#include "atomiverse/cuda/scf/internal/cc_workspace.cuh"
#include <gtest/gtest.h>

TEST(CcWorkspace, ConstructorBoundsTiledArenaWithDiis) {
    // 22 STO-3G waters, including the occupied ladder and full DIIS history.
    constexpr int n = 154;
    const ATV::cuda::scf::internal::CcWorkspace plan(n, 110, true);
    EXPECT_GE(plan.capacity, n * n * n);
    EXPECT_LE(plan.capacity, 4 * n * n * n);
    EXPECT_LE(plan.bytes, 12ull << 30);
    EXPECT_GE(plan.bytes, 2ull * n * n * n * n * sizeof(double));
}
