#include "atomiverse/cuda/scf/internal/cc_workspace.cuh"
#include <gtest/gtest.h>

TEST(CcWorkspace, ConstructorSizesOverlappingArena)
{
    // 22 STO-3G waters, including the occupied ladder and full DIIS history.
    constexpr int n = 154;
    const ATV::cuda::scf::internal::CcWorkspace plan(n, 110, true);
    EXPECT_GE(plan.capacity, n * n * n);
    EXPECT_LE(plan.capacity, 4 * n * n * n);
    EXPECT_LE(plan.bytes, 12ull << 30);
    EXPECT_GE(plan.bytes, 2ull * n * n * n * n * sizeof(double));

    for (std::size_t o : {2, 8})
    {
        const auto v = 10 - o;
        const auto s = o * v;
        const auto d = s * s;
        for (bool diis : {false, true})
        {
            const ATV::cuda::scf::internal::CcWorkspace layout(10, static_cast<int>(o), diis);
            EXPECT_EQ(layout.mo * sizeof(double), layout.blas_bytes);
            EXPECT_EQ(layout.rotation, layout.mo + 10000);
            EXPECT_EQ(layout.left, layout.rotation);
            EXPECT_EQ(layout.p - layout.u, std::max(d, o * o * s));
            const auto end = layout.denom + (diis ? 17 : 1) * (s + d);
            EXPECT_EQ(layout.errors + (diis ? 8 * (s + d) : 0), end);
            EXPECT_EQ(layout.bytes, end * sizeof(double));
        }
    }
}
