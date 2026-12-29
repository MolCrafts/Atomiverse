#include "atomiverse/cpu/scf/internal/uks_lsda_hessian.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

TEST(UksLsdaHessian, ApplySpinKernelCouplesBothSignedChannels)
{
    // Hessians of a² + 3ab + 2b² and -(a-b)²/2 applied to two columns.
    const std::array<double, 3> f[] = {{2, 3, 4}, {-1, 1, -1}};
    RealMatrix a = {{1., -2.}, {4., 1.}};
    RealMatrix b = {{2., 1.}, {1., -3.}};
    internal::apply_spin_kernel(f, a, b);
    EXPECT_EQ(a(0, 0), 8.);
    EXPECT_EQ(b(0, 0), 11.);
    EXPECT_EQ(a(0, 1), -1.);
    EXPECT_EQ(b(0, 1), -2.);
    EXPECT_EQ(a(1, 0), -3.);
    EXPECT_EQ(b(1, 0), 3.);
    EXPECT_EQ(a(1, 1), -4.);
    EXPECT_EQ(b(1, 1), 4.);
}
