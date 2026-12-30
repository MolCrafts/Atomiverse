#include "atomiverse/cpu/scf/internal/fitted_mo.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;

TEST(FittedMo, FittedMoKeepsAuxiliaryVectorsInLowerTriangleOrder)
{
    // C columns (1,0,1), (0,2,0). B0 = diag(2,3,5), B1 exchanges x and y.
    const RealMatrix c = {{1., 0.}, {0., 2.}, {1., 0.}};
    const RealMatrix b = {{2., 0.}, {0., 1.}, {0., 0.}, {0., 1.}, {3., 0.}, {0., 0.}, {0., 0.}, {0., 0.}, {5., 0.}};
    const auto l = internal::fitted_mo(c, b);
    ASSERT_EQ(l.size(), 6u);
    const double expected[] = {7., 0., 0., 2., 12., 0.};
    for (size_t i = 0; i < 6; ++i)
        EXPECT_DOUBLE_EQ(l.data()[i], expected[i]);
}

TEST(FittedMo, FittedMoRejectsIncompleteCartesianPair)
{
    const RealMatrix c = {{1.}, {2.}};
    const RealMatrix b = {{1.}, {0.}, {1.}};
    EXPECT_THROW(internal::fitted_mo(c, b), std::invalid_argument);
}
} // namespace
