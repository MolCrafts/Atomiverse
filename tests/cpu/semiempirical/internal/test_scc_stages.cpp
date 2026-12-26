#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"

#include <gtest/gtest.h>
#include <limits>

using ATV::cpu::semiempirical::internal::SccResidual;

TEST(SccResidual, AcceptsOnlyWhenBothMeasuresAreStrictlyBelowTolerance) {
    double residual = 1e-10;
    const double tol = 2e-7;
    double change = std::numeric_limits<double>::infinity();
    SccResidual criterion(residual, tol, &change, 1e-8);
    EXPECT_FALSE(criterion.accepts());
    change = 1e-8;
    EXPECT_FALSE(criterion.accepts());
    EXPECT_DOUBLE_EQ(residual, 1e-10);
    change = 9e-9;
    EXPECT_TRUE(criterion.accepts());
    residual = tol;
    EXPECT_FALSE(criterion.accepts());
}
