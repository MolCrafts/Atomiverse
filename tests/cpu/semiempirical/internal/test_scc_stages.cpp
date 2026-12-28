#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"

#include <gtest/gtest.h>
#include <limits>

using ATV::cpu::semiempirical::internal::SccResidual;

TEST(SccResidual, AcceptsOnlyWhenBothMeasuresAreStrictlyBelowTolerance)
{
    // The criterion reads both through references.
    struct
    {
        double value = 1e-10;
        double change = std::numeric_limits<double>::infinity();
    } residual;
    const double tol = 2e-7;
    SccResidual criterion(residual.value, tol, &residual.change, 1e-8);
    EXPECT_FALSE(criterion.accepts());
    residual.change = 1e-8;
    EXPECT_FALSE(criterion.accepts());
    EXPECT_DOUBLE_EQ(residual.value, 1e-10);
    residual.change = 9e-9;
    EXPECT_TRUE(criterion.accepts());
    residual.value = tol;
    EXPECT_FALSE(criterion.accepts());
}

namespace
{
TEST(SccResidual, AcceptsOnlyFiniteNonnegativeValuesBelowTolerance)
{
    constexpr double tol = 1e-11;
    constexpr double inf = std::numeric_limits<double>::infinity();
    // The criterion reads it through a reference.
    struct
    {
        double value = 0;
    } residual;
    ATV::cpu::semiempirical::internal::SccResidual criterion(residual.value, tol);
    EXPECT_TRUE(criterion.accepts());
    residual.value = std::nextafter(tol, 0.);
    EXPECT_TRUE(criterion.accepts());
    residual.value = tol;
    EXPECT_FALSE(criterion.accepts());
    residual.value = std::nextafter(tol, inf);
    EXPECT_FALSE(criterion.accepts());
    for (double invalid : {-tol, std::numeric_limits<double>::quiet_NaN(), inf, -inf})
    {
        residual.value = invalid;
        EXPECT_THROW((void)criterion.accepts(), std::runtime_error);
    }
}
} // namespace
