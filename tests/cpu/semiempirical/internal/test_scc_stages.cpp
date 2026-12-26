#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include <gtest/gtest.h>
#include <limits>

namespace {
TEST(SccResidual, AcceptsOnlyFiniteNonnegativeValuesBelowTolerance) {
    constexpr double tol = 1e-11, inf = std::numeric_limits<double>::infinity();
    double r = 0;
    ATV::cpu::semiempirical::internal::SccResidual criterion(r, tol);
    EXPECT_TRUE(criterion.accepts());
    r = std::nextafter(tol, 0.);
    EXPECT_TRUE(criterion.accepts());
    r = tol;
    EXPECT_FALSE(criterion.accepts());
    r = std::nextafter(tol, inf);
    EXPECT_FALSE(criterion.accepts());
    for (double invalid :
         {-tol, std::numeric_limits<double>::quiet_NaN(), inf, -inf}) {
        r = invalid;
        EXPECT_THROW(criterion.accepts(), std::runtime_error);
    }
}
} // namespace
