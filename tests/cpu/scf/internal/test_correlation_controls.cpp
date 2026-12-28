#include "atomiverse/cpu/scf/internal/correlation_controls.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV::cpu::scf::internal;

struct Iteration : AmplitudeIteration
{
    Iteration() : AmplitudeIteration("Method") {}
};

TEST(CheckFrozen, RejectsNegativeCounts)
{
    EXPECT_NO_THROW(check_frozen("Method", 0));
    EXPECT_THROW(check_frozen("Method", -1), std::invalid_argument);
}

TEST(CheckSpinScaling, RejectsNonfiniteScales)
{
    EXPECT_NO_THROW(check_spin_scaling("Method", 1.3, 0.));
    EXPECT_THROW(check_spin_scaling("Method", NAN, 1.), std::invalid_argument);
    EXPECT_THROW(check_spin_scaling("Method", 1., INFINITY), std::invalid_argument);
}

TEST(AmplitudeIteration, SettersStoreValues)
{
    Iteration method;
    method.set_convergence(1e-8);
    method.set_max_iter(40);
    method.set_diis(0);
    EXPECT_EQ(method.tol(), 1e-8);
    EXPECT_EQ(method.max_iter(), 40);
    EXPECT_EQ(method.diis_history(), 0);
}

TEST(AmplitudeIteration, SettersRejectBadValuesAndKeepTheOldOnes)
{
    Iteration method;
    for (double tol : {0., -1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        EXPECT_THROW(method.set_convergence(tol), std::invalid_argument);
    EXPECT_THROW(method.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(method.set_diis(-1), std::invalid_argument);
    EXPECT_THROW(method.set_diis(9), std::invalid_argument);
    EXPECT_EQ(method.tol(), 1e-10);
    EXPECT_EQ(method.max_iter(), 100);
    EXPECT_EQ(method.diis_history(), 8);
}
} // namespace
