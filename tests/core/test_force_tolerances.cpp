#include "atomiverse/core/force_tolerances.h"

#include <gtest/gtest.h>
#include <limits>

namespace {
using ATV::ConvergenceMetrics;
double ConvergenceMetrics::* const norms[]{
    &ConvergenceMetrics::max_force, &ConvergenceMetrics::rms_force,
    &ConvergenceMetrics::max_displacement,
    &ConvergenceMetrics::rms_displacement, &ConvergenceMetrics::energy_change};
bool meets(const ConvergenceMetrics& m) {
    return ATV::meets_force_tolerances(m, 1, 1, 1, 1, 1);
}

TEST(ForceTolerances, MeetsForceTolerancesRequiresStrictlyBelowEach) {
    ConvergenceMetrics m;
    m.has_displacement = true;
    EXPECT_TRUE(meets(m));
    for (auto norm : norms) {
        m.*norm = 1;
        EXPECT_FALSE(meets(m));
        m.*norm = 0;
    }
}

TEST(ForceTolerances, MeetsForceTolerancesIgnoresUnmeasuredDisplacement) {
    ConvergenceMetrics m;
    m.max_displacement = m.rms_displacement = 2;
    EXPECT_TRUE(meets(m));
}

TEST(ForceTolerances, MeetsForceTolerancesRejectsNonfiniteMetrics) {
    ConvergenceMetrics m;
    m.has_displacement = true;
    for (auto norm : norms) {
        for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()}) {
            m.*norm = invalid;
            EXPECT_FALSE(meets(m));
        }
        m.*norm = 0;
    }
}
} // namespace
