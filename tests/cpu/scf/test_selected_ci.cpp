#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/selected_ci.h"
#include <climits>
#include <gtest/gtest.h>
#include <limits>

using namespace ATV::cpu::scf;

TEST(SelectedCI, RunRejectsPeriodicReferenceBeforeRHF)
{
    RHF hf{BasisSet::STO3G};
    ATV::cpu::Frame frame;
    hf.set_periodic(true);
    EXPECT_THROW(SelectedCI{hf}.calc_energy(frame), std::invalid_argument);
}

TEST(SelectedCI, SettersRejectValuesOutsideTheirRange)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    RHF hf{BasisSet::STO3G};
    SelectedCI method{hf};
    EXPECT_THROW(method.set_selection(-1, 0), std::invalid_argument);
    EXPECT_THROW(method.set_selection(nan, 0), std::invalid_argument);
    EXPECT_THROW(method.set_selection(0, 1), std::invalid_argument);
    EXPECT_THROW(method.set_convergence(0), std::invalid_argument);
    EXPECT_THROW(method.set_convergence(1), std::invalid_argument);
    EXPECT_THROW(method.set_start_tolerance(0, 0.3), std::invalid_argument);
    EXPECT_THROW(method.set_start_tolerance(3e-4, 1.1), std::invalid_argument);
    EXPECT_THROW(method.set_davidson(1, 1e-3), std::invalid_argument);
    EXPECT_THROW(method.set_davidson(1025, 1e-3), std::invalid_argument);
    EXPECT_THROW(method.set_davidson(12, 0), std::invalid_argument);
    // More iterations would overflow the action counter of the whole run.
    EXPECT_THROW(method.set_max_iter(INT_MAX / 57 + 1), std::invalid_argument);
    EXPECT_NO_THROW(method.set_max_iter(INT_MAX / 57));
    EXPECT_THROW(method.set_max_strings(4097), std::invalid_argument);
    EXPECT_EQ(method.select_cutoff(), 1e-3);
    EXPECT_EQ(method.max_space(), 12);
    EXPECT_EQ(method.max_strings(), 512);
}
