#include "atomiverse/cpu/potentials/gb_n2.h"
#include <gtest/gtest.h>

using ATV::cpu::GbN2;

TEST(GbN2, ConstructorRejectsIncompleteParametersAndInconsistentCutoff)
{
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {1}, {1}, GbN2::Mode::CutoffPeriodic), std::invalid_argument);
    EXPECT_THROW(GbN2({1.5}, {1}, {1}, {1}, {1}, GbN2::Mode::NoCutoff, 5), std::invalid_argument);
}
