/// @file tests/cpu/driver/test_step_timing.cpp
/// @brief Unit tests of `cpu::md::StepTiming` (cpu/driver/step_timing.h): the
///        component-name classifier `classify`.

#include <gtest/gtest.h>

#include "atomiverse/cpu/driver/step_timing.h"

using ATV::cpu::md::StepTiming;

TEST(StepTiming, ClassifyMapsEveryConstraintSolverToModify) {
    // The category is read off the component name; a solver missing from
    // the list is reported as Other and drops out of the Modify share.
    for (const char* name : {"shake", "rattle", "lincs", "settle"})
        EXPECT_EQ(StepTiming::classify(name), StepTiming::Modify) << name;
}
