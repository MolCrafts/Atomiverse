/// @file tests/cpu/driver/test_driver_hybrid.cpp
/// @brief Unit test of `cpu::Driver<PhaseEnum>` (cpu/driver/driver.h) with an
///        electronic method: the evaluator setter takes one as the force of MD.

#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/semiempirical/am1.h"

using namespace ATV;

/// AIMD-style explicit force binding: `set_evaluator` binds at the loop's
/// eval phase and does not consult `default_bindings`, so a nested
/// electronic method is legal on MD's force slot.
TEST(Driver, SetEvaluatorAcceptsNestedElectronicMethod)
{
    cpu::md::MD sim;
    EXPECT_NO_THROW(sim.set_evaluator(cpu::semiempirical::AM1{}));
}
