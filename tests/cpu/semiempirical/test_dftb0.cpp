/// @file tests/cpu/semiempirical/test_dftb0.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB0` (cpu/semiempirical/dftb0.h):
///        the force capability and the object layout the Python binding
///        relies on.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(DFTB0, ProvidesForceIsTrue) {
    DFTB0 zero;
    EXPECT_TRUE(zero.provides_force());
}

TEST(DFTB0, ComponentBaseSharesObjectAddress) {
    // nanobind upcasts DFTB0 to its bound `cpu::Component` base without
    // adjusting the pointer; a nonzero base offset hands MD a misaligned
    // Component (SIGSEGV in Runtime::build_plan).
    DFTB0 dftb0;
    EXPECT_EQ(static_cast<const void*>(static_cast<cpu::Component*>(&dftb0)),
              static_cast<const void*>(&dftb0));
}
