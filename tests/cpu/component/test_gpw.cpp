/// @file tests/cpu/component/test_gpw.cpp
/// @brief Unit tests of `cpu::GPW` (cpu/component/gpw.h): the base class
///        declares itself an energy and force source.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/gpw.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(GPW, ProvidesEnergyIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::GPW>{}.provides_energy());
}

TEST(GPW, ProvidesForceIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::GPW>{}.provides_force());
}

TEST(GPW, ProfileCategoryIsElectronic) {
    EXPECT_EQ(
        atv_test::component::ProbeStub<ATV::cpu::GPW>{}.profile_category(),
        ATV::ProfileCategory::electronic);
}
