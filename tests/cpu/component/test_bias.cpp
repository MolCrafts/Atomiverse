/// @file tests/cpu/component/test_bias.cpp
/// @brief Unit tests of `cpu::Bias` (cpu/component/bias.h): the base class
///        declares itself an energy and force source.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/bias.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Bias, ProvidesEnergyIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::Bias>{}.provides_energy());
}

TEST(Bias, ProvidesForceIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::Bias>{}.provides_force());
}

TEST(Bias, ProfileCategoryIsModify) {
    EXPECT_EQ(
        atv_test::component::ProbeStub<ATV::cpu::Bias>{}.profile_category(),
        ATV::ProfileCategory::modify);
}
