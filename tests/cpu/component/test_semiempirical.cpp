/// @file tests/cpu/component/test_semiempirical.cpp
/// @brief Unit tests of `cpu::Semiempirical` (cpu/component/semiempirical.h): the base class
///        declares itself an energy and force source.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/semiempirical.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Semiempirical, ProvidesEnergyIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::Semiempirical>{}.provides_energy());
}

TEST(Semiempirical, ProvidesForceIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::Semiempirical>{}.provides_force());
}

TEST(Semiempirical, ProfileCategoryIsElectronic) {
    EXPECT_EQ(atv_test::component::ProbeStub<ATV::cpu::Semiempirical>{}
                  .profile_category(),
              ATV::ProfileCategory::electronic);
}
