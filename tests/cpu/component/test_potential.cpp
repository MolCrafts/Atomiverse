/// @file tests/cpu/component/test_potential.cpp
/// @brief Unit tests of `cpu::Potential` (cpu/component/potential.h): the base class
///        declares itself an energy and force source.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/potential.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Potential, ProvidesEnergyIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::Potential>{}.provides_energy());
}

TEST(Potential, ProvidesForceIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::Potential>{}.provides_force());
}

TEST(Potential, ProfileCategoryIsPair) {
    EXPECT_EQ(atv_test::component::ProbeStub<ATV::cpu::Potential>{}
                  .profile_category(),
              ATV::ProfileCategory::pair);
}
