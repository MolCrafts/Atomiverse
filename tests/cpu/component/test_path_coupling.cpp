/// @file tests/cpu/component/test_path_coupling.cpp
/// @brief Unit tests of `cpu::PathCoupling` (cpu/component/path_coupling.h): the base class
///        declares itself an energy and force source.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/path_coupling.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(PathCoupling, ProvidesEnergyIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::PathCoupling>{}.provides_energy());
}

TEST(PathCoupling, ProvidesForceIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::PathCoupling>{}.provides_force());
}

TEST(PathCoupling, ProfileCategoryIsModify) {
    EXPECT_EQ(atv_test::component::ProbeStub<ATV::cpu::PathCoupling>{}
                  .profile_category(),
              ATV::ProfileCategory::modify);
}
