/// @file tests/cpu/component/test_thermostat.cpp
/// @brief Unit tests of `cpu::Thermostat` (cpu/component/thermostat.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/thermostat.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Thermostat, ProfileCategoryIsModify) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Thermostat>{}.profile_category(),
              ATV::ProfileCategory::modify);
}
