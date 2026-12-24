/// @file tests/cpu/component/test_constraint.cpp
/// @brief Unit tests of `cpu::Constraint` (cpu/component/constraint.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/constraint.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Constraint, ProfileCategoryIsModify) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Constraint>{}.profile_category(),
              ATV::ProfileCategory::modify);
}
