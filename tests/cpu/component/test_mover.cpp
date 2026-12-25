/// @file tests/cpu/component/test_mover.cpp
/// @brief Unit tests of `cpu::Mover` (cpu/component/mover.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/mover.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Mover, ProfileCategoryIsModify) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Mover>{}.profile_category(),
              ATV::ProfileCategory::modify);
}
