/// @file tests/cpu/component/test_observer.cpp
/// @brief Unit tests of `cpu::Observer` (cpu/component/observer.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/observer.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Observer, ProfileCategoryIsModify) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Observer>{}.profile_category(),
              ATV::ProfileCategory::modify);
}
