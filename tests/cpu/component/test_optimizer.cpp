/// @file tests/cpu/component/test_optimizer.cpp
/// @brief Unit tests of `cpu::Optimizer` (cpu/component/optimizer.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/optimizer.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Optimizer, ProfileCategoryIsModify) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Optimizer>{}.profile_category(),
              ATV::ProfileCategory::modify);
}
