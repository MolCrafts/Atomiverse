/// @file tests/cpu/component/test_barostat.cpp
/// @brief Unit tests of `cpu::Barostat` (cpu/component/barostat.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/barostat.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Barostat, ProfileCategoryIsModify) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Barostat>{}.profile_category(),
              ATV::ProfileCategory::modify);
}
