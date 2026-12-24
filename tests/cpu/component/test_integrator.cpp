/// @file tests/cpu/component/test_integrator.cpp
/// @brief Unit tests of `cpu::Integrator` (cpu/component/integrator.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/integrator.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Integrator, ProfileCategoryIsModify) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Integrator>{}.profile_category(),
              ATV::ProfileCategory::modify);
}
