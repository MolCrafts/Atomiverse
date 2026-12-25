/// @file tests/cpu/component/test_recorder.cpp
/// @brief Unit tests of `cpu::Recorder` (cpu/component/recorder.h): the Kind's
///        declared profile category.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/recorder.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(Recorder, ProfileCategoryIsOutput) {
    EXPECT_EQ(ProbeStub<ATV::cpu::Recorder>{}.profile_category(),
              ATV::ProfileCategory::output);
}
