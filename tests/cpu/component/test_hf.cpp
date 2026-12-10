/// @file tests/cpu/component/test_hf.cpp
/// @brief Unit tests of `cpu::HF` (cpu/component/hf.h): the tag that grafts
///        `provides_energy` / `provides_force` onto a slot Component declares
///        both capabilities.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/hf.h"

TEST(HF, ProvidesEnergyIsTrue) {
    struct Tag : ATV::cpu::HF {};
    EXPECT_TRUE(Tag{}.provides_energy());
}

TEST(HF, ProvidesForceIsTrue) {
    struct Tag : ATV::cpu::HF {};
    EXPECT_TRUE(Tag{}.provides_force());
}
