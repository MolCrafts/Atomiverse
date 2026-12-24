/// @file tests/cpu/component/test_plane_wave.cpp
/// @brief Unit tests of `cpu::PlaneWave` (cpu/component/plane_wave.h): the base class
///        declares itself an energy and force source.

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/plane_wave.h"

#include "cpu/component/component_test_helpers.h"

using atv_test::component::ProbeStub;

TEST(PlaneWave, ProvidesEnergyIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::PlaneWave>{}.provides_energy());
}

TEST(PlaneWave, ProvidesForceIsTrue) {
    EXPECT_TRUE(ProbeStub<ATV::cpu::PlaneWave>{}.provides_force());
}

TEST(PlaneWave, ProfileCategoryIsElectronic) {
    EXPECT_EQ(atv_test::component::ProbeStub<ATV::cpu::PlaneWave>{}
                  .profile_category(),
              ATV::ProfileCategory::electronic);
}
