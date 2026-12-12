/// @file tests/cpu/dynamics/test_barostat.cpp
/// @brief Unit tests of `cpu::md::Barostat` (cpu/dynamics/barostat.h).
///
/// The published-timestep check is shared with the other timestep consumers
/// in `timestep_helpers.h`.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/barostat.h"

#include "cpu/dynamics/timestep_helpers.h"

TEST(Barostat, RequiresSystemStressIsTrue) {
    ATV::cpu::md::Barostat baro(/*P=*/0.0, 1000.0, /*dt=*/1.0);
    EXPECT_TRUE(baro.requires_system_stress());
}

TEST(Barostat, SetTimestepReplacesConstructorTimestep) {
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return ATV::cpu::md::Barostat(0, 100, dt); },
        ATV::md::Phase::end_of_step);
}
