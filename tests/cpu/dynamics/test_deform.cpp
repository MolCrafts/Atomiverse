/// @file tests/cpu/dynamics/test_deform.cpp
/// @brief Unit tests of `cpu::md::Deform` (cpu/dynamics/deform.h).
///
/// The published-timestep check is shared with the other timestep consumers
/// in `timestep_helpers.h`.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/deform.h"

#include "cpu/dynamics/timestep_helpers.h"

TEST(Deform, SetTimestepReplacesConstructorTimestep) {
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) {
            return ATV::cpu::md::Deform(ATV::cpu::md::Deform::Mode::erate, 0.01,
                                        dt);
        },
        ATV::md::Phase::end_of_step);
}
