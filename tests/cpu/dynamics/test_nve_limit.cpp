/// @file tests/cpu/dynamics/test_nve_limit.cpp
/// @brief Unit tests of `cpu::md::NVELimit` (cpu/dynamics/nve_limit.h).

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"

namespace {

constexpr double kDt = 0.5;   // [fs] — the nuclear timestep under test
constexpr double kXmax = 0.1; // [Å]  — NVELimit displacement cap

} // namespace

/// The ctor is `(dt, xmax)`: the published timestep is the first argument.
TEST(NVELimit, AsTimestepProviderPublishesConstructorTimestep) {
    ATV::cpu::md::NVELimit nve{kDt, kXmax};
    const ATV::cpu::TimestepProvider* p = nve.as_timestep_provider();
    ASSERT_NE(p, nullptr) << "NVELimit must be a TimestepProvider";
    EXPECT_DOUBLE_EQ(p->timestep(), kDt);
}
