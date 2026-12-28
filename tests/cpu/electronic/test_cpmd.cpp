/// @file tests/cpu/electronic/test_cpmd.cpp
/// @brief Unit tests of `cpu::electronic::Cpmd` (cpu/electronic/cpmd.h).

#include "atomiverse/cpu/electronic/cpmd.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::electronic::Cpmd;
using ATV::cpu::linalg::RealMatrix;

TEST(Cpmd, SetThermostatRejectsNonPositiveValues)
{
    Cpmd cp;
    for (const double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cp.set_thermostat(bad, 1.0), std::invalid_argument);
        EXPECT_THROW(cp.set_thermostat(0.01, bad), std::invalid_argument);
    }
    EXPECT_FALSE(cp.thermostat());
}

// One free electron (H = 0, S = 1): RATTLE keeps |C| = 1, so only the velocity
// normal to C survives and only the thermostat can change its norm.
TEST(Cpmd, AdvanceCoolsElectronsAboveTheThermostatTarget)
{
    RealMatrix identity = xt::eye<double>(2);
    RealMatrix zero = xt::zeros<double>({2, 2});
    RealMatrix c{{1.0}, {0.0}};
    RealMatrix velocity{{0.0}, {1e-3}};

    Cpmd free;
    Cpmd cooled;
    cooled.set_thermostat(1e-6, 0.5);
    for (auto* cp : {&free, &cooled})
    {
        cp->seed(c, velocity);
        EXPECT_DOUBLE_EQ(cp->kinetic_ha(), 0.5 * cp->mu() * 1e-6);
        for (int step = 0; step < 20; ++step)
            cp->advance(zero, identity, 0.02);
    }
    EXPECT_NEAR(free.kinetic_ha(), 2e-4, 1e-10);
    EXPECT_EQ(free.xi(), 0);
    EXPECT_LT(cooled.kinetic_ha(), free.kinetic_ha());
    EXPECT_GT(cooled.xi(), 0);
}
