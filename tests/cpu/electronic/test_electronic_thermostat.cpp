/// @file tests/cpu/electronic/test_electronic_thermostat.cpp
/// @brief Unit tests of `cpu::electronic::ElectronicThermostat`.

#include "atomiverse/cpu/electronic/electronic_thermostat.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

using ATV::cpu::electronic::ElectronicThermostat;

TEST(ElectronicThermostat, ConstructorKeepsTheValues)
{
    const ElectronicThermostat thermostat{2e-5, 20.0};
    EXPECT_DOUBLE_EQ(thermostat.ekin_target_ha(), 2e-5);
    EXPECT_DOUBLE_EQ(thermostat.tau_e_fs(), 20.0);
}

TEST(ElectronicThermostat, ConstructorRejectsValuesThatAreNotFiniteAndPositive)
{
    using Limits = std::numeric_limits<double>;
    for (const double bad : {0.0, -1.0, Limits::infinity(), Limits::quiet_NaN()})
    {
        EXPECT_THROW(ElectronicThermostat(bad, 1.0), std::invalid_argument);
        EXPECT_THROW(ElectronicThermostat(0.01, bad), std::invalid_argument);
    }
}
