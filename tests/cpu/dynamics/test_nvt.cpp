/// @file tests/cpu/dynamics/test_nvt.cpp
/// @brief Unit tests of `cpu::md::NVT` (cpu/dynamics/nvt.h).

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <type_traits>

#include "atomiverse/cpu/dynamics/nvt.h"

using ATV::cpu::md::NVT;

TEST(NVT, ConstructorRequiresTimestepTemperatureAndCouplingTime)
{
    static_assert(!std::is_default_constructible_v<NVT>);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double bad : {0.0, -1.0, nan, std::numeric_limits<double>::infinity()})
    {
        EXPECT_THROW(NVT(bad, 300.0, 100.0), std::invalid_argument);
        EXPECT_THROW(NVT(1.0, bad, 100.0), std::invalid_argument);
        EXPECT_THROW(NVT(1.0, 300.0, bad), std::invalid_argument);
    }
    const NVT nvt(1.0, 300.0, 100.0);
    EXPECT_EQ(nvt.thermostat(), NVT::Thermostat::CSVR);
    EXPECT_FALSE(nvt.ramp().has_value());
}

TEST(NVT, SetRampStoresStopAndSpanTogether)
{
    NVT nvt(1.0, 300.0, 100.0, NVT::Thermostat::NoseHoover);
    EXPECT_THROW(nvt.set_ramp(0.0, 0, 10), std::invalid_argument);
    EXPECT_THROW(nvt.set_ramp(100.0, 10, 10), std::invalid_argument);
    EXPECT_FALSE(nvt.ramp().has_value());
    nvt.set_ramp(100.0, 5, 10);
    ASSERT_TRUE(nvt.ramp().has_value());
    EXPECT_EQ(nvt.ramp()->T_stop, 100.0);
    EXPECT_EQ(nvt.ramp()->first, 5);
    EXPECT_EQ(nvt.ramp()->last, 10);
}
