#include "atomiverse/cpu/path/hremd.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV;

TEST(HRemd, SetThermostatTauRejectsNonPositiveTime)
{
    cpu::path::HRemd h({0., 1.});
    h.set_thermostat_tau(50.);
    EXPECT_THROW(h.set_thermostat_tau(0.), std::invalid_argument);
    EXPECT_THROW(h.set_thermostat_tau(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_EQ(h.thermostat_tau(), 50.);
}

TEST(HRemd, ConstructorRejectsInvalidParameters)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(cpu::path::HRemd({0.}), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({1., 1.}), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({0., 1.}, inf), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({0., 1.}, 300, 0), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({0., 1.}, 300, 1, 0), std::invalid_argument);
}
