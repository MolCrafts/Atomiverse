#include "atomiverse/cpu/path/hremd.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV;

TEST(HRemd, ReplicaRequiresAValidPopulatedSlot)
{
    cpu::path::HRemd h({0., 1.});
    EXPECT_EQ(h.assignment(), (std::vector<int>{0, 1}));
    for (int index : {-1, 0, 2})
        EXPECT_THROW((void)h.replica(index), std::out_of_range);
}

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
    EXPECT_THROW(cpu::path::HRemd({0., 1., 0.}), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({0., inf}), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({1., 1.}), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({0., 1.}, inf), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({0., 1.}, 300, 0), std::invalid_argument);
    EXPECT_THROW(cpu::path::HRemd({0., 1.}, 300, 1, 0), std::invalid_argument);
}

TEST(HRemd, SetEvaluatorChecksHardEndpointAndCoverage)
{
    cpu::path::HRemd h({0., 1.});
    EXPECT_THROW(h.set_evaluator(1., 1., 3., .5, .5), std::invalid_argument);
    h.set_evaluator(1., 1., 3., .5, 2.);
    EXPECT_THROW(h.set_neighbor(2.), std::invalid_argument);
    EXPECT_THROW(h.set_evaluator({1., 2.}, {1.}), std::invalid_argument);
    EXPECT_THROW(h.set_energy_fn(nullptr), std::logic_error);
}
