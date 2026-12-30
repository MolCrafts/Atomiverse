#include "atomiverse/cpu/path/hremd.h"

#include <limits>
#include <memory>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "replica_helpers.h"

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

namespace
{
constexpr atv_test::replica::Ladder slots{{{1, 1}, {2, 1}, {3, 1}, {4, 1}}};

void configure_spring(cpu::path::HRemd& driver, double tau)
{
    driver.set_units("lj");
    driver.set_thermostat_tau(tau);
    driver.set_program_builder([](cpu::md::MD& md, double k, void*) {
        md.set_evaluator(cpu::bias::HarmonicBias{std::make_unique<cpu::bias::DistanceCV>(73, 11), k, 2.});
    });
    driver.set_energy_fn([](const cpu::Frame& frame, double k, void*) {
        cpu::bias::DistanceCV distance(73, 11);
        distance.build(frame);
        const double extension = distance.evaluate(frame, nullptr) - 2.;
        return 0.5 * k * extension * extension;
    });
}
} // namespace

TEST(HRemd, ReplicaTracksFrozenSpringWalkers)
{
    for (auto delta : {std::array{1., 2., 2.}, std::array{3., 0., 0.}})
    {
        SCOPED_TRACE(delta[0]);
        cpu::path::HRemd driver({2, 4, 6, 8}, 1., 1e-20, 1, 11);
        configure_spring(driver, 1.);
        atv_test::replica::check_frozen(driver, slots, delta);
    }
}

TEST(HRemd, ReplicaReportsVerletMotionAndSlotTensors)
{
    cpu::path::HRemd driver({2, 4, 6, 8}, 1., 0.001, 1, 11);
    configure_spring(driver, 1e20);
    atv_test::replica::check_verlet(driver, slots);
}

TEST(HRemd, RunContinuesAfterEditingReplicaCopy)
{
    cpu::path::HRemd split({2, 4, 6, 8}, 1., 0.001, 1, 11);
    cpu::path::HRemd whole({2, 4, 6, 8}, 1., 0.001, 1, 11);
    configure_spring(split, 0.1);
    configure_spring(whole, 0.1);
    atv_test::replica::check_continuation(split, whole);
}
