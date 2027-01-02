/// @file tests/cpu/observe/test_rdf.cpp
/// @brief Shared snapshot delivery to the trajectory observers.

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/observe/msd.h"
#include "atomiverse/cpu/observe/rdf.h"
#include "atomiverse/cpu/observe/vacf.h"

#include <chrono>
#include <tuple>

#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "cpu/asynchronous/capture_test_helpers.h"

using namespace ATV;
using namespace atv_test::asynchronous;

TEST(RDF, CaptureColumnsShareOnlyRequestedFieldsWithCorrelators)
{
    const CaptureColumns positions{.positions = true};
    const CaptureColumns displacement{.positions = true, .tags = true, .images = true};
    const CaptureColumns velocity{.velocities = true, .tags = true};
    EXPECT_EQ((RDF{5, 10}.capture_columns()), positions);
    EXPECT_EQ(MSD{1}.capture_columns(), displacement);
    EXPECT_EQ(VACF{1}.capture_columns(), velocity);
}

TEST(RDF, OnSnapshotSharesLosslessCaptureWithCorrelatorsBehindSlowConsumer)
{
    const auto curves = [](bool limited) {
        auto frame = make_frame();
        constexpr double dt = 0.001;
        RDF rdf{6, 12, 3};
        MSD msd{2 * dt, 2, 4};
        VACF vacf{dt, 4};
        Probe slow{"slow", 1, 4ms};
        cpu::md::MD sim;
        sim.enable_profiling(ProfileLevel::off);
        sim.set_integrator(cpu::md::VelocityVerlet{dt});
        sim.set_thermostat(cpu::md::FixLangevin{1, 1, 0.01, dt, 17});
        sim.set_observer_ref(rdf);
        sim.set_observer_ref(msd);
        sim.set_observer_ref(vacf);
        if (limited)
        {
            sim.set_observer_ref(slow);
            const auto columns = rdf.capture_columns() | msd.capture_columns() | vacf.capture_columns();
            sim.set_capture_buffer_bytes(cpu::CaptureBuffer::frame_bytes(kN, columns));
        }
        sim.build();
        sim.run(frame, 6);
        sim.run(frame, 6);
        const auto stats = sim.capture_stats();
        EXPECT_EQ(stats.captures, 13u);
        if (limited)
        {
            EXPECT_EQ(stats.capacity, 1u);
            EXPECT_GT(stats.blocked_episodes, 0u);
            EXPECT_EQ(slow.steps(), every_k(1, 12));
        }
        sim.shutdown();
        EXPECT_EQ(rdf.n_samples(), 5);
        EXPECT_EQ(msd.n_frames(), 7);
        EXPECT_EQ(vacf.n_frames(), 13);
        return std::tuple{rdf.bin_centers(), rdf.gr(),         msd.lag_times(), msd.curve(),
                          msd.diffusion(),   vacf.lag_times(), vacf.curve()};
    };
    EXPECT_EQ(curves(false), curves(true));
}
