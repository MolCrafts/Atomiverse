/// @file integration/trajectory_correlation.cpp
/// @brief Correlation lags follow completed Verlet intervals across run boundaries.

#include <chrono>
#include <stdexcept>
#include <tuple>

#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/observe/msd.h"
#include "atomiverse/cpu/observe/rdf.h"
#include "atomiverse/cpu/observe/vacf.h"
#include "cpu/asynchronous/capture_test_helpers.h"
#include "cpu/driver/driver_test_helpers.h"

namespace
{
using namespace ATV;

TEST(TrajectoryCorrelation, RunFollowsFreeFlightAcrossBoundary)
{
    // Unit speed in reduced units. Decimal 0.3 and 3 * 0.1 round differently.
    for (const int freq : {0, 3})
    {
        const double interval = freq == 0 ? 0.1 : 0.3;
        auto frame = atv_test::make_trivial_frame();
        frame.span(kAtom_vx)[0] = 1;
        MSD msd{interval, freq, 4};
        VACF vacf{interval, 4, freq};
        {
            cpu::md::MD sim;
            sim.enable_profiling(ProfileLevel::off);
            sim.set_units("lj");
            sim.set_integrator(cpu::md::VelocityVerlet{0.1});
            sim.set_evaluator(atv_test::NoOpForce{});
            sim.set_observer_ref(msd);
            sim.set_observer_ref(vacf);
            sim.run(frame, 6);
            EXPECT_NEAR(sim.time(), 0.6, 1e-12);
            sim.run(frame, 6);
            EXPECT_NEAR(sim.time(), 1.2, 1e-12);
        }
        EXPECT_EQ(msd.n_frames(), freq == 0 ? 13 : 5);
        EXPECT_EQ(vacf.n_frames(), msd.n_frames());
        ASSERT_EQ(msd.lag_times().size(), 5u);
        ASSERT_EQ(vacf.lag_times().size(), 5u);
        ASSERT_EQ(msd.curve().size(), 5u);
        ASSERT_EQ(vacf.curve().size(), 5u);
        for (int k = 0; k <= 4; ++k)
        {
            const double t = k * interval;
            EXPECT_NEAR(msd.lag_times()[k], t, 1e-12);
            EXPECT_NEAR(vacf.lag_times()[k], t, 1e-12);
            EXPECT_NEAR(msd.curve()[k], t * t, 1e-9);
            EXPECT_NEAR(vacf.curve()[k], 0, 1e-12);
        }
        // The slope of t^2 over lags 1..3 is 4 times the capture interval.
        EXPECT_NEAR(msd.diffusion(), 4 * interval / 6, 1e-9);
    }
}

TEST(TrajectoryCorrelation, BuildRejectsMismatchedInterval)
{
    const auto check = [](auto& observer) {
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{0.1});
        sim.set_evaluator(atv_test::NoOpForce{});
        sim.set_observer_ref(observer);
        EXPECT_THROW(sim.build(), std::invalid_argument);
    };
    MSD msd{0.1, 3};
    VACF vacf{0.3, 4, 0};
    check(msd);
    check(vacf);
}

TEST(TrajectoryCorrelation, RunRejectsAdaptiveClockBeforeCapture)
{
    // Unit mass and initial speed, acceleration 2, displacement limit 1.
    // The first drift uses h = 1/2, then v = 2 gives h = 1/(2 + 1/2).
    const auto run = [](auto& observer) {
        auto frame = atv_test::make_trivial_frame();
        frame.span(kAtom_vx)[0] = 1;
        cpu::md::MD sim;
        sim.enable_profiling(ProfileLevel::off);
        sim.set_units("lj");
        sim.set_integrator(cpu::md::VelocityVerlet{0.5});
        sim.set_evaluator(cpu::md::FixAddForce{2, 0, 0, 0});
        sim.set_adaptive_timestep(1);
        sim.set_observer_ref(observer);
        EXPECT_THROW(sim.run(frame, 2), std::invalid_argument);
        EXPECT_EQ(observer.n_frames(), 0);
    };
    MSD msd{0.5, 0, 2};
    VACF vacf{0.5, 2};
    run(msd);
    run(vacf);
    EXPECT_THROW((void)msd.curve(), std::runtime_error);
    EXPECT_THROW((void)msd.diffusion(), std::runtime_error);
    EXPECT_THROW((void)vacf.curve(), std::runtime_error);
}

TEST(TrajectoryCorrelation, RunSharesLosslessCaptureWithCorrelatorsBehindSlowConsumer)
{
    using namespace atv_test::asynchronous;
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
} // namespace
