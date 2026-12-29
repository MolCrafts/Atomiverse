/// @file tests/cpu/asynchronous/test_async_consumer.cpp
/// @brief Unit tests of `cpu::AsyncConsumer` (cpu/asynchronous/async_consumer.h):
///        the LAMMPS step labels of its capture calls and its finalize on
///        destroy, observed through an `AsyncObserver` probe on a ten-atom LJ
///        MD run.

#include <gtest/gtest.h>

#include "atomiverse/cpu/asynchronous/async_consumer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/asynchronous/capture_test_helpers.h"

using namespace ATV;
using namespace atv_test::asynchronous;

// The consumer is finalized exactly once, when the driver destroys it, after
// every snapshot it was due has been delivered.
TEST(AsyncConsumer, DestroyFinalizesConsumerOnceAfterLastDelivery)
{
    Probe probe{"probe", 2};
    {
        cpu::Frame f = make_frame();
        cpu::md::MD sim;
        mount_lj(sim);
        sim.set_observer_ref(probe);
        sim.build();
        sim.run(f, 6);
        EXPECT_EQ(probe.finalized(), 0);
    }
    EXPECT_EQ(probe.finalized(), 1);
}

// Continued runs extend one series: the boundary step is delivered once
// (`setup_output` skips the step `launch` already captured, LAMMPS last_dump).
TEST(AsyncConsumer, SetupOutputSkipsBoundaryStepAlreadyCaptured)
{
    Probe probe{"probe", 2};
    cpu::Frame f = make_frame();
    cpu::md::MD sim;
    mount_lj(sim);
    sim.set_observer_ref(probe);
    sim.build();
    sim.run(f, 4);
    sim.run(f, 4);
    EXPECT_EQ(probe.steps(), every_k(2, 8));
    expect_oracle_states(probe);
}
