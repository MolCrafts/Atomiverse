/// @file tests/cpu/asynchronous/test_capture_buffer.cpp
/// @brief Unit tests of the CPU driver's shared, lossless capture buffer
///        `cpu::CaptureBuffer` (cpu/asynchronous/capture_buffer.h), fed by
///        `AsyncObserver` probes on a ten-atom LJ MD run.
///
/// Oracles are independent of the code under test (see
/// capture_test_helpers.h). Sub-second except the deliberately slow
/// consumers (a few ms per frame).

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/asynchronous/capture_buffer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/asynchronous/capture_test_helpers.h"

using namespace ATV;
using namespace std::chrono_literals;
using namespace atv_test::asynchronous;

namespace {

/// Shared slow-consumer scenario: a slow and a fast consumer on one buffer of
/// `frames` frames, every step of an n-step run.
void slow_consumer_loses_nothing(std::uint64_t frames) {
    constexpr int n = 12;
    Probe slow{"slow", 1, 4ms};
    Probe fast{"fast", 1};
    const std::uint64_t frame =
        cpu::CaptureBuffer::frame_bytes(kN, probe_columns());
    CaptureStats st;
    {
        cpu::Frame f = make_frame();
        cpu::md::MD sim;
        mount_lj(sim);
        sim.set_observer_ref(slow);
        sim.set_observer_ref(fast);
        sim.set_capture_buffer_bytes(frames * frame);
        sim.build();
        sim.run(f, n);
        st = sim.capture_stats();
    }
    EXPECT_EQ(slow.steps, every_k(1, n));
    EXPECT_EQ(fast.steps, every_k(1, n));
    EXPECT_EQ(st.capacity, frames);
    EXPECT_EQ(st.captures, static_cast<std::uint64_t>(n + 1))
        << "one capture per step, shared by both consumers";
    EXPECT_EQ(st.peak_bytes, frames * frame) << "the buffer filled";
    EXPECT_GT(st.blocked_episodes, 0u);
    EXPECT_GT(st.blocked_seconds, 0.0);
    expect_oracle_states(slow);
    expect_oracle_states(fast);
}

} // namespace

// A budget below one captured frame is refused when the run starts, naming
// both sizes; nothing runs.
TEST(CaptureBuffer, EnsureRejectsBudgetBelowOneFrame) {
    const std::uint64_t frame =
        cpu::CaptureBuffer::frame_bytes(kN, probe_columns());
    Probe probe{"probe", 1};
    cpu::Frame f = make_frame();
    cpu::md::MD sim;
    mount_lj(sim);
    sim.set_observer_ref(probe);
    sim.set_capture_buffer_bytes(frame - 1);
    sim.build();
    try {
        sim.run(f, 2);
        FAIL() << "a budget below one frame must be refused";
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        EXPECT_NE(
            what.find("capture_buffer_bytes = " + std::to_string(frame - 1)),
            std::string::npos)
            << what;
        EXPECT_NE(what.find("needs " + std::to_string(frame) + " bytes"),
                  std::string::npos)
            << what;
    }
    EXPECT_TRUE(probe.steps.empty());
}

// A normal run with the default budget delivers every cadence step before
// run() returns and never blocks. (That each consumer is finalized once is
// AsyncConsumer.DestroyFinalizesConsumerOnceAfterLastDelivery.)
TEST(CaptureBuffer, DrainDeliversEveryCadenceStepWithoutBlocking) {
    Probe probe{"probe", 2};
    {
        cpu::Frame f = make_frame();
        cpu::md::MD sim;
        mount_lj(sim);
        sim.set_observer_ref(probe);
        sim.build();
        sim.run(f, 6);
        // Drained before run() returned — no wait here.
        EXPECT_EQ(probe.steps, every_k(2, 6));
        const CaptureStats st = sim.capture_stats();
        EXPECT_EQ(st.budget_bytes, kCaptureBufferBytes);
        EXPECT_EQ(st.frame_bytes,
                  cpu::CaptureBuffer::frame_bytes(kN, probe_columns()));
        EXPECT_EQ(st.captures, 4u);
        EXPECT_EQ(st.blocked_episodes, 0u);
        EXPECT_EQ(st.blocked_seconds, 0.0);
        EXPECT_GE(st.peak_bytes, st.frame_bytes);
    }
    expect_oracle_states(probe);
}

TEST(CaptureBuffer,
     CaptureBlocksBehindSlowConsumerWithOneFrameBudgetButLosesNothing) {
    slow_consumer_loses_nothing(1);
}

TEST(CaptureBuffer,
     CaptureBlocksBehindSlowConsumerWithTwoFrameBudgetButLosesNothing) {
    slow_consumer_loses_nothing(2);
}

// Consumers on different cadences share one capture where they coincide and
// each receives exactly its own steps.
TEST(CaptureBuffer, CaptureSharesCoincidentStepsOfDifferentCadences) {
    Probe two{"two", 2}, three{"three", 3};
    CaptureStats st;
    {
        cpu::Frame f = make_frame();
        cpu::md::MD sim;
        mount_lj(sim);
        sim.set_observer_ref(two);
        sim.set_observer_ref(three);
        sim.build();
        sim.run(f, 12);
        st = sim.capture_stats();
    }
    EXPECT_EQ(two.steps, every_k(2, 12));
    EXPECT_EQ(three.steps, every_k(3, 12));
    // Union of {0,2,…,12} and {0,3,…,12}: 0 2 3 4 6 8 9 10 12.
    EXPECT_EQ(st.captures, 9u);
    expect_oracle_states(two);
    expect_oracle_states(three);
}

// A consumer that fails mid-run stops the run promptly with an error naming
// the consumer and the cause; the producer never waits on space that will
// not free (one-frame budget). Bounded by a watchdog.
TEST(CaptureBuffer, CheckStopsRunPromptlyOnConsumerFailure) {
    Probe failing{"failing_probe", 1, 1ms, /*fail_at=*/3};
    Probe fast{"fast", 1};
    const std::uint64_t frame =
        cpu::CaptureBuffer::frame_bytes(kN, probe_columns());
    auto run = std::async(std::launch::async, [&]() -> std::string {
        cpu::Frame f = make_frame();
        cpu::md::MD sim;
        mount_lj(sim);
        sim.set_observer_ref(failing);
        sim.set_observer_ref(fast);
        sim.set_capture_buffer_bytes(frame);
        sim.build();
        try {
            sim.run(f, 100000);
        } catch (const std::runtime_error& e) {
            return e.what();
        }
        return "";
    });
    ASSERT_EQ(run.wait_for(60s), std::future_status::ready)
        << "a consumer failure must stop the run, not hang it";
    const std::string what = run.get();
    ASSERT_FALSE(what.empty()) << "the run must fail";
    EXPECT_NE(what.find("cpu::failing_probe"), std::string::npos) << what;
    EXPECT_NE(what.find("cannot write 'probe.out'"), std::string::npos) << what;
    EXPECT_NE(what.find("step 3"), std::string::npos) << what;
    EXPECT_EQ(failing.steps, (std::vector<BigInt>{0, 1, 2}));
    // Stopped within a few steps of the failure, not after 100000.
    EXPECT_LT(fast.steps.size(), 100u);
    EXPECT_EQ(failing.finalized, 1);
}
