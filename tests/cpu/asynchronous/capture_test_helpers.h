/// @file tests/cpu/asynchronous/capture_test_helpers.h
/// @brief Shared set-up of the CPU capture-buffer tests
///        (test_capture_buffer.cpp, test_async_consumer.cpp): a ten-atom LJ
///        argon MD fixture, an independent no-consumer oracle run, and a
///        recording `AsyncObserver` probe.
///
/// Oracles are independent of the code under test: every delivered frame is
/// compared with a fresh MD run of exactly that many steps and no consumer;
/// the expected step list is written out by hand from the LAMMPS output
/// convention (initial state, then every k-th completed step, never twice).
#pragma once

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "atomiverse/cpu/asynchronous/async_observer.h"
#include "atomiverse/cpu/asynchronous/capture_buffer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace atv_test::asynchronous
{

using namespace ATV;
using namespace std::chrono_literals;

constexpr int kN = 10;
constexpr double kEps = 0.0104; // [eV]
constexpr double kSigma = 3.4;  // [Å]
constexpr double kCutoff = 6.0; // [Å]
constexpr double kSkin = 0.3;   // [Å]
constexpr double kDt = 1.0;     // [fs]
constexpr double kBox = 30.0;   // [Å]

/// @brief Ten argon atoms 3.5 Å apart (repulsive: every step moves them)
///        with a deterministic velocity field.
inline cpu::Frame make_frame()
{
    cpu::Frame frame(kN);
    for (int i = 0; i < kN; ++i)
    {
        const int row = i / 5;
        frame.span(kAtom_x)[i] = 8.0 + 3.5 * static_cast<double>(i % 5);
        frame.span(kAtom_y)[i] = 10.0 + 3.5 * row;
        frame.span(kAtom_z)[i] = 15.0;
        frame.span(kAtom_vx)[i] = 0.002 * static_cast<double>(i % 3 - 1);
        frame.span(kAtom_vy)[i] = 0.001 * static_cast<double>(i % 2);
        frame.span(kAtom_vz)[i] = 0.0005 * static_cast<double>(i % 4 - 2);
        frame.span(kAtom_mass)[i] = 39.948;
        frame.span(kAtom_tag)[i] = i + 1;
    }
    frame.box = cpu::Box::cubic(kBox);
    return frame;
}

inline void mount_lj(cpu::md::MD& sim)
{
    sim.on(md::Phase::force).add(cpu::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
}

/// Per-atom (by tag) x and vx of one state.
struct State
{
    std::map<std::int64_t, double> x, vx;
};

/// @brief Oracle: the fixture after exactly `steps` steps of a fresh driver
///        with no consumer.
inline State state_after(int steps)
{
    cpu::Frame frame = make_frame();
    cpu::md::MD sim;
    mount_lj(sim);
    // Only the state is compared. A profile table per reference run can
    // block on CTest's output pipe while it drains other tests.
    sim.enable_profiling(ProfileLevel::off);
    sim.build();
    sim.run(frame, steps);
    State s;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        s.x[frame.span(kAtom_tag)[i]] = frame.span(kAtom_x)[i];
        s.vx[frame.span(kAtom_tag)[i]] = frame.span(kAtom_vx)[i];
    }
    return s;
}

/// @brief Test consumer: keeps every delivered (step, x, vx by tag);
///        optionally slow, optionally failing at one step.
class Probe : public cpu::md::AsyncObserver
{
  public:
    Probe(std::string name, int every, std::chrono::milliseconds delay = 0ms, BigInt fail_at = -1)
        : name_(std::move(name)), every_(every), delay_(delay), fail_at_(fail_at)
    {
    }

    [[nodiscard]] std::string name() const override { return name_; }
    [[nodiscard]] int frequency() const override { return every_; }
    [[nodiscard]] CaptureColumns capture_columns() const override
    {
        CaptureColumns c;
        c.positions = true;
        c.velocities = true;
        c.tags = true;
        return c;
    }
    void on_snapshot(const cpu::FrameSnapshot& snap) override
    {
        if (delay_.count() > 0)
            std::this_thread::sleep_for(delay_);
        if (snap.step == fail_at_)
            throw std::runtime_error("injected: cannot write 'probe.out'");
        State s;
        for (int i = 0; i < snap.n_owned; ++i)
        {
            s.x[snap.tag[i]] = snap.x[i];
            s.vx[snap.tag[i]] = snap.vx[i];
        }
        std::scoped_lock lk(mtx_);
        steps_.push_back(snap.step);
        states_.push_back(std::move(s));
    }
    void finalize() override { ++finalized_; }

    /// Read the results after the run: the consumer thread is idle then.
    [[nodiscard]] const std::vector<BigInt>& steps() const { return steps_; }
    [[nodiscard]] const std::vector<State>& states() const { return states_; }
    [[nodiscard]] int finalized() const { return finalized_; }

  private:
    std::mutex mtx_;
    std::vector<BigInt> steps_;
    std::vector<State> states_;
    int finalized_ = 0;
    std::string name_;
    int every_;
    std::chrono::milliseconds delay_;
    BigInt fail_at_;
};

/// @brief Every delivered frame is the state of an independent run of that
///        many steps.
inline void expect_oracle_states(Probe& probe)
{
    ASSERT_EQ(probe.steps().size(), probe.states().size());
    for (std::size_t f = 0; f < probe.steps().size(); ++f)
    {
        SCOPED_TRACE(probe.name() + " step " + std::to_string(probe.steps()[f]));
        const State want = state_after(static_cast<int>(probe.steps()[f]));
        ASSERT_EQ(probe.states()[f].x.size(), want.x.size());
        for (const auto& [tag, x] : want.x)
        {
            EXPECT_NEAR(probe.states()[f].x.at(tag), x, 1e-12) << "tag " << tag;
            EXPECT_NEAR(probe.states()[f].vx.at(tag), want.vx.at(tag), 1e-14) << "tag " << tag;
        }
    }
}

inline std::vector<BigInt> every_k(int k, int n)
{
    std::vector<BigInt> v;
    for (int s = 0; s <= n; s += k)
        v.push_back(s);
    return v;
}

inline CaptureColumns probe_columns()
{
    CaptureColumns c;
    c.positions = c.velocities = c.tags = true;
    return c;
}

} // namespace atv_test::asynchronous
