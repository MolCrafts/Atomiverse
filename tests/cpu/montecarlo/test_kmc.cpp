/// @file tests/cpu/montecarlo/test_kmc.cpp
/// @brief Unit tests of `cpu::mc::KMC` (cpu/montecarlo/kmc.h): `run()` through
///        the shared `MC` entry point refuses an unbuilt driver, restores the
///        frame, the kinetic state and the clock when an event fails, and
///        publishes the event id, waiting time and displacement of a
///        completed event. Mock event and solver only.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/kinetic.h"
#include "atomiverse/cpu/montecarlo/kmc.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

using namespace ATV;

namespace
{

class TrialEvent final : public cpu::mc::Event
{
  public:
    bool fail = false;

    void rates(const cpu::Frame& /*frame*/, std::vector<double>& out) override { out.push_back(1.0); }

    cpu::mc::EventResult apply(cpu::Frame& frame, std::size_t /*index*/, cpu::mc::Transaction& transaction) override
    {
        transaction.record_touch(frame, 0);
        frame.span(kAtom_x)[0] = 2.0;
        transaction.record_touch(frame, 0);
        frame.span(kAtom_x)[0] = 3.0;
        frame.meta.set(cpu::mc::kKineticState, std::int64_t{1});
        if (fail)
            throw std::runtime_error("event could not complete");
        return {42, MetaF64x3{2.0, 0.0, 0.0}};
    }
};

class FixedSolver final : public cpu::mc::EventSelector
{
  public:
    int calls = 0;

  protected:
    cpu::mc::KineticDraw draw_event(std::span<const double> /*rates*/, double /*total_rate*/,
                                    std::mt19937_64& /*rng*/) override
    {
        ++calls;
        return {0, 2.0};
    }
};

} // namespace

TEST(KMC, RunRestoresFrameAndClockWhenEventFails)
{
    cpu::Frame frame{1};
    frame.span(kAtom_x)[0] = 1.0;
    frame.meta.insert(cpu::mc::kKineticState, std::int64_t{0});
    cpu::mc::KMC kmc{7u};
    const auto event = std::make_shared<TrialEvent>();
    event->fail = true;
    kmc.set_event(event);
    const auto solver = std::make_shared<FixedSolver>();
    kmc.set_selector(solver);
    cpu::mc::MC& driver = kmc;

    EXPECT_THROW(driver.run(frame, 1), std::logic_error);
    EXPECT_FALSE(frame.meta.contains(cpu::mc::kKineticTime.key));

    kmc.build();
    EXPECT_THROW(driver.run(frame, 1), std::runtime_error);
    EXPECT_EQ(solver->calls, 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1.0);
    EXPECT_DOUBLE_EQ(frame.meta.get(cpu::mc::kKineticTime), 0.0);
    EXPECT_EQ(frame.meta.get(cpu::mc::kKineticState), 0);
    EXPECT_FALSE(frame.meta.contains(cpu::mc::kKineticEventId.key));

    event->fail = false;
    ASSERT_EQ(driver.run(frame, 1), 1);
    EXPECT_EQ(frame.meta.get(cpu::mc::kKineticEventId), 42);
    EXPECT_DOUBLE_EQ(frame.meta.get(cpu::mc::kKineticWaitingTime), 2.0);
    EXPECT_TRUE(frame.meta.get(cpu::mc::kKineticHasDisplacement));
    EXPECT_EQ(frame.meta.get(cpu::mc::kKineticDisplacement), (MetaF64x3{2.0, 0.0, 0.0}));
}
