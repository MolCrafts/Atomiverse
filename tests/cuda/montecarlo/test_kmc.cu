#include "atomiverse/cpu/montecarlo/kmc.h"
#include "atomiverse/cuda/montecarlo/kmc.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
using namespace ATV::cpu::mc;
TEST(KMC, RunEnsembleMatchesCpuForOneStep) {
    constexpr std::int64_t start = -8000000000LL;
    auto graph =
        std::make_shared<StateTransitions>(std::vector<StateTransitions::Edge>{
            {start, 2, 0}, {start, 3, 2}, {3, 2, 4}, {2, 3, 0}});
    auto solver = std::make_shared<LinearEventSelector>();
    cpu::Frame ref(1);
    ref.meta.insert(kKineticState, start);
    std::vector<cpu::Frame> frames(3, ref);
    frames[1].meta.set(kKineticState, std::int64_t{3});
    frames[2].meta.set(kKineticState, std::int64_t{2});
    cpu::mc::KMC host(7);
    host.set_event(graph).set_selector(solver);
    host.build();
    auto expected = host.run(ref, 1);
    ATV::cuda::mc::KMC gpu(7);
    gpu.set_event(*graph).set_selector(*solver);
    auto counts = gpu.run_ensemble(frames, 1);
    EXPECT_EQ(counts, (std::vector<BigInt>{expected, 1, 0}));
    EXPECT_EQ(frames[0].meta.get(kKineticState), ref.meta.get(kKineticState));
    EXPECT_EQ(frames[0].meta.get(kKineticEventId),
              ref.meta.get(kKineticEventId));
    EXPECT_EQ(frames[1].meta.get(kKineticState), 2);
    EXPECT_EQ(frames[1].meta.get(kKineticEventId), 2);
    EXPECT_GT(frames[0].meta.get(kKineticTime), 0);
    EXPECT_GT(frames[1].meta.get(kKineticTime), 0);
    EXPECT_FALSE(frames[2].meta.contains(kKineticEventId.key));
    EXPECT_EQ(frames[2].meta.get(kKineticTime), 0);
}
TEST(KMC, RunRejectsUnrepresentableClock) {
    cpu::Frame frame(1);
    frame.meta.insert(kKineticState, std::int64_t{0});
    frame.meta.insert(kKineticTime, 1e300);
    ATV::cuda::mc::KMC gpu;
    gpu.set_event(StateTransitions({{0, 1, 1}}))
        .set_selector(LinearEventSelector{});
    EXPECT_THROW(gpu.run(frame, 1), std::overflow_error);
    EXPECT_EQ(frame.meta.get(kKineticState), 0);
}
} // namespace
