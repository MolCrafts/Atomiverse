/// @file tests/cpu/montecarlo/test_move_selector.cpp
/// @brief Unit tests of `cpu::mc::MoveSelector` (cpu/montecarlo/move_selector.h):
///        the weight guard of `add`, the empty-selector guard of `build`,
///        one leaf per `launch()` at the configured weights (nested selectors
///        included), the bootstrap no-op, and the rvalue `add` chain that the
///        driver must take ownership of.

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/move_selector.h"
#include "atomiverse/cpu/montecarlo/transaction.h"
#include "atomiverse/cpu/montecarlo/translate_move.h"
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/montecarlo/insert_delete_move.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif

#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using atv_test::montecarlo::MoverHarness;

namespace {

/// @brief Mover that only counts its launches and proposes nothing.
struct CountingMover : cpu::Mover {
    explicit CountingMover(int& calls) : calls(calls) {}
    int& calls;
    std::string name() const override { return "count_draw"; }
    void launch(const cpu::LaunchContext&) override { ++calls; }
};

} // namespace

TEST(MoveSelector, AddRejectsNonPositiveOrNonFiniteWeight) {
    EXPECT_THROW(cpu::mc::MoveSelector{}.add(cpu::mc::TranslateMove{0.2}, 0.0),
                 std::invalid_argument);
    int b = 0;
    cpu::mc::MoveSelector mix;
    mix.add(CountingMover(b), 3);
    EXPECT_THROW(
        mix.add(CountingMover(b), std::numeric_limits<double>::infinity()),
        std::invalid_argument);
}

TEST(MoveSelector, BuildRejectsEmptySelector) {
    MoverHarness h{1};
    cpu::mc::MoveSelector empty;
    cpu::BuildContext bctx{h.ctx, h.frame};
    EXPECT_THROW(empty.build(bctx), std::runtime_error);
}

/// One leaf per launch, never a retry after an empty proposal, and a nested
/// selector's leaves are drawn at the nested selector's share of the weight.
TEST(MoveSelector, LaunchFiresOneLeafAtConfiguredWeights) {
    cpu::Frame frame(0);
    cpu::Context context;
    std::mt19937_64 rng(335);
    context.mc.rng = &rng;
    cpu::LaunchContext launch{context, frame, 0, 0};
    int a = 0;
    int b = 0;
    auto left = std::make_shared<cpu::mc::MoveSelector>();
    left->add(CountingMover(a), 1);
    cpu::mc::MoveSelector mix;
    mix.add_child(left, 1).add(CountingMover(b), 3);
    for (int i = 0; i < 1000; ++i)
        mix.launch(launch);
    EXPECT_EQ(a + b, 1000);
    EXPECT_NEAR(a, 250, 55);
}

TEST(MoveSelector, LaunchSkipsBootstrapPassWithoutDrawing) {
    MoverHarness h{4};
    cpu::mc::MoveSelector sel =
        cpu::mc::MoveSelector{}.add(cpu::mc::TranslateMove{0.1}, 1.0);
    const auto rng_before = h.rng; // no RNG consumption on bootstrap
    sel.launch(h.launch(/*step=*/-1));
    EXPECT_EQ(h.txn.size(), 0u);
    EXPECT_TRUE(rng_before == h.rng);
}

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(MoveSelector, AddOnTemporaryKeepsChainOwnedByDriver) {
    // Regression pin for a real dangling-pointer bug: `MoveSelector{}.add(…)`
    // used to yield an LVALUE reference to the temporary, so Driver::add took
    // its non-owning branch and kept a raw pointer into a dead object —
    // role() then read a trashed vtable and build() threw "Mover missing"
    // (release builds jumped to address 0). The ref-qualified `add` overloads
    // keep the chain an rvalue, forcing the owning branch. This test drives
    // exactly that temporary-chain path through build().
    cpu::mc::MC mc{1u};
    mc.set_gcmc(120.0, -0.1, 39.948);
    mc.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 8.5});
    mc.set_neighbor(cpu::md::NeighborList<>{8.5, 1.0, 1, 0, true});
    mc.set_mover(cpu::mc::MoveSelector{}
                     .add(cpu::mc::TranslateMove{0.2}, 0.5)
                     .add(cpu::mc::InsertDeleteMove{1, 18, 39.948}, 0.5));
    EXPECT_NO_THROW(mc.build());
}
#endif // ATV_HAS_POTENTIALS && ATV_HAS_NEIGHBOR
