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
#include <utility>

#include "atomiverse/core/random.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/move_selector.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/montecarlo/rigid_moves.h"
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

namespace
{

/// @brief Mover that only counts its launches and proposes nothing.
struct CountingMover : cpu::Mover
{
    explicit CountingMover(int& counter) : calls(counter) {}
    int& calls;
    [[nodiscard]] std::string name() const override { return "count_draw"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++calls; }
};

} // namespace

TEST(MoveSelector, AddRejectsNonPositiveOrNonFiniteWeight)
{
    EXPECT_THROW(cpu::mc::MoveSelector{}.add(cpu::mc::TranslateMove{0.2}, 0.0), std::invalid_argument);
    int b = 0;
    cpu::mc::MoveSelector mix;
    mix.add(CountingMover(b), 3);
    EXPECT_THROW(mix.add(CountingMover(b), std::numeric_limits<double>::infinity()), std::invalid_argument);
}

TEST(MoveSelector, BuildRejectsEmptySelector)
{
    MoverHarness h{1};
    cpu::mc::MoveSelector empty;
    cpu::BuildContext bctx{h.ctx, h.frame};
    EXPECT_THROW(empty.build(bctx), std::runtime_error);
}

TEST(MoveSelector, BuildKeepsRigidPatchAcrossChildLayoutChanges)
{
    for (const auto& [rigid_first, add_cbmc] : {std::pair{true, false}, {false, false}, {true, true}})
    {
        MoverHarness h(6);
        auto& frame = h.frame;
        for (int i = 0; i < 6; ++i)
            frame.span(kAtom_tag)[i] = i + 1;
        frame.rebuild_tag_index(0, 6);
        for (int root : {1, 4})
        {
            frame.add_bond(root, root + 1, 0);
            frame.add_bond(root + 1, root + 2, 0);
        }
        frame.build_special_list();
        ASSERT_EQ(frame.meta.get(kBondPerAtom), 1);
        ASSERT_EQ(frame.meta.get(kMaxSpecial), 2);

        cpu::mc::MoveSelector mix;
        if (rigid_first)
            mix.add(cpu::mc::RigidTranslateMove{0.1}, 1);
        mix.add(cpu::mc::GeneralizedReptationMove{0.7}, 1);
        if (!rigid_first)
            mix.add(cpu::mc::RigidTranslateMove{0.1}, 1);
        // A final CBMC child reserves just two rows after the restride.
        if (add_cbmc)
            mix.add(cpu::mc::CBMCMove{{{1, 2, 3}}, 1, 0.5, 0}, 1);
        mix.build({h.ctx, frame});

        // Choose a first rigid draw using this library's distribution.
        for (unsigned seed = 1; seed <= 64; ++seed)
        {
            h.rng.seed(seed);
            auto probe = h.rng;
            if ((random::UniformReal(0, add_cbmc ? 3 : 2)(probe) < 1) == rigid_first)
                break;
        }
        const auto& patch = h.txn.patch();
        EXPECT_EQ(patch.meta.get(kBondPerAtom), 2);
        EXPECT_EQ(patch.meta.get(kMaxSpecial), 6);
        EXPECT_GE(patch.capacity(), 6);
        const auto* storage = patch.span(kAtom_x).data();
        mix.launch(h.launch());
        ASSERT_EQ(h.txn.size(), 3U);
        EXPECT_EQ(patch.span(kAtom_x).data(), storage);
        h.txn.rollback(frame);
        EXPECT_EQ(patch.span(kAtom_x).data(), storage);
        mix.destroy({h.ctx, frame});
    }
}

/// One leaf per launch, never a retry after an empty proposal, and a nested
/// selector's leaves are drawn at the nested selector's share of the weight.
TEST(MoveSelector, LaunchFiresOneLeafAtConfiguredWeights)
{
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

TEST(MoveSelector, LaunchSkipsBootstrapPassWithoutDrawing)
{
    MoverHarness h{4};
    cpu::mc::MoveSelector sel = cpu::mc::MoveSelector{}.add(cpu::mc::TranslateMove{0.1}, 1.0);
    const auto rng_before = h.rng; // no RNG consumption on bootstrap
    sel.launch(h.launch(/*step=*/-1));
    EXPECT_EQ(h.txn.size(), 0u);
    EXPECT_TRUE(rng_before == h.rng);
}

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(MoveSelector, AddOnTemporaryKeepsChainOwnedByDriver)
{
    // `MoveSelector{}.add(…)` must stay an rvalue, so that Driver takes the owning
    // branch: an lvalue reference to the temporary would leave a raw pointer into a
    // dead object. The ref-qualified `add` overloads guarantee it. This test drives
    // exactly that temporary-chain path through build().
    cpu::mc::MC mc{1u};
    mc.set_gcmc(120.0, -0.1, 39.948);
    mc.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 8.5});
    mc.set_neighbor(cpu::NeighborList<>{8.5, 1.0, 1, 0, true});
    mc.set_mover(cpu::mc::MoveSelector{}
                     .add(cpu::mc::TranslateMove{0.2}, 0.5)
                     .add(cpu::mc::InsertDeleteMove{1, 18, 39.948}, 0.5));
    EXPECT_NO_THROW(mc.build());
}
#endif // ATV_HAS_POTENTIALS && ATV_HAS_NEIGHBOR

TEST(MoveSelector, BuildRejectsConnectivityChangesWithNestedFixedPaths)
{
    MoverHarness h(8);
    cpu::mc::MoveSelector mix;
    mix.add(cpu::mc::MoveSelector{}.add(cpu::mc::InterphaseRotationMove(.35), 1), 1)
        .add(cpu::mc::GeneralizedReptationMove(1.), 1);
    try
    {
        mix.build({h.ctx, h.frame});
        FAIL() << "Expected incompatible mover rejection";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("fixed and changing"), std::string::npos);
    }
}
