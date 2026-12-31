#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <random>
#include <stdexcept>

#include "atomiverse/core/random.h"
#include "atomiverse/cpu/montecarlo/transmutation_move.h"
#include "mc_test_helpers.h"

using namespace ATV;
using atv_test::montecarlo::MoverHarness;
using cpu::mc::TransmutationMove;
using Verb = cpu::mc::Transaction::Verb;

TEST(TransmutationMove, RequiresFullFrameForUniformSiteSelection)
{
    const TransmutationMove move(0, 1);
    EXPECT_TRUE(move.requires_full_frame());
}

TEST(TransmutationMove, ConstructorRejectsNegativeOrRepeatedLabels)
{
    EXPECT_THROW((TransmutationMove{-1, 1}), std::invalid_argument);
    EXPECT_THROW((TransmutationMove{1, -1}), std::invalid_argument);
    EXPECT_THROW((TransmutationMove{0, 0}), std::invalid_argument);
}

TEST(TransmutationMove, BuildRejectsInvalidSites)
{
    MoverHarness h(2);
    TransmutationMove move(0, 1);
    auto& frame = h.frame;
    for (const StorageReal mass : {StorageReal{0}, StorageReal{1}, std::numeric_limits<StorageReal>::infinity(),
                                   std::numeric_limits<StorageReal>::quiet_NaN()})
    {
        frame.span(kAtom_mass)[1] = mass;
        EXPECT_THROW(move.build({h.ctx, frame}), std::invalid_argument);
    }
    frame.span(kAtom_type)[0] = frame.span(kAtom_type)[1] = 3;
    EXPECT_THROW(move.build({h.ctx, frame}), std::invalid_argument);
    frame.span(kAtom_type)[0] = 0;
    frame.meta.get(kHasBonded) = 1;
    EXPECT_THROW(move.build({h.ctx, frame}), std::invalid_argument);
    frame.meta.get(kHasBonded) = 0;
    frame.block("atoms").erase(kAtom_type.key);
    EXPECT_THROW(move.build({h.ctx, frame}), std::invalid_argument);
}

TEST(TransmutationMove, LaunchLeavesBootstrapAndRngUntouched)
{
    MoverHarness h(1);
    TransmutationMove move(0, 1);
    const auto rng = h.rng;
    move.build({h.ctx, h.frame});
    move.launch(h.launch(-1));
    EXPECT_EQ(h.txn.verb(), Verb::None);
    EXPECT_EQ(h.frame.span(kAtom_type)[0], 1);
    EXPECT_EQ(h.rng, rng);
}

TEST(TransmutationMove, LaunchDrawsUniformlyFromOwnedUnionAndRecordsOneRow)
{
    MoverHarness h(8);
    auto& frame = h.frame;
    frame.set_nlocal(7);
    frame.set_nghost(1);
    constexpr std::array labels{0, 3, 0, 1, 3, 3, 0, 1};
    constexpr std::array eligible{0, 2, 3, 6};
    for (int i = 0; i < 8; ++i)
        frame.span(kAtom_type)[i] = labels[i];
    frame.span(kAtom_mass)[1] = 4;
    TransmutationMove move(0, 1);
    move.build({h.ctx, frame});
    auto replay = h.rng;
    random::UniformInt<std::size_t> pick(0, eligible.size() - 1);
    for (int step = 0; step < 32; ++step)
    {
        const int row = eligible[pick(replay)];
        move.launch(h.launch(step));
        ASSERT_EQ(h.txn.size(), 1u);
        EXPECT_EQ(h.txn.touched(0), row);
        EXPECT_EQ(h.txn.verb(), labels[row] == 0 ? Verb::AtoB : Verb::BtoA);
        EXPECT_DOUBLE_EQ(h.txn.require_log_proposal_ratio(), 0.);
        EXPECT_EQ(h.txn.patch().span(kAtom_type)[0], labels[row]);
        for (int i = 0; i < 8; ++i)
            EXPECT_EQ(frame.span(kAtom_type)[i], i == row ? 1 - labels[i] : labels[i]);
        h.txn.rollback(frame);
        EXPECT_EQ(frame.span(kAtom_type)[row], labels[row]);
        EXPECT_EQ(frame.nlocal(), 7);
    }
}
