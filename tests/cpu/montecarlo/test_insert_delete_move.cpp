/// @file tests/cpu/montecarlo/test_insert_delete_move.cpp
/// @brief Unit tests of `cpu::mc::InsertDeleteMove`
///        (cpu/montecarlo/insert_delete_move.h): constructor guards and
///        `launch()` — the frame-shape guard, the inserted row, the deletion's
///        compaction and its rollback, and the empty proposal of a deletion
///        from N = 0.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/random.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/insert_delete_move.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using Verb = cpu::mc::Transaction::Verb;
using atv_test::montecarlo::MoverHarness;

TEST(InsertDeleteMove, AllowHostsRequiresExplicitOptIn)
{
    const cpu::mc::InsertDeleteMove pure{1, 18, 39.948};
    const cpu::mc::InsertDeleteMove mixture{1, 18, 39.948, true};
    EXPECT_FALSE(pure.allow_hosts());
    EXPECT_TRUE(mixture.allow_hosts());
}

TEST(InsertDeleteMove, ConstructorRejectsInvalidArguments)
{
    EXPECT_THROW((cpu::mc::InsertDeleteMove{0, 18, 1.0}), std::invalid_argument);
    EXPECT_THROW((cpu::mc::InsertDeleteMove{1, 18, 0.0}), std::invalid_argument);
    EXPECT_THROW((cpu::mc::InsertDeleteMove{1, 119, 1.0}), std::invalid_argument);
    EXPECT_THROW((cpu::mc::InsertDeleteMove{1, -1, 1.0}), std::invalid_argument);
}

TEST(InsertDeleteMove, LaunchRejectsMixedOrBondedFrameBeforeMutation)
{
    MoverHarness h{3};
    cpu::mc::InsertDeleteMove mover{1, 18, 39.948};
    h.frame.span(kAtom_type)[1] = 2;
    EXPECT_THROW(mover.launch(h.launch()), std::invalid_argument);
    EXPECT_EQ(h.frame.nlocal(), 3);
    EXPECT_EQ(h.txn.verb(), Verb::None);

    h.frame.span(kAtom_type)[1] = 1;
    h.frame.ensure_bonded_storage();
    EXPECT_THROW(mover.launch(h.launch()), std::invalid_argument);
    EXPECT_EQ(h.frame.nlocal(), 3);
}

TEST(InsertDeleteMove, LaunchInsertionAppendsZeroedRowInsideCell)
{
    MoverHarness h{3};
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    // Drive until an insertion happens (coin is 50/50).
    while (true)
    {
        const int n_before = h.frame.nlocal();
        mv.launch(h.launch());
        if (h.txn.verb() == Verb::Insert)
        {
            const int slot = n_before;
            EXPECT_EQ(h.txn.require_log_proposal_ratio(), 0.0);
            ASSERT_EQ(h.frame.nlocal(), n_before + 1);
            EXPECT_GE(h.frame.span(kAtom_x)[slot], 0.0);
            EXPECT_LT(h.frame.span(kAtom_x)[slot], 10.0);
            EXPECT_GE(h.frame.span(kAtom_y)[slot], 0.0);
            EXPECT_LT(h.frame.span(kAtom_y)[slot], 10.0);
            EXPECT_EQ(h.frame.span(kAtom_vx)[slot], 0.0);
            EXPECT_EQ(h.frame.span(kAtom_fz)[slot], 0.0);
            EXPECT_EQ(h.frame.span(kAtom_charge)[slot], 0.0);
            EXPECT_EQ(h.frame.span(kAtom_num_bond)[slot], 0);
            EXPECT_EQ(h.frame.span(kAtom_mass)[slot], StorageReal(39.948));
            EXPECT_EQ(h.frame.span(kAtom_type)[slot], 1);
            EXPECT_EQ(h.frame.span(kAtom_atomic_number)[slot], 18);
            EXPECT_EQ(h.frame.span(kAtom_tag)[slot], 3);
            break;
        }
        h.txn.rollback(h.frame); // undo the deletion and redraw
    }
}

TEST(InsertDeleteMove, LaunchInsertionStampsOnlyIdentityColumnsFrameCarries)
{
    MoverHarness h{3};
    h.frame.block("atoms").erase(kAtom_atomic_number.key);
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    while (true)
    {
        const int n_before = h.frame.nlocal();
        mv.launch(h.launch());
        if (h.txn.verb() == Verb::Insert)
        {
            EXPECT_EQ(h.frame.span(kAtom_type)[n_before], 1);
            EXPECT_FALSE(h.frame.has("atoms", "atomic_number"));
            break;
        }
        h.txn.rollback(h.frame);
    }
}

TEST(InsertDeleteMove, LaunchDeletionCompactsAndRollbackResurrects)
{
    MoverHarness h{4};
    const cpu::Frame before = h.frame;
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    while (true)
    {
        mv.launch(h.launch());
        if (h.txn.verb() == Verb::Delete)
        {
            EXPECT_EQ(h.frame.nlocal(), 3);
            EXPECT_EQ(h.txn.require_log_proposal_ratio(), 0.0);
            h.txn.rollback(h.frame);
            ASSERT_EQ(h.frame.nlocal(), 4);
            for (int i = 0; i < 4; ++i)
            {
                EXPECT_EQ(h.frame.span(ATV::kAtom_x)[i], before.span(ATV::kAtom_x)[i]) << i;
                EXPECT_EQ(h.frame.span(ATV::kAtom_tag)[i], before.span(ATV::kAtom_tag)[i]) << i;
            }
            break;
        }
        h.txn.rollback(h.frame); // undo the insertion and redraw
    }
}

TEST(InsertDeleteMove, LaunchDeletionRollbackSurvivesGhostSlotOverwrite)
{
    // Once nlocal drops, the compaction survivor's end row is the first ghost
    // slot, and the trial's borders write a periodic image into it. Rollback
    // must not rely on that row still holding the survivor.
    MoverHarness h{4};
    const cpu::Frame before = h.frame;
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    int deletions = 0;
    while (deletions < 24)
    {
        mv.launch(h.launch());
        if (h.txn.verb() == Verb::Delete)
        {
            ++deletions;
            const int freed = h.frame.nlocal();
            h.frame.span(ATV::kAtom_x)[freed] = -999.0; // a ghost image lands
            h.frame.span(ATV::kAtom_tag)[freed] = 77;
            h.txn.rollback(h.frame);
            ASSERT_EQ(h.frame.nlocal(), 4);
            for (int i = 0; i < 4; ++i)
            {
                EXPECT_EQ(h.frame.span(ATV::kAtom_x)[i], before.span(ATV::kAtom_x)[i]) << i;
                EXPECT_EQ(h.frame.span(ATV::kAtom_tag)[i], before.span(ATV::kAtom_tag)[i]) << i;
            }
            continue;
        }
        h.txn.rollback(h.frame); // undo the insertion and redraw
    }
}

TEST(InsertDeleteMove, LaunchDeletionFromEmptyFrameProposesNothing)
{
    MoverHarness h{0};
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    int none_seen = 0;
    for (int k = 0; k < 40; ++k)
    {
        mv.launch(h.launch());
        if (h.txn.verb() == Verb::None)
        {
            ++none_seen; // the N = 0 deletion branch
        }
        else
        {
            h.txn.rollback(h.frame); // reject the insertion, stay at N = 0
        }
    }
    EXPECT_GT(none_seen, 0);
    EXPECT_EQ(h.frame.nlocal(), 0);
}

TEST(InsertDeleteMove, LaunchSelectsUniformGuestRankAndRestoresHostAfterCompaction)
{
    MoverHarness h{4};
    h.frame.span(kAtom_type)[1] = 2;
    h.frame.span(kAtom_atomic_number)[3] = 6;
    h.frame.span(kAtom_charge)[3] = 1;
    h.frame.span(kAtom_mass)[3] = 12;
    const cpu::Frame before = h.frame;
    cpu::mc::InsertDeleteMove move{1, 18, 39.948, true};
    auto reference = h.rng;
    random::UniformReal coin;
    random::UniformInt<int> rank(0, 1);
    int deleted[2]{};
    for (int trial = 0; trial < 64; ++trial)
    {
        move.launch(h.launch());
        if (coin(reference) < 0.5)
        {
            ASSERT_EQ(h.txn.verb(), Verb::Insert);
            EXPECT_DOUBLE_EQ(h.txn.require_log_proposal_ratio(), std::log(5.0 / 3));
            reference.discard(3);
        }
        else
        {
            ASSERT_EQ(h.txn.verb(), Verb::Delete);
            EXPECT_DOUBLE_EQ(h.txn.require_log_proposal_ratio(), std::log(2.0 / 4));
            const int index = rank(reference);
            ++deleted[index];
            const int victim = 2 * index;
            EXPECT_EQ(h.frame.span(kAtom_tag)[victim], before.span(kAtom_tag)[3]);
            EXPECT_EQ(h.frame.span(kAtom_mass)[victim], 12);
            h.frame.copy_row(3, 1); // trial halo overwrites the freed slot
        }
        h.txn.rollback(h.frame);
        ASSERT_EQ(h.frame.nlocal(), 4);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_EQ(h.frame.span(kAtom_tag)[i], before.span(kAtom_tag)[i]);
            EXPECT_EQ(h.frame.span(kAtom_x)[i], before.span(kAtom_x)[i]);
            EXPECT_EQ(h.frame.span(kAtom_type)[i], before.span(kAtom_type)[i]);
            EXPECT_EQ(h.frame.span(kAtom_atomic_number)[i], before.span(kAtom_atomic_number)[i]);
            EXPECT_EQ(h.frame.span(kAtom_charge)[i], before.span(kAtom_charge)[i]);
            EXPECT_EQ(h.frame.span(kAtom_mass)[i], before.span(kAtom_mass)[i]);
        }
    }
    EXPECT_GT(deleted[0], 0);
    EXPECT_GT(deleted[1], 0);
}

TEST(InsertDeleteMove, LaunchUsesOnlyPresentIdentitiesAndIgnoresGhostGuests)
{
    for (const bool type_only : {false, true})
    {
        MoverHarness h{2};
        h.frame.block("atoms").erase(type_only ? kAtom_atomic_number.key : kAtom_type.key);
        h.frame.set_nlocal(1);
        h.frame.set_nghost(1);
        h.frame.span(type_only ? kAtom_type : kAtom_atomic_number)[0] = 6;
        cpu::mc::InsertDeleteMove move{1, 18, 39.948, true};
        h.rng.seed(7);
        move.launch(h.launch());
        ASSERT_EQ(h.txn.verb(), Verb::None);
        EXPECT_EQ(h.frame.nlocal(), 1);
        h.rng.seed(1);
        move.launch(h.launch());
        ASSERT_EQ(h.txn.verb(), Verb::Insert);
        EXPECT_DOUBLE_EQ(h.txn.require_log_proposal_ratio(), std::log(2.0));
        EXPECT_EQ(h.frame.span(type_only ? kAtom_type : kAtom_atomic_number)[1], type_only ? 1 : 18);
        EXPECT_EQ(h.frame.has("atoms", kAtom_type.key), type_only);
        EXPECT_EQ(h.frame.has("atoms", kAtom_atomic_number.key), !type_only);
    }
}

TEST(InsertDeleteMove, LaunchRejectsInvalidMixtureGuestsBeforeMutation)
{
    MoverHarness h{2};
    cpu::mc::InsertDeleteMove move{1, 18, 39.948, true};
    h.frame.span(kAtom_type)[0] = 2;
    h.frame.span(kAtom_charge)[1] = 1;
    EXPECT_THROW(move.launch(h.launch()), std::invalid_argument);
    h.frame.span(kAtom_charge)[1] = 0;
    h.frame.span(kAtom_mass)[1] = 12;
    EXPECT_THROW(move.launch(h.launch()), std::invalid_argument);
    h.frame.block("atoms").erase(kAtom_type.key);
    h.frame.block("atoms").erase(kAtom_atomic_number.key);
    EXPECT_THROW(move.launch(h.launch()), std::invalid_argument);
    EXPECT_EQ(h.txn.verb(), Verb::None);
    EXPECT_EQ(h.frame.nlocal(), 2);
}
