/// @file tests/cpu/montecarlo/test_insert_delete_move.cpp
/// @brief Unit tests of `cpu::mc::InsertDeleteMove`
///        (cpu/montecarlo/insert_delete_move.h): constructor guards and
///        `launch()` — the frame-shape guard, the inserted row, the deletion's
///        compaction and its rollback, and the empty proposal of a deletion
///        from N = 0.

#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/insert_delete_move.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using Verb = cpu::mc::Transaction::Verb;
using atv_test::montecarlo::MoverHarness;

TEST(InsertDeleteMove, ConstructorRejectsInvalidArguments) {
    EXPECT_THROW((cpu::mc::InsertDeleteMove{0, 18, 1.0}),
                 std::invalid_argument);
    EXPECT_THROW((cpu::mc::InsertDeleteMove{1, 18, 0.0}),
                 std::invalid_argument);
    EXPECT_THROW((cpu::mc::InsertDeleteMove{1, 119, 1.0}),
                 std::invalid_argument);
    EXPECT_THROW((cpu::mc::InsertDeleteMove{1, -1, 1.0}),
                 std::invalid_argument);
}

TEST(InsertDeleteMove, LaunchRejectsMixedOrBondedFrameBeforeMutation) {
    MoverHarness h{3};
    cpu::mc::InsertDeleteMove mover{1, 18, 39.948};
    h.frame.span(kAtom_type)[1] = 2;
    EXPECT_THROW(mover.launch(h.launch()), std::invalid_argument);
    EXPECT_EQ(h.frame.nlocal(), 3);
    EXPECT_EQ(h.txn.verb, Verb::None);

    h.frame.span(kAtom_type)[1] = 1;
    h.frame.ensure_bonded_storage();
    EXPECT_THROW(mover.launch(h.launch()), std::invalid_argument);
    EXPECT_EQ(h.frame.nlocal(), 3);
}

TEST(InsertDeleteMove, LaunchInsertionAppendsZeroedRowInsideCell) {
    MoverHarness h{3};
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    // Drive until an insertion happens (coin is 50/50).
    while (true) {
        const int n_before = h.frame.nlocal();
        mv.launch(h.launch());
        if (h.txn.verb == Verb::Insert) {
            const int slot = n_before;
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

TEST(InsertDeleteMove, LaunchInsertionStampsOnlyIdentityColumnsFrameCarries) {
    MoverHarness h{3};
    h.frame.block("atoms").erase(kAtom_atomic_number.key);
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    while (true) {
        const int n_before = h.frame.nlocal();
        mv.launch(h.launch());
        if (h.txn.verb == Verb::Insert) {
            EXPECT_EQ(h.frame.span(kAtom_type)[n_before], 1);
            EXPECT_FALSE(h.frame.has("atoms", "atomic_number"));
            break;
        }
        h.txn.rollback(h.frame);
    }
}

TEST(InsertDeleteMove, LaunchDeletionCompactsAndRollbackResurrects) {
    MoverHarness h{4};
    const cpu::Frame before = h.frame;
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    while (true) {
        mv.launch(h.launch());
        if (h.txn.verb == Verb::Delete) {
            EXPECT_EQ(h.frame.nlocal(), 3);
            h.txn.rollback(h.frame);
            ASSERT_EQ(h.frame.nlocal(), 4);
            for (int i = 0; i < 4; ++i) {
                EXPECT_EQ(h.frame.span(ATV::kAtom_x)[i],
                          before.span(ATV::kAtom_x)[i])
                    << i;
                EXPECT_EQ(h.frame.span(ATV::kAtom_tag)[i],
                          before.span(ATV::kAtom_tag)[i])
                    << i;
            }
            break;
        }
        h.txn.rollback(h.frame); // undo the insertion and redraw
    }
}

TEST(InsertDeleteMove, LaunchDeletionRollbackSurvivesGhostSlotOverwrite) {
    // Once nlocal drops, the compaction survivor's end row is the first ghost
    // slot, and the trial's borders write a periodic image into it. Rollback
    // must not rely on that row still holding the survivor.
    MoverHarness h{4};
    const cpu::Frame before = h.frame;
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    int deletions = 0;
    while (deletions < 24) {
        mv.launch(h.launch());
        if (h.txn.verb == Verb::Delete) {
            ++deletions;
            const int freed = h.frame.nlocal();
            h.frame.span(ATV::kAtom_x)[freed] = -999.0; // a ghost image lands
            h.frame.span(ATV::kAtom_tag)[freed] = 77;
            h.txn.rollback(h.frame);
            ASSERT_EQ(h.frame.nlocal(), 4);
            for (int i = 0; i < 4; ++i) {
                EXPECT_EQ(h.frame.span(ATV::kAtom_x)[i],
                          before.span(ATV::kAtom_x)[i])
                    << i;
                EXPECT_EQ(h.frame.span(ATV::kAtom_tag)[i],
                          before.span(ATV::kAtom_tag)[i])
                    << i;
            }
            continue;
        }
        h.txn.rollback(h.frame); // undo the insertion and redraw
    }
}

TEST(InsertDeleteMove, LaunchDeletionFromEmptyFrameProposesNothing) {
    MoverHarness h{0};
    cpu::mc::InsertDeleteMove mv{1, 18, 39.948};
    int none_seen = 0;
    for (int k = 0; k < 40; ++k) {
        mv.launch(h.launch());
        if (h.txn.verb == Verb::None)
            ++none_seen; // the N = 0 deletion branch
        else
            h.txn.rollback(h.frame); // reject the insertion, stay at N = 0
    }
    EXPECT_GT(none_seen, 0);
    EXPECT_EQ(h.frame.nlocal(), 0);
}
