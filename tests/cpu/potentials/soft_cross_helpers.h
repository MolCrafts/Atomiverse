/// @brief Group membership checks shared by the soft-core pair styles.
#pragma once

#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/input_change.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "cpu/neighbor/all_pairs_list.h"

namespace atv_test::potentials
{

template <class Pair>
void expect_nonmigrating_mask_rejected(Pair soft)
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key, {ColDType::Int});
    frame.span(cpu::kAtomGroupMask)[0] = 1;
    frame.span(cpu::kAtomGroupMask)[1] = 2;
    cpu::Context ctx;
    auto list = all_pairs_half(2);
    ctx.md.pair_list = &list;
    EXPECT_THROW(soft.build({ctx, frame}), std::invalid_argument);
}

template <class Pair>
void expect_changed_groups_rejected(Pair soft, ATV::cpu::Frame frame)
{
    using namespace ATV;
    frame.block("atoms").insert(cpu::kAtomGroupMask.key, {.dtype = ColDType::Int, .flags = kColMigrate});
    frame.span(cpu::kAtomGroupMask)[0] = 1;
    frame.span(cpu::kAtomGroupMask)[1] = 2;
    cpu::Context ctx;
    auto list = all_pairs_half(2);
    ctx.md.pair_list = &list;
    soft.build({ctx, frame});
    frame.span(cpu::kAtomGroupMask)[1] = 3;
    EXPECT_THROW(soft.invalidate_inputs(InputChange::Identity, {ctx, frame}), std::invalid_argument);
    frame.span(cpu::kAtomGroupMask)[1] = 2;
    frame.block("atoms").restride("group_mask", 2);
    EXPECT_THROW(soft.invalidate_inputs(InputChange::Identity, {ctx, frame}), std::invalid_argument);
}

template <class Pair>
void expect_sorted_groups(Pair soft, double hard_energy)
{
    using namespace ATV;
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(8);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key, {.dtype = ColDType::Int, .flags = kColState});
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_charge)[i] = 1;
        frame.span(cpu::kAtomGroupMask)[i] = i == 2 ? 2 : 1;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    frame.span(kAtom_x)[0] = 1.25;
    frame.span(kAtom_x)[1] = 3.25;
    frame.span(kAtom_x)[2] = 0.25;
    cpu::Context ctx;
    auto list = all_pairs_half(3);
    ctx.md.pair_list = &list;
    soft.set_lambda(0);
    soft.build({ctx, frame});

    // Tags [3, 1, 2]. Only tags 1 and 2, now two units apart in rows 1 and 2, interact.
    ASSERT_TRUE(cpu::md::sort_owned_atoms(frame, 3, 1));
    ASSERT_EQ(frame.span(kAtom_tag)[0], 3);
    ASSERT_EQ(frame.span(kAtom_tag)[1], 1);
    ASSERT_EQ(frame.span(kAtom_tag)[2], 2);
    EXPECT_EQ(frame.span(cpu::kAtomGroupMask)[0], 2);
    EXPECT_EQ(frame.span(cpu::kAtomGroupMask)[1], 1);
    EXPECT_EQ(frame.span(cpu::kAtomGroupMask)[2], 1);
    soft.launch({ctx, frame, 0, 0});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_NEAR(frame.meta.get(kEnergy), hard_energy, 1e-12);
}

} // namespace atv_test::potentials
