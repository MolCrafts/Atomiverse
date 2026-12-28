/// @file tests/cpu/frame/test_block.cpp
/// @brief Unit tests of `cpu::Block` (cpu/frame/block.h): runtime column
///        insertion rejects collisions and invalidates outstanding spans, and
///        the mark of a column its source did not have.

#include <gtest/gtest.h>

#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/block.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

TEST(Block, InsertRejectsCollisions) {
    cpu::Frame frame(2);
    const cpu::ColumnSpec scalar{
        ColDType::Storage, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId};
    EXPECT_THROW(frame.block("atoms").insert("x", scalar), cpu::column_error);
    frame.block("atoms").insert("rho", scalar);
    EXPECT_THROW(frame.block("atoms").insert("rho", scalar), cpu::column_error);
    EXPECT_THROW(
        frame.block("atoms").insert(
            "bad", cpu::ColumnSpec{ColDType::Storage, 0, ColGroup::Core, 0,
                                   kColNone, kDynamicFieldId}),
        std::invalid_argument);
}

TEST(Block, InsertInvalidatesOutstandingSpans) {
    cpu::Frame frame(3);
    auto x = frame.span(kAtom_x);
    frame.block("atoms").insert(
        "rho", cpu::ColumnSpec{ColDType::Storage, 1, ColGroup::Core, 0,
                               kColNone, kDynamicFieldId});
    EXPECT_TRUE(x.stale());
    EXPECT_THROW(static_cast<void>(x.data()), cpu::stale_handle_error);
}

TEST(Block, UnsetLastsUntilSomeoneMayWriteTheColumn) {
    cpu::Frame frame(2);
    auto& atoms = frame.block("atoms");
    EXPECT_FALSE(atoms.unset("charge"));
    atoms.mark_unset("charge");
    atoms.mark_unset("mass");
    EXPECT_EQ(std::as_const(frame).span(kAtom_charge)[0], 0);
    EXPECT_TRUE(atoms.unset("charge"));

    const cpu::Frame copy = frame;
    EXPECT_TRUE(copy.block("atoms").unset("charge"));

    frame.span(kAtom_charge)[0] = 1;
    EXPECT_FALSE(atoms.unset("charge"));
    EXPECT_TRUE(atoms.unset("mass"));
    EXPECT_TRUE(copy.block("atoms").unset("charge"));
    EXPECT_THROW(atoms.mark_unset("no_such_column"), std::exception);
    EXPECT_THROW(static_cast<void>(atoms.unset("no_such_column")),
                 std::exception);
}
