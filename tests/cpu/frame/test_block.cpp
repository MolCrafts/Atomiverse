/// @file tests/cpu/frame/test_block.cpp
/// @brief Unit tests of `cpu::Block` (cpu/frame/block.h): runtime column
///        insertion rejects collisions and invalidates outstanding spans.

#include <gtest/gtest.h>

#include <stdexcept>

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
