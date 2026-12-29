/// @file tests/cpu/minimize/internal/test_search_axes.cpp
/// @brief Unit tests of `free_axes` (cpu/minimize/internal/search_axes.h).
#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/minimize/internal/search_axes.h"

namespace
{
using namespace ATV;
using cpu::minimizer::internal::axis_columns;
using cpu::minimizer::internal::free_axes;

/// Atoms 7 and 2, with one `fixed_axes` row for @p tag that freezes y.
cpu::Frame masked(int tag, int y = 1)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 7;
    f.span(kAtom_tag)[1] = 2;
    f.blocks.emplace("fixed_axes", cpu::Block(1));
    for (std::size_t c = 0; c < axis_columns.size(); ++c)
    {
        f.block("fixed_axes").insert(axis_columns[c].key, {.dtype = ColDType::Int});
        f.span(axis_columns[c])[0] = c == 0 ? tag : c == 2 ? y : 0;
    }
    return f;
}

TEST(SearchAxes, FreeAxesCombinesWholeAtomAndAxisMasks)
{
    auto f = masked(2);
    EXPECT_EQ(free_axes(f), (std::vector<std::size_t>{0, 1, 2, 3, 5}));
    f.block("atoms").insert("fixed", {.dtype = ColDType::Int});
    f.span(minimizer::kAtomFixed)[0] = 1;
    f.span(minimizer::kAtomFixed)[1] = 0;
    EXPECT_EQ(free_axes(f), (std::vector<std::size_t>{3, 5}));
}

TEST(SearchAxes, FreeAxesRejectsUnknownTagsAndOtherFlags)
{
    EXPECT_THROW(free_axes(masked(3)), std::invalid_argument);
    EXPECT_THROW(free_axes(masked(2, 2)), std::invalid_argument);
}

TEST(SearchAxes, BuildResolvesTagsAgainAndDropsTheMaskOnUnconstrainedFrames)
{
    auto f = masked(2);
    cpu::minimizer::internal::SearchAxes axes;
    axes.build(f, false);
    ASSERT_NE(axes.data(), nullptr);
    EXPECT_EQ(axes.free_count(2), 5);
    EXPECT_EQ(axes.data()[1], 2);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    axes.build(f, false);
    EXPECT_EQ(axes.data()[0], 2);
    EXPECT_EQ(axes.data()[1], 0);
    axes.build(cpu::Frame(2), true);
    EXPECT_EQ(axes.data(), nullptr);
    EXPECT_EQ(axes.free_count(4), 12);
}

TEST(SearchAxes, BuildRejectsMigrationAndDuplicateTags)
{
    auto f = masked(2);
    cpu::minimizer::internal::SearchAxes axes;
    EXPECT_THROW(axes.build(f, true), std::invalid_argument);
    f.span(kAtom_tag)[0] = 2;
    EXPECT_THROW(axes.build(f, false), std::invalid_argument);
}

TEST(SearchAxes, FreeAxesRequiresScalarIntegerColumns)
{
    for (auto [dtype, width] : {std::pair{ColDType::Int, 2}, std::pair{ColDType::Acc, 1}})
    {
        auto f = masked(2);
        f.block("fixed_axes").erase("fixed_z");
        f.block("fixed_axes").insert("fixed_z", {.dtype = dtype, .cols = width});
        EXPECT_THROW(free_axes(f), std::invalid_argument);
    }
}
} // namespace
