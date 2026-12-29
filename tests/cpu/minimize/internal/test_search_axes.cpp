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
} // namespace
