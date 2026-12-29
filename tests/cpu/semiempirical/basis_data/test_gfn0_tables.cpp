/// @file tests/cpu/semiempirical/basis_data/test_gfn0_tables.cpp
/// @brief Unit tests of the GFN0-xTB element table
///        (cpu/semiempirical/basis_data/gfn0_tables.h).

#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn0Tables, ElementsCoverHcno)
{
    EXPECT_EQ(kGfn0NElements, 4u);
    int mask = 0;
    for (const auto& row : kGfn0Elements)
        mask |= (1 << row.z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
}
