/// @file tests/cpu/semiempirical/basis_data/test_gfn1_tables.cpp
/// @brief Unit tests of the GFN1-xTB element table
///        (cpu/semiempirical/basis_data/gfn1_tables.h).

#include <cstddef>

#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn1Tables, ElementsCoverHcnoWithPublishedValues)
{
    EXPECT_NEAR(kGfn1Elements[0].zeff, 1.116244, 1e-8);
    EXPECT_NEAR(kGfn1Elements[1].zeff, 4.428763, 1e-8);
    EXPECT_NEAR(kGfn1Elements[1].alpha, 1.281954, 1e-8);
    EXPECT_EQ(std::size(kGfn1Elements), 4u);
    int mask = 0;
    for (const auto& row : kGfn1Elements)
        mask |= (1 << row.z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
    EXPECT_EQ(kGfn1Elements[0].n_ao, 2); // H: 1s+2s
    EXPECT_EQ(kGfn1Elements[1].n_ao, 4); // C: 2s+2p
    EXPECT_FALSE(kGfn1Elements[0].valence[1]);
}
