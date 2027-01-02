/// @file tests/cpu/semiempirical/basis_data/test_gfn1_tables.cpp
/// @brief Unit tests of the GFN1-xTB element table
///        (cpu/semiempirical/basis_data/gfn1_tables.h).

#include <cstddef>

#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn1Tables, ElementsKeepSolventOrderAndPublishedValues)
{
    EXPECT_NEAR(kGfn1Elements[0].zeff, 1.116244, 1e-8);
    EXPECT_NEAR(kGfn1Elements[1].zeff, 4.428763, 1e-8);
    EXPECT_NEAR(kGfn1Elements[1].alpha, 1.281954, 1e-8);
    // Grimme et al., JCTC 2017, GFN1 parameter set, Z=9,15,16,17,35,53.
    constexpr int species[] = {1, 6, 7, 8, 15, 16, 9, 17, 35, 53};
    ASSERT_EQ(std::size(kGfn1Elements), std::size(species));
    for (std::size_t i = 0; i < std::size(species); ++i)
    {
        const auto& row = kGfn1Elements[i];
        EXPECT_EQ(row.z, species[i]);
        int orbitals = 0;
        double electrons = 0;
        for (int j = 0; j < row.n_shell; ++j)
        {
            orbitals += 2 * row.ang[j] + 1;
            electrons += row.refocc[j];
        }
        EXPECT_EQ(row.n_ao, orbitals);
        EXPECT_EQ(row.n_val, electrons);
    }
    EXPECT_DOUBLE_EQ(kGfn1Elements[4].level[2], -0.673989 * kXtbEvInHartree);
    EXPECT_DOUBLE_EQ(kGfn1Elements[5].level[2], -1.711261 * kXtbEvInHartree);
    EXPECT_DOUBLE_EQ(kGfn1Elements[4].lgam[1], 0.7469125);
    EXPECT_DOUBLE_EQ(kGfn1Elements[5].lgam[1], 0.8321853);
    EXPECT_DOUBLE_EQ(kGfn1Elements[6].level[1], -17.274415 * kXtbEvInHartree);
    EXPECT_DOUBLE_EQ(kGfn1Elements[7].level[2], -1.190095 * kXtbEvInHartree);
    EXPECT_DOUBLE_EQ(kGfn1Elements[6].rad, 0.60);
    EXPECT_DOUBLE_EQ(kGfn1Elements[7].rad, 1.00);
    EXPECT_EQ(kGfn1Elements[0].n_ao, 2); // H: 1s+2s
    EXPECT_EQ(kGfn1Elements[1].n_ao, 4); // C: 2s+2p
    EXPECT_FALSE(kGfn1Elements[0].valence[1]);
}
