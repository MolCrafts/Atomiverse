/// @file tests/cpu/semiempirical/basis_data/test_gfn0_tables.cpp
/// @brief Unit tests of the GFN0-xTB element table
///        (cpu/semiempirical/basis_data/gfn0_tables.h).

#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn0Tables, ElementsCoverHcnoPS)
{
    EXPECT_EQ(kGfn0NElements, 6u);
    int mask = 0;
    for (const auto& row : kGfn0Elements)
        mask |= (1 << row.z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
    EXPECT_TRUE(mask & (1 << 15));
    EXPECT_TRUE(mask & (1 << 16));
}

TEST(Gfn0Tables, ReferenceOccupationsGiveWholeElectrons)
{
    for (const auto& row : kGfn0Elements)
    {
        double electrons = 0;
        for (int shell = 0; shell < row.n_shell; ++shell)
            electrons += row.ref_occ[shell];
        EXPECT_EQ(electrons, std::trunc(electrons)) << "Z=" << row.z;
    }
}

// Pracht et al., DOI 10.26434/chemrxiv.8326202.v1, level-0 fit for Z=15,16.
TEST(Gfn0Tables, ThirdPeriodValenceShells)
{
    for (const auto& row : kGfn0Elements)
    {
        if (row.z != 15 && row.z != 16)
            continue;
        ASSERT_EQ(row.n_shell, 3);
        for (int l = 0; l < 3; ++l)
        {
            EXPECT_EQ(row.pqn[l], 3);
            EXPECT_EQ(row.ang[l], l);
            EXPECT_EQ(row.nprim[l], l == 1 ? 3 : 4);
            EXPECT_EQ(row.valence[l], 1);
        }
        EXPECT_DOUBLE_EQ(row.ref_occ[0] + row.ref_occ[1], row.z - 10);
        EXPECT_DOUBLE_EQ(row.ref_occ[2], 0);
        EXPECT_DOUBLE_EQ(row.zeta[2], row.z == 15 ? 1.6661366 : 1.6934107);
        EXPECT_DOUBLE_EQ(row.k_cn[2], row.z == 15 ? -0.09160855 : -0.00694984);
        EXPECT_DOUBLE_EQ(row.k_q_shell[2], row.z == 15 ? 0.1144146 : 0.5229391);
    }
    EXPECT_DOUBLE_EQ(kGfn0Kdd, 2.27);
    EXPECT_DOUBLE_EQ(kGfn0EnScaleD, -0.2);
}
