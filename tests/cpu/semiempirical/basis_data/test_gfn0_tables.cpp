/// @file tests/cpu/semiempirical/basis_data/test_gfn0_tables.cpp
/// @brief Unit tests of the GFN0-xTB element table
///        (cpu/semiempirical/basis_data/gfn0_tables.h).

#include <cmath>
#include <cstddef>
#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn0Tables, ElementsCoverSupportedSpeciesInOrder)
{
    constexpr int species[] = {1, 6, 7, 8, 9, 15, 16, 17};
    ASSERT_EQ(kGfn0NElements, std::size(species));
    for (std::size_t i = 0; i < kGfn0NElements; ++i)
        EXPECT_EQ(kGfn0Elements[i].z, species[i]);
}

// xTB 6.8.0, param_gfn0-xtb.txt, Z=9 and 17. The CN slopes include the factor of 0.1.
TEST(Gfn0Tables, HalogensHaveSevenElectronsAndValenceCoupling)
{
    for (const auto& row : kGfn0Elements)
    {
        if (row.z != 9 && row.z != 17)
            continue;
        SCOPED_TRACE(row.z);
        const int period = row.z == 9 ? 2 : 3;
        ASSERT_EQ(row.n_shell, period);
        for (int l = 0; l < row.n_shell; ++l)
        {
            EXPECT_EQ(row.pqn[l], period);
            EXPECT_EQ(row.ang[l], l);
            EXPECT_EQ(row.nprim[l], l == 1 ? 3 : 4);
            EXPECT_EQ(row.valence[l], 1);
        }
        EXPECT_DOUBLE_EQ(row.ref_occ[0], 2);
        EXPECT_DOUBLE_EQ(row.ref_occ[1], 5);
        EXPECT_DOUBLE_EQ(row.k_cn[0], row.z == 9 ? 0.11952872 : 0.11846012);
        EXPECT_DOUBLE_EQ(row.k_cn[1], row.z == 9 ? -0.02001469 : -0.00422548);
        if (row.z == 17)
        {
            EXPECT_DOUBLE_EQ(row.ref_occ[2], 0);
            EXPECT_DOUBLE_EQ(row.zeta[2], 2.2975192);
            EXPECT_DOUBLE_EQ(row.k_cn[2], -0.10808918);
            EXPECT_DOUBLE_EQ(row.k_q_shell[2], 0.1082906);
        }
    }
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
