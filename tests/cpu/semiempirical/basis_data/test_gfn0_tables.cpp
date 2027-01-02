/// @file tests/cpu/semiempirical/basis_data/test_gfn0_tables.cpp
/// @brief Unit tests of the GFN0-xTB element table
///        (cpu/semiempirical/basis_data/gfn0_tables.h).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn0Tables, ElementsCoverSupportedSpeciesInOrder)
{
    constexpr int species[] = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53};
    ASSERT_EQ(kGfn0NElements, std::size(species));
    for (std::size_t i = 0; i < kGfn0NElements; ++i)
        EXPECT_EQ(kGfn0Elements[i].z, species[i]);
}

// xTB 6.8.0, param_gfn0-xtb.txt, halogen rows. The CN slopes include the factor of 0.1.
TEST(Gfn0Tables, HalogensHaveSevenElectronsAndValenceCoupling)
{
    struct Halogen
    {
        int z, period;
        double k_cn[3], zeta_d, k_q_d;
    };
    constexpr Halogen halogens[] = {
        {9, 2, {0.11952872, -0.02001469}, 0, 0},
        {17, 3, {0.11846012, -0.00422548, -0.10808918}, 2.2975192, 0.1082906},
        {35, 4, {-0.03614742, 0.03742490, -0.06477093}, 1.9511992, -0.6430662},
        {53, 5, {-0.07187128, 0.04073371, -0.03576737}, 1.7939636, 0.0032647},
    };
    for (const auto& ref : halogens)
    {
        SCOPED_TRACE(ref.z);
        const auto* const row = std::ranges::find(kGfn0Elements, ref.z, &Gfn0Element::z);
        ASSERT_NE(row, std::end(kGfn0Elements));
        ASSERT_EQ(row->n_shell, ref.z == 9 ? 2 : 3);
        for (int l = 0; l < row->n_shell; ++l)
        {
            EXPECT_EQ(row->pqn[l], ref.period);
            EXPECT_EQ(row->ang[l], l);
            EXPECT_EQ(row->nprim[l], l == 1 ? 3 : 4);
            EXPECT_EQ(row->valence[l], 1);
            EXPECT_DOUBLE_EQ(row->k_cn[l], ref.k_cn[l]);
        }
        EXPECT_DOUBLE_EQ(row->ref_occ[0], 2);
        EXPECT_DOUBLE_EQ(row->ref_occ[1], 5);
        if (row->n_shell == 3)
        {
            EXPECT_DOUBLE_EQ(row->ref_occ[2], 0);
            EXPECT_DOUBLE_EQ(row->zeta[2], ref.zeta_d);
            EXPECT_DOUBLE_EQ(row->k_q_shell[2], ref.k_q_d);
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
