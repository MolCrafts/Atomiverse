/// @file tests/cpu/semiempirical/basis_data/test_ipea_tables.cpp
/// @brief Unit tests of the IPEA-xTB element table and constants
///        (cpu/semiempirical/basis_data/ipea_tables.h).

#include <cstddef>

#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/ipea_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(IpeaTables, ElementsCoverDiffuseAndValenceShells)
{
    // Ásgeirsson et al., Chem. Sci. 2017, IPEA-xTB main-group shells.
    constexpr int species[] = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53};
    ASSERT_EQ(std::size(kIpeaElements), std::size(species));
    for (std::size_t i = 0; i < std::size(species); ++i)
    {
        const auto& row = kIpeaElements[i];
        EXPECT_EQ(row.z, species[i]);
        ASSERT_EQ(row.n_shell, row.z == 1 ? 2 : 3);
        if (row.z == 9 || row.z == 17 || row.z == 35 || row.z == 53)
        {
            EXPECT_EQ(row.n_val, 7);
            EXPECT_EQ(row.refocc[0], 2);
            EXPECT_EQ(row.refocc[1], 5);
            EXPECT_EQ(row.refocc[2], 0);
        }
        if (row.z == 9 || row.z == 17)
        {
            EXPECT_EQ(row.pqn[2], 3);
            EXPECT_DOUBLE_EQ(row.gam, row.z == 9 ? 0.574104 : 0.559471);
            EXPECT_DOUBLE_EQ(row.lgam[1], row.z == 9 ? 1.0808738 : 0.6005102);
            EXPECT_DOUBLE_EQ(row.rad, row.z == 9 ? 0.60 : 1.00);
        }
        if (row.z == 8)
        {
            EXPECT_DOUBLE_EQ(row.rad, 0.64); // xtb atomicRad(8) [Å]
        }
        if (row.z == 35 || row.z == 53)
        {
            // xtb 6.8.0 param_ipea-xtb.txt, 4s4p4d and 5s5p5d, LPARD in tenths.
            for (int n : row.pqn)
                EXPECT_EQ(n, row.z == 35 ? 4 : 5);
            EXPECT_DOUBLE_EQ(row.lgam[2], row.z == 35 ? 0.90 : 0.85);
        }
        if (row.z >= 14)
        {
            EXPECT_EQ(row.ang[2], 2);
            EXPECT_EQ(row.nprim[2], 4);
            EXPECT_TRUE(row.valence[2]);
            EXPECT_EQ(row.n_ao, 9);
        }
        else
        {
            EXPECT_EQ(row.n_ao, row.z == 1 ? 2 : 5);
            EXPECT_EQ(row.nprim[row.n_shell - 1], 3);
            EXPECT_FALSE(row.valence[row.n_shell - 1]);
            EXPECT_EQ(row.ang[row.n_shell - 1], 0);
        }
    }
}

TEST(IpeaTables, ShiftAndElectronicTemperatureMatchXtbPrint)
{
    EXPECT_NEAR(kIpeaShiftEv, 4.8455, 5e-4);
    EXPECT_EQ(kIpeaEtempK, 300.0);
}
