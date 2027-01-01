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
    constexpr int species[] = {1, 6, 7, 8, 15, 16};
    ASSERT_EQ(std::size(kIpeaElements), std::size(species));
    for (std::size_t i = 0; i < std::size(species); ++i)
    {
        const auto& row = kIpeaElements[i];
        EXPECT_EQ(row.z, species[i]);
        ASSERT_EQ(row.n_shell, row.z == 1 ? 2 : 3);
        if (row.z == 15 || row.z == 16)
        {
            EXPECT_EQ(row.ang[2], 2);
            EXPECT_EQ(row.nprim[2], 4);
            EXPECT_TRUE(row.valence[2]);
            EXPECT_EQ(row.n_ao, 9);
        }
        else
        {
            EXPECT_FALSE(row.valence[row.n_shell - 1]);
            EXPECT_EQ(row.ang[row.n_shell - 1], 0);
        }
    }
    EXPECT_DOUBLE_EQ(kIpeaElements[3].rad, 0.64); // xtb atomicRad(8) [Å]
}

TEST(IpeaTables, ShiftAndElectronicTemperatureMatchXtbPrint)
{
    EXPECT_NEAR(kIpeaShiftEv, 4.8455, 5e-4);
    EXPECT_EQ(kIpeaEtempK, 300.0);
}
