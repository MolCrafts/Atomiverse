/// @file tests/cpu/semiempirical/basis_data/test_ipea_tables.cpp
/// @brief Unit tests of the IPEA-xTB element table and constants
///        (cpu/semiempirical/basis_data/ipea_tables.h).

#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/ipea_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(IpeaTables, ElementsCoverHcnoWithExtraDiffuseShell) {
    EXPECT_EQ(kIpeaNElements, 4u);
    int mask = 0;
    for (std::size_t i = 0; i < kIpeaNElements; ++i)
        mask |= (1 << kIpeaElements[i].z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
    // Extra (n+1)s on C/N/O; H is double-ζ 1s+2s.
    EXPECT_EQ(kIpeaElements[0].n_shell, 2);
    EXPECT_EQ(kIpeaElements[1].n_shell, 3);
    EXPECT_EQ(kIpeaElements[2].n_shell, 3);
    EXPECT_EQ(kIpeaElements[3].n_shell, 3);
    EXPECT_FALSE(kIpeaElements[1].valence[2]);
    EXPECT_DOUBLE_EQ(kIpeaElements[3].rad, 0.64); // xtb atomicRad(8) [Å]
}

TEST(IpeaTables, ShiftAndElectronicTemperatureMatchXtbPrint) {
    EXPECT_NEAR(kIpeaShiftEv, 4.8455, 5e-4);
    EXPECT_EQ(kIpeaEtempK, 300.0);
}
