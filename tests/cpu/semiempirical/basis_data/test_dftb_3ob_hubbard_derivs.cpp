/// @file tests/cpu/semiempirical/basis_data/test_dftb_3ob_hubbard_derivs.cpp
/// @brief Unit tests of the published 3ob Hubbard derivatives U^d
///        (cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h).

#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Dftb3obHubbardDerivs, HubbardDerivsHaMatchPublishedHcnops)
{
    EXPECT_EQ(k3obHubbardDerivsHa.size(), 96u);
    EXPECT_EQ(k3obHubbardDerivsHa[1], -0.1857);
    EXPECT_EQ(k3obHubbardDerivsHa[6], -0.1492);
    EXPECT_EQ(k3obHubbardDerivsHa[7], -0.1535);
    EXPECT_EQ(k3obHubbardDerivsHa[8], -0.1575);
    // 3ob-3-1 P-P and S-S SKF, Basis/HubbDerivative [Ha].
    EXPECT_EQ(k3obHubbardDerivsHa[15], -0.14);
    EXPECT_EQ(k3obHubbardDerivsHa[16], -0.11);
}

TEST(Dftb3obHubbardDerivs, HubbardDerivsHaAreZeroOutsideHcnops)
{
    for (int z = 0; z <= 95; ++z)
    {
        if (z == 1 || z == 6 || z == 7 || z == 8 || z == 15 || z == 16)
            continue;
        EXPECT_EQ(k3obHubbardDerivsHa[static_cast<std::size_t>(z)], 0.0) << "Z=" << z;
    }
}
