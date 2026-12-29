/// @file tests/cpu/gpw/internal/test_plus_u_shells.cpp
/// @brief Unit tests of the correlated shells (cpu/gpw/internal/plus_u_shells.h).

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"

using ATV::cpu::gpw::internal::has_physical_fillings;
using ATV::cpu::gpw::internal::PlusUShells;
using ATV::cpu::linalg::RealMatrix;

TEST(PlusUShells, HasPhysicalFillingsReadsTheEigenvalues)
{
    // Fillings 0 and 1, then -0.6 and 1.6, with the same diagonal.
    EXPECT_TRUE(has_physical_fillings(RealMatrix{{0.5, 0.5}, {0.5, 0.5}}));
    EXPECT_FALSE(has_physical_fillings(RealMatrix{{0.5, 1.1}, {1.1, 0.5}}));
}

TEST(PlusUShells, HasPhysicalFillingsFindsTheShellInThePotential)
{
    // One s function of another atom, then a shell of two functions.
    PlusUShells shells;
    shells.tags = {{0, 0}, {1, 1}, {1, 1}};
    shells.z_of_atom = {1, 8};
    shells.z_keys = {8};
    shells.slots = {{1, 0.2}};
    const auto potential = [](double coupling) -> RealMatrix {
        // U (1/2 - n) with n = {{1/2, c}, {c, 1/2}}.
        return {{9.0, 0.0, 0.0}, {0.0, 0.0, -0.2 * coupling}, {0.0, -0.2 * coupling, 0.0}};
    };
    EXPECT_TRUE(has_physical_fillings(shells, potential(0.5)));
    EXPECT_FALSE(has_physical_fillings(shells, potential(1.1)));
}
