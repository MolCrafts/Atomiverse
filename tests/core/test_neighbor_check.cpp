/// @file tests/core/test_neighbor_check.cpp
/// @brief Unit tests of core/neighbor_check.h: the free function
///        `md::skin_trigger_sq` (LAMMPS `neighbor` box-corner skin trigger),
///        with numbers transcribed from LAMMPS e8c4c278a8.

#include <gtest/gtest.h>

#include "atomiverse/core/neighbor_check.h"

using ATV::md::skin_trigger_sq;

TEST(NeighborCheck, SkinTriggerSqShrinksWithBoxCornerMotion) {
    const double skin = 1.0;
    const double ortho[9] = {10, 0, 0, 0, 9, 0, 0, 0, 8};
    EXPECT_DOUBLE_EQ(skin_trigger_sq(ortho, ortho, skin), 0.25);
    // Orthogonal: lo corner fixed, hi corner moves by |(0.3, 0, 0.4)| = 0.5.
    const double grown[9] = {10.3, 0, 0, 0, 9, 0, 0, 0, 8.4};
    EXPECT_NEAR(skin_trigger_sq(ortho, grown, skin), 0.25 * 0.25, 1e-15);
    // A tilt makes the cell triclinic: the four corners with lambda1 = 1
    // move by the xy change 0.2; LAMMPS keeps the first maximum and the
    // next value that is not above it, so delta1 = delta2 = 0.2.
    const double tilted[9] = {10, 0.2, 0, 0, 9, 0, 0, 0, 8};
    const double delta = 0.5 * (skin - (0.2 + 0.2));
    EXPECT_NEAR(skin_trigger_sq(ortho, tilted, skin), delta * delta, 1e-15);
    // Box motion that consumes the skin rebuilds outright.
    const double sheared[9] = {10, 0.6, 0, 0, 9, 0, 0, 0, 8};
    EXPECT_LT(skin_trigger_sq(ortho, sheared, skin), 0.0);
    // A flip moves corners by a box length.
    const double before[9] = {10, 5.1, 0, 0, 9, 0, 0, 0, 8};
    const double flipped[9] = {10, -4.9, 0, 0, 9, 0, 0, 0, 8};
    EXPECT_LT(skin_trigger_sq(before, flipped, skin), 0.0);
    // Zero skin with an unchanged cell: any motion triggers.
    EXPECT_EQ(skin_trigger_sq(ortho, ortho, 0.0), 0.0);
}
