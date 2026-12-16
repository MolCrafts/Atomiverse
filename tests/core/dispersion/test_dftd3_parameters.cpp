/// @file tests/core/dispersion/test_dftd3_parameters.cpp
/// @brief Unit tests of `dispersion::D3Params` (core/dispersion/dftd3_parameters.h):
///        the in-tree D3 reference table covers the supported element set and
///        only that set. Table lookups only.

#include <gtest/gtest.h>

#include "atomiverse/core/dispersion/dftd3_parameters.h"

using ATV::dispersion::D3Params;

TEST(D3Params, SupportsElementCoversSupportedSetOnly) {
    for (int z : {1, 8, 11, 17, 18, 30})
        EXPECT_TRUE(D3Params::supports_element(z)) << z;
    for (int z : {6, 7, 26, 94})
        EXPECT_FALSE(D3Params::supports_element(z)) << z;
}

TEST(D3Params, ConstructorFillsTablesForSupportedPairs) {
    const D3Params p{};
    EXPECT_FALSE(p.c6ab[1][1].empty());   // H-H
    EXPECT_FALSE(p.c6ab[30][8].empty());  // Zn-O
    EXPECT_FALSE(p.c6ab[11][17].empty()); // Na-Cl
    EXPECT_GT(p.rcov[30], 0.0);
    EXPECT_GT(p.r2r4[30], 0.0);
    EXPECT_GT(p.r0ab[30][8], 0.0);
}
