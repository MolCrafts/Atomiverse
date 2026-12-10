/// @file tests/cpu/semiempirical/basis_data/test_gfn2_xtb_tables.cpp
/// @brief Unit tests of the GFN2-xTB element table
///        (cpu/semiempirical/basis_data/gfn2_xtb_tables.h).

#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn2XtbTables, ElementsCoverHcno) {
    EXPECT_EQ(kGfn2NElements, 4u);
    int mask = 0;
    for (std::size_t i = 0; i < kGfn2NElements; ++i)
        mask |= (1 << kGfn2Elements[i].z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
}

TEST(Gfn2XtbTables, ElementsTabulateOxygenMultipoleKernels) {
    bool found = false;
    for (std::size_t i = 0; i < kGfn2NElements; ++i) {
        if (kGfn2Elements[i].z != 8)
            continue;
        found = true;
        EXPECT_NE(kGfn2Elements[i].qkernel, 0.0);
        EXPECT_NE(kGfn2Elements[i].dkernel, 0.0);
    }
    EXPECT_TRUE(found);
}
