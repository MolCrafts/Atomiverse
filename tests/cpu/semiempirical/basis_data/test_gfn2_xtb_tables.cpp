/// @file tests/cpu/semiempirical/basis_data/test_gfn2_xtb_tables.cpp
/// @brief Unit tests of the GFN2-xTB element table
///        (cpu/semiempirical/basis_data/gfn2_xtb_tables.h).

#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn2XtbTables, ElementsCoverHcnof)
{
    EXPECT_EQ(kGfn2NElements, 5u);
    int mask = 0;
    for (std::size_t i = 0; i < kGfn2NElements; ++i)
        mask |= (1 << kGfn2Elements[i].z);
    EXPECT_TRUE(mask & (1 << 1));
    EXPECT_TRUE(mask & (1 << 6));
    EXPECT_TRUE(mask & (1 << 7));
    EXPECT_TRUE(mask & (1 << 8));
    EXPECT_TRUE(mask & (1 << 9));
}

TEST(Gfn2XtbTables, ElementsTabulateOxygenMultipoleKernels)
{
    bool found = false;
    for (std::size_t i = 0; i < kGfn2NElements; ++i)
    {
        if (kGfn2Elements[i].z != 8)
            continue;
        found = true;
        EXPECT_NE(kGfn2Elements[i].qkernel, 0.0);
        EXPECT_NE(kGfn2Elements[i].dkernel, 0.0);
    }
    EXPECT_TRUE(found);
}

TEST(Gfn2XtbTables, ElementsDistinguishFluorineRadii)
{
    for (const auto& row : kGfn2Elements)
    {
        if (row.z != 9)
            continue;
        EXPECT_EQ(row.n_shell, 2);
        EXPECT_EQ(row.refocc[0] + row.refocc[1], 7);
        EXPECT_EQ(row.rcov, 0.64);
        EXPECT_EQ(row.rpoly, 0.60);
        EXPECT_EQ(row.mprad, 2.4);
        return;
    }
    FAIL() << "missing fluorine";
}
