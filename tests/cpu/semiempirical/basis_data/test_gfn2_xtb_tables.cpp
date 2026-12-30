/// @file tests/cpu/semiempirical/basis_data/test_gfn2_xtb_tables.cpp
/// @brief Unit tests of the GFN2-xTB element table
///        (cpu/semiempirical/basis_data/gfn2_xtb_tables.h).

#include <cstddef>

#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn2XtbTables, ElementsCoverHcnofps)
{
    constexpr int numbers[] = {1, 6, 7, 8, 9, 15, 16};
    ASSERT_EQ(std::size(kGfn2Elements), std::size(numbers));
    for (std::size_t i = 0; i < std::size(numbers); ++i)
        EXPECT_EQ(kGfn2Elements[i].z, numbers[i]);
}

TEST(Gfn2XtbTables, ElementsIncludeEmptyPolarizationShells)
{
    // GFN2 parametrization (Bannwarth et al. 2019), P and S rows.
    for (const auto& e : kGfn2Elements)
    {
        if (e.z != 15 && e.z != 16)
            continue;
        ASSERT_EQ(e.n_shell, 3);
        EXPECT_EQ(e.refocc[0] + e.refocc[1], e.z - 10);
        EXPECT_EQ(e.refocc[2], 0);
        EXPECT_EQ(e.l[2], 2);
        EXPECT_EQ(e.n_prim[2], 3);
        EXPECT_DOUBLE_EQ(e.zeta[2], e.z == 15 ? 1.167533 : 1.702555);
        EXPECT_DOUBLE_EQ(e.kcn[2], e.z == 15 ? 0.2429507 : 0.2007690);
        EXPECT_DOUBLE_EQ(e.shpoly[2], e.z == 15 ? 0.26397535 : 0.25993857);
        EXPECT_DOUBLE_EQ(e.lgam[2], e.z == 15 ? 0.65 : 0.75);
        EXPECT_DOUBLE_EQ(e.mpvcn, 3.);
    }
}

TEST(Gfn2XtbTables, ElementsTabulateOxygenMultipoleKernels)
{
    bool found = false;
    for (const auto& row : kGfn2Elements)
    {
        if (row.z != 8)
            continue;
        found = true;
        EXPECT_NE(row.qkernel, 0.0);
        EXPECT_NE(row.dkernel, 0.0);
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
