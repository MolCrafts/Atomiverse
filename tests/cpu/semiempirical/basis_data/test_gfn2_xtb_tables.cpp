/// @file tests/cpu/semiempirical/basis_data/test_gfn2_xtb_tables.cpp
/// @brief Unit tests of the GFN2-xTB element table
///        (cpu/semiempirical/basis_data/gfn2_xtb_tables.h).

#include <cstddef>

#include <iterator>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"

using namespace ATV::cpu::semiempirical::basis_data;

TEST(Gfn2XtbTables, ElementsAreSortedByAtomicNumber)
{
    constexpr int numbers[] = {1, 3, 5, 6, 7, 8, 9, 11, 15, 16, 17, 35, 53};
    ASSERT_EQ(std::size(kGfn2Elements), std::size(numbers));
    for (std::size_t i = 0; i < std::size(numbers); ++i)
        EXPECT_EQ(kGfn2Elements[i].z, numbers[i]);
}

TEST(Gfn2XtbTables, ElementsIncludeAlkaliValenceAndPolarizationShells)
{
    // tblite 0.8.0, gfn2.f90 shell data for neutral Li and Na.
    // xtb 6.8.0 covalentRadD3 and atomicRad in Angstrom.
    for (const auto& row : kGfn2Elements)
    {
        if (row.z != 3 && row.z != 11)
            continue;
        SCOPED_TRACE(row.z);
        ASSERT_EQ(row.n_shell, 2);
        for (int s = 0; s < 2; ++s)
        {
            EXPECT_EQ(row.l[s], s);
            EXPECT_EQ(row.pqn[s], row.z == 3 ? 2 : 3);
            EXPECT_EQ(row.n_prim[s], 4);
            EXPECT_EQ(row.refocc[s], 1 - s);
        }
        EXPECT_EQ(row.mpvcn, 1.);
        EXPECT_EQ(row.mprad, 5.);
        EXPECT_EQ(row.rcov, row.z == 3 ? 1.20 : 1.40);
        EXPECT_EQ(row.rpoly, row.z == 3 ? 1.30 : 1.60);
    }
}

TEST(Gfn2XtbTables, ElementsIncludeEmptyPolarizationShells)
{
    // GFN2 parametrization (Bannwarth et al. 2019), P, S and Cl rows.
    for (const auto& e : kGfn2Elements)
    {
        if (e.z != 15 && e.z != 16 && e.z != 17)
            continue;
        ASSERT_EQ(e.n_shell, 3);
        EXPECT_EQ(e.refocc[0] + e.refocc[1], e.z - 10);
        EXPECT_EQ(e.refocc[2], 0);
        EXPECT_EQ(e.l[2], 2);
        EXPECT_EQ(e.n_prim[2], 3);
        if (e.z == 17)
        {
            // xtb 6.8.0 param_gfn2-xtb.txt, Z=17, lev (eV).
            EXPECT_DOUBLE_EQ(e.level[0], -29.278781);
            EXPECT_DOUBLE_EQ(e.level[1], -12.673758);
            EXPECT_DOUBLE_EQ(e.level[2], -0.240338);
            EXPECT_DOUBLE_EQ(e.zeta[2], 2.476089);
            EXPECT_DOUBLE_EQ(e.kcn[2], 0.1672768);
            EXPECT_DOUBLE_EQ(e.shpoly[2], 0.38045622);
            EXPECT_DOUBLE_EQ(e.lgam[2], 1.5);
            EXPECT_DOUBLE_EQ(e.mpvcn, 1.);
            continue;
        }
        EXPECT_DOUBLE_EQ(e.zeta[2], e.z == 15 ? 1.167533 : 1.702555);
        EXPECT_DOUBLE_EQ(e.kcn[2], e.z == 15 ? 0.2429507 : 0.2007690);
        EXPECT_DOUBLE_EQ(e.shpoly[2], e.z == 15 ? 0.26397535 : 0.25993857);
        EXPECT_DOUBLE_EQ(e.lgam[2], e.z == 15 ? 0.65 : 0.75);
        EXPECT_DOUBLE_EQ(e.mpvcn, 3.);
    }
}

TEST(Gfn2XtbTables, ElementsIncludeBromineAndIodinePolarizationShells)
{
    // GFN2-xTB (Bannwarth et al. 2019), Br 4s4p4d and I 5s5p5d.
    for (const auto& row : kGfn2Elements)
    {
        if (row.z != 35 && row.z != 53)
            continue;
        SCOPED_TRACE(row.z);
        ASSERT_EQ(row.n_shell, 3);
        for (int s = 0; s < 3; ++s)
        {
            EXPECT_EQ(row.l[s], s);
            EXPECT_EQ(row.pqn[s], row.z == 35 ? 4 : 5);
            EXPECT_EQ(row.n_prim[s], s == 2 ? 3 : 4);
        }
        EXPECT_EQ(row.refocc[0], 2);
        EXPECT_EQ(row.refocc[1], 5);
        EXPECT_EQ(row.refocc[2], 0);
    }
}

TEST(Gfn2XtbTables, ElementsIncludeBoronValenceShells)
{
    for (const auto& row : kGfn2Elements)
    {
        if (row.z != 5)
            continue;
        ASSERT_EQ(row.n_shell, 2);
        for (int s = 0; s < 2; ++s)
        {
            EXPECT_EQ(row.l[s], s);
            EXPECT_EQ(row.pqn[s], 2);
            EXPECT_EQ(row.n_prim[s], 4);
            EXPECT_EQ(row.refocc[s], 2 - s);
        }
        // xtb 6.8.0 param_gfn2-xtb.txt, Z=5, lev (eV).
        EXPECT_DOUBLE_EQ(row.level[0], -9.224376);
        EXPECT_DOUBLE_EQ(row.level[1], -7.419002);
        EXPECT_EQ(row.rcov, 0.77);
        EXPECT_EQ(row.rpoly, 0.84);
        return;
    }
    FAIL() << "missing boron";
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
