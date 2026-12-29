/// @file tests/cpu/scf/basis_data/test_minix.cpp
#include "atomiverse/cpu/scf/basis_data/minix.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "cpu/scf/basis_data/basis_table_helpers.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

TEST(Minix, MinixMatchesPublishedShellCounts)
{
    // Sure and Grimme, doi:10.1002/jcc.23317, Table 1 and minix.txt.
    const auto& table = basis_data::minix();
    ASSERT_EQ(table.size(), 55U);
    atv_test::basis_data::expect_rows_non_empty(table, 1, 54);
    // Last Z, radial shell count and spherical orbital count per block.
    struct Row
    {
        int last;
        std::size_t shells;
        int orbitals;
    };
    constexpr Row blocks[] = {{2, 1, 1},    {10, 3, 5},   {12, 5, 9},  {18, 6, 14},  {20, 7, 11},  {30, 9, 21},
                              {36, 12, 32}, {37, 10, 24}, {38, 9, 23}, {48, 10, 24}, {53, 10, 26}, {54, 16, 50}};
    int first = 1;
    for (const auto& block : blocks)
    {
        for (int z = first; z <= block.last; ++z)
        {
            EXPECT_EQ(table[z].shells.size(), block.shells) << z;
            EXPECT_EQ(atv_test::basis_data::n_sph(table[z]), block.orbitals) << z;
        }
        first = block.last + 1;
    }
    EXPECT_DOUBLE_EQ(table[1].shells.front().alpha.front(), 7.034063);
    EXPECT_DOUBLE_EQ(table[3].shells.back().alpha.front(), 0.10);
    EXPECT_EQ(table[13].shells.back().l, 2);
    EXPECT_EQ(internal::default_orbital_ecp(BasisSet::MINIX), "def2-ECP");
}

TEST(Minix, MinixNormalizesSphericalShells)
{
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 13;
    const ShellList shells{AtomList{frame}, BasisSet::MINIX};
    xt::xtensor<double, 2> transform;
    const auto s = internal::IntegralWorkspace::overlap(shells, &transform);
    ASSERT_EQ(s.shape()[0], 14U);
    for (int i = 0; i < 14; ++i)
        EXPECT_NEAR(s(i, i), 1, 1e-13);
}

TEST(Minix, MinixRejectsElementsBeyondXenon)
{
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 55;
    EXPECT_THROW((ShellList{AtomList{frame}, BasisSet::MINIX}), std::runtime_error);
}
