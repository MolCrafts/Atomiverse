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
    for (int z = 1; z <= 54; ++z)
    {
        const int count = z <= 2    ? 1
                          : z <= 10 ? 3
                          : z <= 12 ? 5
                          : z <= 18 ? 6
                          : z <= 20 ? 7
                          : z <= 30 ? 9
                          : z <= 36 ? 12
                          : z == 38 ? 9
                          : z == 54 ? 16
                                    : 10;
        EXPECT_EQ(table[z].shells.size(), static_cast<std::size_t>(count)) << z;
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
