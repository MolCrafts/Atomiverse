/// @file tests/cpu/scf/basis_data/test_pople_631pgs.cpp
/// @brief Unit tests of `basis_data::pople_631pgs()`
///        (cpu/scf/basis_data/pople_631pgs.h): the static 6-31+G* table
///        against PySCF. No SCF.
///
/// Pinned oracle: PySCF 2.14.0 `gto.basis.load(<name>, <El>)` (the same
/// `mol._basis` dictionary the generator consumes), run externally per
/// docs/tutorial/appendix-pyscf-oracle.md:
///
///   from pyscf import gto
///   b = gto.basis.load("6-31+g*", "O")     # per element

#include <gtest/gtest.h>

#include <vector>

#include "atomiverse/cpu/scf/basis_data/pople_631pgs.h"

#include "cpu/scf/basis_data/basis_table_helpers.h"

using namespace ATV;
using atv_test::basis_data::expect_rows_non_empty;
using atv_test::basis_data::l_seq;
using atv_test::basis_data::n_cart;

// ── 6-31+G* table structure vs PySCF gto.basis.load("6-31+g*", El) ────

TEST(Pople631pgs, Pople631pgsMatchesPyscfShellStructure) {
    const auto& t = cpu::scf::basis_data::pople_631pgs();
    ASSERT_GE(static_cast<int>(t.size()), 21); // Z=0..20 (K/Ca included)

    // H: 2 s shells; exponents 18.731137 .. 0.1612778.
    const auto& h = t[1];
    EXPECT_EQ(l_seq(h), (std::vector<int>{0, 0}));
    EXPECT_EQ(n_cart(h), 2);
    EXPECT_DOUBLE_EQ(h.shells.front().alpha.front(), 18.731137);
    EXPECT_DOUBLE_EQ(h.shells.back().alpha.back(), 0.1612778);

    // O: 4s3p1d (diffuse sp as the 4th s + 3rd p); 19 Cartesian AOs.
    const auto& o = t[8];
    EXPECT_EQ(l_seq(o), (std::vector<int>{0, 0, 0, 0, 1, 1, 1, 2}));
    EXPECT_EQ(n_cart(o), 19);
    EXPECT_DOUBLE_EQ(o.shells.front().alpha.front(), 5484.6717);
    EXPECT_DOUBLE_EQ(o.shells.front().coeff.front(), 0.0018311);
    EXPECT_DOUBLE_EQ(o.shells.back().alpha.back(), 0.8);

    // Na and Cl (third period): 5s4p1d; 23 Cartesian AOs.
    const std::vector<int> p3{0, 0, 0, 0, 0, 1, 1, 1, 1, 2};
    const auto& na = t[11];
    EXPECT_EQ(l_seq(na), p3);
    EXPECT_EQ(n_cart(na), 23);
    EXPECT_DOUBLE_EQ(na.shells.front().alpha.front(), 9993.2);
    EXPECT_DOUBLE_EQ(na.shells.back().alpha.back(), 0.175);
    const auto& cl = t[17];
    EXPECT_EQ(l_seq(cl), p3);
    EXPECT_EQ(n_cart(cl), 23);
    EXPECT_DOUBLE_EQ(cl.shells.front().alpha.front(), 25180.1);
    EXPECT_DOUBLE_EQ(cl.shells.front().coeff.front(), 0.001833);
    EXPECT_DOUBLE_EQ(cl.shells.back().alpha.back(), 0.75);

    // He is NOT in this table (kept to the sibling 6-31G* coverage).
    EXPECT_TRUE(t[2].shells.empty());
}

// ── Third period (Z = 11–18) and K/Ca (defined in PySCF's 6-31G family) ──

TEST(Pople631pgs, Pople631pgsCarriesThirdPeriodAndKCaRows) {
    expect_rows_non_empty(cpu::scf::basis_data::pople_631pgs(), 11, 20);
}
