/// @file tests/cpu/scf/basis_data/test_aug_ccpvdz.cpp
/// @brief Unit tests of `basis_data::aug_ccpvdz()`
///        (cpu/scf/basis_data/aug_ccpvdz.h): the static aug-cc-pVDZ table
///        against PySCF. No SCF.
///
/// Pinned oracle: PySCF 2.14.0 `gto.basis.load(<name>, <El>)` (the same
/// `mol._basis` dictionary the generator consumes), run externally per
/// docs/tutorial/appendix-pyscf-oracle.md:
///
///   from pyscf import gto
///   b = gto.basis.load("aug-cc-pvdz", "O")     # per element
///
/// General contractions (multi-column blocks, e.g. the cc-pVDZ s block) are
/// split into one ContractedShell per column by tools/gen_basis_data.py;
/// the l sequences / shell counts below are pinned AFTER that split (the
/// spanned AO space is identical).

#include <gtest/gtest.h>

#include <vector>

#include "atomiverse/cpu/scf/basis_data/aug_ccpvdz.h"

#include "cpu/scf/basis_data/basis_table_helpers.h"

using namespace ATV;
using atv_test::basis_data::expect_rows_non_empty;
using atv_test::basis_data::l_seq;
using atv_test::basis_data::n_cart;
using atv_test::basis_data::n_sph;

// ── aug-cc-pVDZ table structure vs PySCF (after column split) ──────────

TEST(AugCcpvdz, AugCcpvdzMatchesPyscfShellStructure) {
    const auto& t = cpu::scf::basis_data::aug_ccpvdz();
    ASSERT_GE(static_cast<int>(t.size()), 19); // Z=0..18

    // H: 3s2p; 9 spherical AOs.
    const auto& h = t[1];
    EXPECT_EQ(l_seq(h), (std::vector<int>{0, 0, 0, 1, 1}));
    EXPECT_EQ(n_sph(h), 9);
    EXPECT_DOUBLE_EQ(h.shells.front().alpha.front(), 13.01);
    EXPECT_DOUBLE_EQ(h.shells.front().coeff.front(), 0.019685);
    EXPECT_DOUBLE_EQ(h.shells.back().alpha.back(), 0.141);

    // O: 4s3p2d after splitting the 2-column 8-primitive s block;
    // 23 spherical / 25 Cartesian AOs (PySCF mol.nao = 23).
    const auto& o = t[8];
    EXPECT_EQ(l_seq(o), (std::vector<int>{0, 0, 0, 0, 1, 1, 1, 2, 2}));
    EXPECT_EQ(n_sph(o), 23);
    EXPECT_EQ(n_cart(o), 25);
    // Split columns share the primitive set: shells 0 and 1 have the same
    // 8 exponents (general contraction), different coefficient columns.
    ASSERT_EQ(o.shells[0].alpha.size(), 8u);
    EXPECT_EQ(o.shells[0].alpha, o.shells[1].alpha);
    EXPECT_NE(o.shells[0].coeff, o.shells[1].coeff);
    EXPECT_DOUBLE_EQ(o.shells.front().alpha.front(), 11720.0);
    EXPECT_DOUBLE_EQ(o.shells.front().coeff.front(), 0.00071);
    EXPECT_DOUBLE_EQ(o.shells.back().alpha.back(), 0.332);

    // Cl (third period): 6s5p2d after splitting (3-column s, 2-column p);
    // 27 spherical AOs (PySCF mol.nao = 27).
    const auto& cl = t[17];
    EXPECT_EQ(l_seq(cl), (std::vector<int>{0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2}));
    EXPECT_EQ(n_sph(cl), 27);
    EXPECT_DOUBLE_EQ(cl.shells.front().alpha.front(), 127900.0);
    EXPECT_DOUBLE_EQ(cl.shells.front().coeff.front(), 0.000241153);
    EXPECT_DOUBLE_EQ(cl.shells.back().alpha.back(), 0.196);

    // K/Ca are NOT in aug-cc-pVDZ (Kendall-Dunning-Harrison stop at Ar).
    EXPECT_TRUE(static_cast<int>(t.size()) <= 19 || t[19].shells.empty());
}

// ── Third period (Z = 11–18) ───────────────────────────────────────────

TEST(AugCcpvdz, AugCcpvdzCarriesThirdPeriodRows) {
    expect_rows_non_empty(cpu::scf::basis_data::aug_ccpvdz(), 11, 18);
}
