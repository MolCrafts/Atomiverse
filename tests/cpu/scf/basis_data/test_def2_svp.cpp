/// @file tests/cpu/scf/basis_data/test_def2_svp.cpp
/// @brief Unit tests of `basis_data::def2_svp()`
///        (cpu/scf/basis_data/def2_svp.h): the static def2-SVP table carries
///        the third period, the heavy-element valence rows of I and Au (the
///        ECP valence basis), and the Rb-La / Hf-Rn coverage without
///        lanthanides. No SCF.
///
/// Pinned oracle for the heavy rows: PySCF 2.14.0
/// `gto.basis.load("def2-svp", <El>)`, run externally.

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "atomiverse/cpu/scf/basis_data/def2_svp.h"

#include "cpu/scf/basis_data/basis_table_helpers.h"

using namespace ATV;
using atv_test::basis_data::expect_rows_non_empty;

// ── Third period (Z = 11–18) ──

TEST(Def2Svp, Def2SvpCarriesThirdPeriodRows) {
    expect_rows_non_empty(cpu::scf::basis_data::def2_svp(), 11, 18);
}

// ── Heavy-element valence rows (paired with def2-ECP) ──

TEST(Def2Svp, Def2SvpMatchesHeavyValenceRowsOfIodineAndGold) {
    const auto& t = cpu::scf::basis_data::def2_svp();
    ASSERT_GE(static_cast<int>(t.size()), 87);

    // I: [4s 4p 2d] valence shells, first s exponent 445.90489176.
    const auto& iodine = t[53];
    ASSERT_EQ(iodine.shells.size(), 10u);
    const std::vector<int> i_lseq{0, 0, 0, 0, 1, 1, 1, 1, 2, 2};
    for (std::size_t k = 0; k < iodine.shells.size(); ++k)
        EXPECT_EQ(iodine.shells[k].l, i_lseq[k]) << k;
    EXPECT_DOUBLE_EQ(iodine.shells.front().alpha.front(), 445.90489176);
    EXPECT_DOUBLE_EQ(iodine.shells.back().alpha.back(), 0.309);

    // Au: [6s 3p 2d 1f], f exponent 0.72482.
    const auto& gold = t[79];
    ASSERT_EQ(gold.shells.size(), 12u);
    EXPECT_EQ(gold.shells.front().l, 0);
    EXPECT_DOUBLE_EQ(gold.shells.front().alpha.front(), 20.115299);
    EXPECT_EQ(gold.shells.back().l, 3);
    EXPECT_DOUBLE_EQ(gold.shells.back().alpha.back(), 0.72482);
}

// Full def2 heavy coverage Rb-La + Hf-Rn; lanthanides stay absent.
TEST(Def2Svp, Def2SvpCoversRbToLaAndHfToRnWithoutLanthanides) {
    const auto& t = cpu::scf::basis_data::def2_svp();
    ASSERT_GE(static_cast<int>(t.size()), 87);
    for (int z = 37; z <= 57; ++z)
        EXPECT_FALSE(t[static_cast<std::size_t>(z)].shells.empty()) << z;
    for (int z = 58; z <= 71; ++z)
        EXPECT_TRUE(t[static_cast<std::size_t>(z)].shells.empty()) << z;
    for (int z = 72; z <= 86; ++z)
        EXPECT_FALSE(t[static_cast<std::size_t>(z)].shells.empty()) << z;
}
