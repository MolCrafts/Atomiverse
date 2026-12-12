/// @file tests/cpu/scf/basis_data/test_def2_jkfit.cpp
/// @brief Unit test of `basis_data::def2_jkfit()`
///        (cpu/scf/basis_data/def2_jkfit.h): rows of the static
///        def2-universal-JKFIT auxiliary table. No SCF.
///
/// Oracle: Weigend 2002 published values as shipped by PySCF 2.14.0, pinned
/// from `gto.basis.load('def2-universal-jkfit', El)`.

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/def2_jkfit.h"

using namespace ATV;
using namespace ATV::cpu::scf;

TEST(Def2Jkfit, Def2JkfitMatchesWeigendSpotValues) {
    const auto& tab = basis_data::def2_jkfit();

    // H (Z=1): first shell is the 3-primitive s contraction.
    const auto& h = tab[1];
    ASSERT_EQ(h.shells.size(), 6u);
    EXPECT_EQ(h.shells[0].l, 0);
    ASSERT_EQ(h.shells[0].alpha.size(), 3u);
    EXPECT_DOUBLE_EQ(h.shells[0].alpha[0], 22.068343);
    EXPECT_DOUBLE_EQ(h.shells[0].alpha[1], 4.3905712);
    EXPECT_DOUBLE_EQ(h.shells[0].alpha[2], 1.0540787);
    EXPECT_DOUBLE_EQ(h.shells[0].coeff[0], 0.053033986);
    EXPECT_DOUBLE_EQ(h.shells[0].coeff[1], 0.3946522022);
    EXPECT_DOUBLE_EQ(h.shells[0].coeff[2], 0.9172987712);
    // H last shell: uncontracted d, alpha 0.3292649.
    EXPECT_EQ(h.shells[5].l, 2);
    EXPECT_DOUBLE_EQ(h.shells[5].alpha[0], 0.3292649);
    EXPECT_DOUBLE_EQ(h.shells[5].coeff[0], 1.0);

    // C (Z=6): 25 shells; first s contraction head and the g tail.
    const auto& c = tab[6];
    ASSERT_EQ(c.shells.size(), 25u);
    EXPECT_EQ(c.shells[0].l, 0);
    EXPECT_DOUBLE_EQ(c.shells[0].alpha[0], 384.4438241);
    EXPECT_DOUBLE_EQ(c.shells[0].coeff[0], 0.1825786758);
    EXPECT_EQ(c.shells[24].l, 4); // one g shell per first-row element
    EXPECT_DOUBLE_EQ(c.shells[24].alpha[0], 1.1430602);
    EXPECT_DOUBLE_EQ(c.shells[24].coeff[0], 1.0);

    // O (Z=8): first f shell and the g shell.
    const auto& o = tab[8];
    ASSERT_EQ(o.shells.size(), 25u);
    EXPECT_DOUBLE_EQ(o.shells[0].alpha[0], 625.2829811);
    EXPECT_DOUBLE_EQ(o.shells[0].coeff[0], 0.1847924989);
    EXPECT_EQ(o.shells[22].l, 3);
    EXPECT_DOUBLE_EQ(o.shells[22].alpha[0], 3.0293422);
    EXPECT_DOUBLE_EQ(o.shells[22].coeff[0], 0.7615479114);
    EXPECT_EQ(o.shells[24].l, 4);
    EXPECT_DOUBLE_EQ(o.shells[24].alpha[0], 1.6934809);

    // He (Z=2) is deliberately absent (not shipped; no fallback).
    EXPECT_TRUE(tab[2].shells.empty());
}
