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

TEST(Def2Jkfit, Def2JkfitMatchesWeigendSpotValues)
{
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

    // PySCF 2.15.1 gto.basis.load("def2-universal-jkfit", "Li"), 51 spherical functions.
    const auto& li = tab[3].shells;
    ASSERT_EQ(li.size(), 17u);
    std::vector<int> counts(4);
    for (const auto& shell : li)
        ++counts.at(shell.l);
    EXPECT_EQ(counts, (std::vector<int>{7, 5, 3, 2}));
    EXPECT_DOUBLE_EQ(li[0].alpha.at(0), 188.5699865);
    EXPECT_DOUBLE_EQ(li[0].coeff.at(3), .7351393391);
    EXPECT_DOUBLE_EQ(li[9].coeff.at(0), -.0694324143);
    EXPECT_DOUBLE_EQ(li[13].coeff.at(0), -.2156266973);
    EXPECT_DOUBLE_EQ(li[16].alpha.at(0), .1731146);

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

    // He (Z=2) is absent from the table.
    EXPECT_TRUE(tab[2].shells.empty());
}

// ── Exact raw rows against independent offline PySCF 2.15.1 pins ────────────
#include "../pins/jkfit_basis.h"
#include <vector>

namespace
{
void expect_spice_jkfit_element(int z)
{
    SCOPED_TRACE(z);
    const auto& table = basis_data::def2_jkfit();
    ASSERT_LT(z, static_cast<int>(table.size()));
    for (const auto& pin : spice_jkfit_pins::kElements)
    {
        if (pin.z != z)
            continue;
        const auto& shells = table[z].shells;
        ASSERT_EQ(shells.size(), static_cast<std::size_t>(pin.nshell));
        for (int s = 0; s < pin.nshell; ++s)
        {
            SCOPED_TRACE(s);
            const auto& expected = spice_jkfit_pins::kShells[pin.first_shell + s];
            const auto& actual = shells[s];
            EXPECT_EQ(expected.index, s);
            EXPECT_EQ(actual.l, expected.l);
            ASSERT_EQ(actual.alpha.size(), static_cast<std::size_t>(expected.nprim));
            ASSERT_EQ(actual.coeff.size(), actual.alpha.size());
            for (int p = 0; p < expected.nprim; ++p)
            {
                SCOPED_TRACE(p);
                const auto& row = spice_jkfit_pins::kPrimitives[expected.first_primitive + p];
                EXPECT_EQ(actual.alpha[p], row.exponent);
                EXPECT_EQ(actual.coeff[p], row.coefficient);
            }
        }
        return;
    }
    FAIL() << "No independent JKFIT pin for Z=" << z;
}

} // namespace

// Exact raw data comparisons against independent offline PySCF 2.15.1 pins.
TEST(Def2Jkfit, TableSpiceAcceptanceRawRows)
{
    for (int z : {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})
        expect_spice_jkfit_element(z);
}

TEST(Def2Jkfit, TableSpiceLegacyRawRows)
{
    for (int z : {1, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18})
        expect_spice_jkfit_element(z);
}

TEST(Def2Jkfit, TableSpiceBBrIShellCountsAndCoefficients)
{
    const auto& table = basis_data::def2_jkfit();
    ASSERT_EQ(table.size(), 54u);
    const std::vector<int> expected[] = {{10, 8, 5, 1, 1, 0}, {17, 13, 12, 9, 6, 3}, {11, 10, 10, 7, 5, 3}};
    int entry = 0;
    bool negative = false;
    for (int z : {5, 35, 53})
    {
        SCOPED_TRACE(z);
        std::vector<int> counts(6);
        for (const auto& shell : table[z].shells)
        {
            ASSERT_GE(shell.l, 0);
            ASSERT_LE(shell.l, 5);
            ++counts[shell.l];
            for (double coefficient : shell.coeff)
                negative = negative || coefficient < 0;
        }
        EXPECT_EQ(counts, expected[entry++]);
    }
    ASSERT_EQ(table[5].shells.back().coeff.size(), 1u);
    EXPECT_EQ(table[5].shells.back().coeff[0], 0.7192560004);
    EXPECT_TRUE(negative);
}

TEST(Def2Jkfit, TableSpiceCoverageAndUnsupportedRows)
{
    const auto& table = basis_data::def2_jkfit();
    ASSERT_EQ(table.size(), 54u);
    std::vector<int> present;
    for (int z = 0; z < static_cast<int>(table.size()); ++z)
    {
        if (!table[z].shells.empty())
        {
            present.push_back(z);
        }
    }
    EXPECT_EQ(present, (std::vector<int>{1, 3, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 35, 53}));
}
