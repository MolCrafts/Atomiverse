/// @file tests/cpu/scf/basis_data/test_sto3g.cpp
/// @brief Raw STO-3G contractions before primitive or contraction normalization.
#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/sto3g.h"
#include "support/reference.h"

TEST(Sto3g, Sto3gMatchesRawShellsFromFluorineThroughArgon)
{
    // PySCF 2.15.1, gto.basis.load("sto-3g", symbol) for Z=9..18.
    // Z, Cartesian AO count, shell count, then l and three (exponent, coefficient)
    // pairs per shell in load order, including both channels of each SP record.
    atv_test::Reference pin("sto3g_f_ar");
    const auto& table = ATV::cpu::scf::basis_data::sto3g();
    ASSERT_EQ(table.size(), 19U);
    EXPECT_TRUE(table.front().shells.empty());
    for (std::size_t z = 9; z < table.size(); ++z)
    {
        SCOPED_TRACE(z);
        std::size_t number{};
        std::size_t count{};
        int nao{};
        pin(number, nao, count);
        ASSERT_EQ(number, z);
        const auto& shells = table[z].shells;
        ASSERT_EQ(shells.size(), count);
        int cartesian = 0;
        for (const auto& shell : shells)
        {
            int l{};
            pin(l);
            ASSERT_EQ(shell.l, l);
            cartesian += (l + 1) * (l + 2) / 2;
            ASSERT_EQ(shell.alpha.size(), 3U);
            ASSERT_EQ(shell.coeff.size(), 3U);
            for (std::size_t i = 0; i < shell.alpha.size(); ++i)
            {
                double exponent{};
                double coefficient{};
                pin(exponent, coefficient);
                EXPECT_EQ(shell.alpha[i], exponent);
                EXPECT_EQ(shell.coeff[i], coefficient);
            }
        }
        EXPECT_EQ(cartesian, nao);
    }
}
