/// @file tests/cpu/scf/basis_data/test_ecp_def2.cpp
/// @brief Unit tests of `basis_data::ecp_def2()`
///        (cpu/scf/basis_data/ecp_def2.h): the static def2-ECP table — the
///        I (ECP28MWB) and Au (ECP60MWB) channels pinned against PySCF, and
///        the all-electron rows left empty. No SCF.
///
/// Pinned oracle: PySCF 2.14.0, run externally (never a test dependency):
///
///   from pyscf import gto
///   gto.basis.load_ecp("def2-svp", "I")    # and "Au"

#include <gtest/gtest.h>

#include <cstddef>

#include "atomiverse/cpu/scf/basis_data/ecp_def2.h"

using namespace ATV;

TEST(EcpDef2, EcpDef2MatchesPyscfChannelsOfIodineAndGold)
{
    const auto& t = cpu::scf::basis_data::ecp_def2();
    ASSERT_GE(static_cast<int>(t.size()), 87); // Z = 0..86

    // I (Z=53): ECP28MWB — 28 core electrons, s/p/d projectors + local.
    const auto& iodine = t[53];
    EXPECT_EQ(iodine.n_core, 28);
    ASSERT_EQ(iodine.channels.size(), 4u);
    EXPECT_EQ(iodine.channels[0].l, 0);
    EXPECT_EQ(iodine.channels[1].l, 1);
    EXPECT_EQ(iodine.channels[2].l, 2);
    EXPECT_EQ(iodine.channels[3].l, 3); // local U_L, stored last
    // s channel: 7 terms; first (40.015835, 49.994293),
    // last (4.884315, 0.320804); all pure Gaussians (n = 2).
    const auto& s_ch = iodine.channels[0];
    ASSERT_EQ(s_ch.terms.size(), 7u);
    EXPECT_EQ(s_ch.terms.front().n, 2);
    EXPECT_DOUBLE_EQ(s_ch.terms.front().alpha, 40.015835);
    EXPECT_DOUBLE_EQ(s_ch.terms.front().coeff, 49.994293);
    EXPECT_DOUBLE_EQ(s_ch.terms.back().alpha, 4.884315);
    EXPECT_DOUBLE_EQ(s_ch.terms.back().coeff, 0.320804);
    // local channel: 4 terms, first (19.458609, -21.84204).
    const auto& loc = iodine.channels[3];
    ASSERT_EQ(loc.terms.size(), 4u);
    EXPECT_DOUBLE_EQ(loc.terms.front().alpha, 19.458609);
    EXPECT_DOUBLE_EQ(loc.terms.front().coeff, -21.84204);

    // Au (Z=79): ECP60MWB — 60 core electrons.
    const auto& gold = t[79];
    EXPECT_EQ(gold.n_core, 60);
    ASSERT_EQ(gold.channels.size(), 4u);
    const auto& au_s = gold.channels[0];
    ASSERT_EQ(au_s.terms.size(), 4u);
    EXPECT_DOUBLE_EQ(au_s.terms.front().alpha, 13.2051);
    EXPECT_DOUBLE_EQ(au_s.terms.front().coeff, 426.8466792);
    const auto& au_loc = gold.channels[3];
    ASSERT_EQ(au_loc.terms.size(), 2u);
    EXPECT_DOUBLE_EQ(au_loc.terms.front().alpha, 4.78982);
    EXPECT_DOUBLE_EQ(au_loc.terms.front().coeff, 30.4900889);
    EXPECT_DOUBLE_EQ(au_loc.terms.back().alpha, 2.39491);
    EXPECT_DOUBLE_EQ(au_loc.terms.back().coeff, 5.17107381);
}

// All-electron rows are empty: light elements, and the lanthanide gap
// Ce-Lu (not part of the def2 family); Rb and Rn carry an ECP.
TEST(EcpDef2, EcpDef2LeavesAllElectronRowsEmpty)
{
    const auto& t = cpu::scf::basis_data::ecp_def2();
    ASSERT_GE(static_cast<int>(t.size()), 87); // Z = 0..86
    EXPECT_TRUE(t[8].channels.empty());        // O
    EXPECT_TRUE(t[36].channels.empty());       // Kr (def2: Z <= 36 all-electron)
    for (int z = 58; z <= 71; ++z)
        EXPECT_TRUE(t[static_cast<std::size_t>(z)].channels.empty()) << z;
    EXPECT_FALSE(t[37].channels.empty()); // Rb
    EXPECT_FALSE(t[86].channels.empty()); // Rn
}
