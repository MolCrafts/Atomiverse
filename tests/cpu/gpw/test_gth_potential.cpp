/// @file tests/cpu/gpw/test_gth_potential.cpp
/// @brief Unit tests of `cpu::gpw::GthPotential` (cpu/gpw/gth_potential.h):
///        the table constructor resolves the in-tree GTH entries, with
///        projector counts and coupling matrices read from the tables, and
///        refuses anything that is not tabulated.
///
/// The in-tree tables (cpu/gpw/basis_data/gpw_tables.h) replace a runtime
/// read of a CP2K installation's data directory. All reference numbers below
/// were read by hand from the CP2K data file GTH_POTENTIALS (Krack, TCA 114,
/// 145 (2005) for GTH-PBE): Zn GTH-PBE-q12, Na GTH-PBE-q9, Cl GTH-PBE-q7,
/// Si GTH-PBE-q4, O/H GTH-PBE. Zn-q12 is the transition-metal path: it
/// carries a nonlocal d (l=2) projector channel.
///
/// Unit-scale: table lookups only, no SCF, no parsing anywhere.

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/gth_potential.h"

using ATV::cpu::gpw::GthPotential;

namespace {
constexpr double kTol = 1e-12; // the tables are exact decimal transcriptions
} // namespace

// Zn GTH-PBE-q12: occupation 2 0 10 -> zion 12; local has nexp=0 (no C_i);
// three nonlocal channels l=0 (3 proj), l=1 (2 proj), l=2 (1 proj). A table
// that silently dropped the l=2 (d) channel would still "work" and be
// physically wrong, so the channel structure is asserted.
TEST(GthPotential, ConstructorLoadsZincPbeQ12WithDChannel) {
    GthPotential p = GthPotential(molrs::Element::Zn, "GTH-PBE-q12");
    EXPECT_EQ(p.zion, 12);
    EXPECT_DOUBLE_EQ(p.rloc, 0.51000000);
    EXPECT_TRUE(p.cloc.empty()); // nexp = 0 in the entry

    ASSERT_EQ(p.channels.size(), 3u);
    EXPECT_EQ(p.channels[0].l, 0);
    EXPECT_EQ(p.channels[0].nproj, 3);
    EXPECT_DOUBLE_EQ(p.channels[0].r, 0.40031644);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(0, 0), 11.53004133);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(0, 1), -8.79189815);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(1, 0), -8.79189815); // symmetric fill

    EXPECT_EQ(p.channels[1].l, 1);
    EXPECT_EQ(p.channels[1].nproj, 2);
    EXPECT_DOUBLE_EQ(p.channels[1].r, 0.54318233);

    // The d channel.
    EXPECT_EQ(p.channels[2].l, 2);
    EXPECT_EQ(p.channels[2].nproj, 1);
    EXPECT_DOUBLE_EQ(p.channels[2].r, 0.25095885);
    EXPECT_DOUBLE_EQ(p.channels[2].hij(0, 0), -14.46695795);
}

// Na GTH-PBE-q9 (semicore): occupation 3 6 -> zion 9; two channels l=0,1 each
// with a single projector. No d channel.
TEST(GthPotential, ConstructorLoadsSodiumPbeQ9) {
    GthPotential p = GthPotential(molrs::Element::Na, "GTH-PBE-q9");
    EXPECT_EQ(p.zion, 9);
    EXPECT_DOUBLE_EQ(p.rloc, 0.18000000);
    ASSERT_EQ(p.cloc.size(), 2u);
    EXPECT_DOUBLE_EQ(p.cloc[0], -8.87992393);
    EXPECT_DOUBLE_EQ(p.cloc[1], 3.94443828);

    ASSERT_EQ(p.channels.size(), 2u);
    EXPECT_EQ(p.channels[0].l, 0);
    EXPECT_EQ(p.channels[0].nproj, 1);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(0, 0), 38.69439882);
    EXPECT_EQ(p.channels[1].l, 1);
    EXPECT_EQ(p.channels[1].nproj, 1);
    EXPECT_DOUBLE_EQ(p.channels[1].hij(0, 0), -7.53326705);
}

// Cl GTH-PBE-q7: occupation 2 5 -> zion 7; l=0 has a 2x2 h, l=1 a single proj.
TEST(GthPotential, ConstructorLoadsChlorinePbeQ7) {
    GthPotential p = GthPotential(molrs::Element::Cl, "GTH-PBE-q7");
    EXPECT_EQ(p.zion, 7);
    EXPECT_DOUBLE_EQ(p.rloc, 0.41000000);
    ASSERT_EQ(p.cloc.size(), 1u);
    EXPECT_DOUBLE_EQ(p.cloc[0], -6.39208181);

    ASSERT_EQ(p.channels.size(), 2u);
    EXPECT_EQ(p.channels[0].l, 0);
    ASSERT_EQ(p.channels[0].nproj, 2);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(0, 0), 15.21898983);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(0, 1), -4.93452321);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(1, 0), -4.93452321); // symmetric fill
    EXPECT_DOUBLE_EQ(p.channels[0].hij(1, 1), 6.37044208);
    EXPECT_EQ(p.channels[1].l, 1);
    EXPECT_EQ(p.channels[1].nproj, 1);
    EXPECT_DOUBLE_EQ(p.channels[1].hij(0, 0), 4.33877527);
}

TEST(GthPotential, ConstructorLoadsCarbonPbeQ4) {
    const GthPotential carbon(molrs::Element::C, "GTH-PBE-q4");
    EXPECT_EQ(carbon.zion, 4);
    EXPECT_DOUBLE_EQ(carbon.rloc, 0.33847124);
    ASSERT_EQ(carbon.cloc.size(), 2u);
    EXPECT_DOUBLE_EQ(carbon.cloc[0], -8.80367398);
    EXPECT_DOUBLE_EQ(carbon.cloc[1], 1.33921085);
    ASSERT_EQ(carbon.channels.size(), 1u);
    const auto& channel = carbon.channels.front();
    EXPECT_EQ(channel.l, 0);
    EXPECT_DOUBLE_EQ(channel.r, 0.30257575);
    ASSERT_EQ(channel.nproj, 1);
    EXPECT_DOUBLE_EQ(channel.hij(0, 0), 9.62248665);
}

TEST(GthPotential, ConstructorLoadsAluminiumPbeQ3) {
    const GthPotential p(molrs::Element::Al, "GTH-PBE-q3");
    EXPECT_EQ(p.zion, 3);
    ASSERT_EQ(p.channels.size(), 2u);
    ASSERT_EQ(p.channels[0].nproj, 2);
    EXPECT_DOUBLE_EQ(p.channels[0].hij(1, 0), -1.88883584);
    EXPECT_DOUBLE_EQ(p.channels[1].hij(0, 0), 1.86529857);
}

// Si GTH-PBE-q4 (gpw-pbesol-si table row).
TEST(GthPotential, ConstructorLoadsSiliconPbeQ4) {
    const GthPotential si = GthPotential(molrs::Element::Si, "GTH-PBE-q4");
    EXPECT_EQ(si.zion, 4);
    EXPECT_NEAR(si.rloc, 0.44000000, kTol);
    ASSERT_EQ(si.cloc.size(), 1u);
    EXPECT_NEAR(si.cloc[0], -6.26928833, kTol);
    ASSERT_EQ(si.channels.size(), 2u);
    EXPECT_EQ(si.channels[0].l, 0);
    EXPECT_EQ(si.channels[0].nproj, 2);
    EXPECT_NEAR(si.channels[0].r, 0.43563383, kTol);
    EXPECT_NEAR(si.channels[0].hij(0, 0), 8.95174150, kTol);
    EXPECT_EQ(si.channels[1].l, 1);
    EXPECT_EQ(si.channels[1].nproj, 1);
    EXPECT_NEAR(si.channels[1].hij(0, 0), 2.43127673, kTol);
}

// The light elements of the slab + water.
TEST(GthPotential, ConstructorLoadsOxygenAndHydrogenPbe) {
    const GthPotential o = GthPotential(molrs::Element::O, "GTH-PBE-q6");
    EXPECT_EQ(o.zion, 6);
    EXPECT_GT(o.cloc.size(), 0u);
    EXPECT_GT(o.rloc, 0.0);
    EXPECT_FALSE(o.channels.empty());
    EXPECT_EQ(GthPotential(molrs::Element::H, "GTH-PBE-q1").zion, 1);
}

// No fallback: an unknown potential name throws. A fallback value here would
// be a silently wrong pseudopotential.
TEST(GthPotential, ConstructorRejectsUnknownName) {
    EXPECT_THROW(GthPotential(molrs::Element::Zn, "GTH-NOPE-q12"),
                 std::runtime_error);
}

TEST(GthPotential, ConstructorRejectsUnsupportedElement) {
    EXPECT_THROW(GthPotential(molrs::Element::Pu, "GTH-PBE-q1"),
                 std::runtime_error);
}
