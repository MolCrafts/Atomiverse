/// @file tests/cpu/record/test_profile_report.cpp
/// @brief Unit tests of the free functions of cpu/record/profile_report.h on
///        one rank: `reduce_profile`, `emit_profile_table`, `reduce_memory`.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/record/profile_report.h"

using namespace ATV;

namespace {

Profile two_sites() {
    Profile p("cpu", "steady_clock");
    p.set_level(ProfileLevel::components);
    p.record(p.register_site(ProfileKey{"md", "force", ProfileCategory::pair,
                                        "lj_cut", ""}),
             4.0);
    p.record(p.register_site(ProfileKey{"md", "force", ProfileCategory::bond,
                                        "bond_harmonic", ""}),
             1.0);
    p.set_loop(5.0, 1, 100, 250);
    return p;
}

std::size_t cat(ProfileCategory c) { return static_cast<std::size_t>(c); }

} // namespace

TEST(ProfileReport, ReduceProfileReturnsSingleRankStatistics) {
    const cpu::Context ctx;
    const Profile reduced = cpu::reduce_profile(two_sites(), ctx);
    const Profile::Ranks* r = reduced.ranks();
    ASSERT_NE(r, nullptr);
    EXPECT_EQ(r->ranks, 1);
    EXPECT_DOUBLE_EQ(r->sites[0].min, 4.0);
    EXPECT_DOUBLE_EQ(r->sites[0].avg, 4.0);
    EXPECT_DOUBLE_EQ(r->sites[0].max, 4.0);
    EXPECT_DOUBLE_EQ(r->categories[cat(ProfileCategory::pair)].avg, 4.0);
    EXPECT_DOUBLE_EQ(r->categories[cat(ProfileCategory::bond)].avg, 1.0);
    EXPECT_DOUBLE_EQ(r->loop.avg, 5.0);
    // Ghost rows are reduced beside owned rows: halo over-forwarding is
    // visible here before it is visible as Comm seconds.
    EXPECT_DOUBLE_EQ(r->nlocal.max, 100.0);
    EXPECT_DOUBLE_EQ(r->nghost.min, 250.0);
}

TEST(ProfileReport, ReduceProfileLeavesScopeSitesRankLocal) {
    Profile p = two_sites();
    const ProfileSite region("test_profile_report/region");
    p.record(p.scope_site(0, region.id()), 2.0);
    const Profile reduced = cpu::reduce_profile(p, cpu::Context{});
    EXPECT_TRUE(std::isnan(reduced.ranks()->sites[2].max));
    EXPECT_DOUBLE_EQ(reduced.stat(2).total_s, 2.0);
}

TEST(ProfileReport, EmitProfileTableThrowsOnUnreducedProfile) {
    EXPECT_THROW(cpu::emit_profile_table(two_sites(), "md"),
                 std::invalid_argument);
}

TEST(ProfileReport, EmitProfileTableAcceptsReducedProfile) {
    EXPECT_NO_THROW(cpu::emit_profile_table(
        cpu::reduce_profile(two_sites(), cpu::Context{}), "md"));
}

TEST(ProfileReport, ReduceMemoryBucketsByDeclaredCategory) {
    cpu::ComponentMemory m;
    m.by_category[cat(ProfileCategory::pair)] = 10;
    m.by_category[cat(ProfileCategory::kspace)] = 5;
    m.by_category[cat(ProfileCategory::bond)] = 3;
    m.by_category[cat(ProfileCategory::neigh)] = 7;
    m.by_category[cat(ProfileCategory::modify)] = 2;
    m.atoms = 100;
    m.domain = 4;
    const cpu::MemReport rep = cpu::reduce_memory(m, 2048, cpu::Context{});
    EXPECT_EQ(rep.ranks, 1);
    EXPECT_EQ(rep.cat_bytes[0], 100u); // Atoms
    EXPECT_EQ(rep.cat_bytes[1], 15u);  // Pair (+ Kspace)
    EXPECT_EQ(rep.cat_bytes[2], 3u);   // Bonded
    EXPECT_EQ(rep.cat_bytes[3], 7u);   // Neigh
    EXPECT_EQ(rep.cat_bytes[4], 4u);   // Comm (domain maps)
    EXPECT_EQ(rep.cat_bytes[5], 2u);   // Other
    EXPECT_EQ(rep.accounted_bytes, 131u);
    EXPECT_DOUBLE_EQ(rep.rss_max_mb, 2.0);
}
