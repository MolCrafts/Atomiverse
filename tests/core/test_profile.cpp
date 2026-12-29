/// @file tests/core/test_profile.cpp
/// @brief Unit tests of core/profile.h: the free name functions, the struct
///        `ProfileKey`, the class `ProfileSite` and the class `Profile`.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/profile.h"

using namespace ATV;

namespace
{

ProfileKey key(const char* component, ProfileCategory category = ProfileCategory::pair)
{
    return ProfileKey{"md", "force", category, component, ""};
}

} // namespace

// ── free functions ─────────────────────────────────────────────────────────

TEST(ProfileNames, CategoryNameIsLowerCase)
{
    EXPECT_EQ(category_name(ProfileCategory::kspace), "kspace");
    EXPECT_EQ(category_name(ProfileCategory::electronic), "electronic");
}

TEST(ProfileNames, ParseProfileLevelRoundTripsLevelName)
{
    for (auto level : {ProfileLevel::off, ProfileLevel::components, ProfileLevel::scopes, ProfileLevel::trace})
        EXPECT_EQ(parse_profile_level(level_name(level)), level);
}

TEST(ProfileNames, ParseProfileLevelThrowsOnUnknownName)
{
    EXPECT_THROW(parse_profile_level("verbose"), std::invalid_argument);
}

// ── ProfileKey ─────────────────────────────────────────────────────────────

TEST(ProfileKey, PathJoinsNodePhaseComponentScope)
{
    ProfileKey k = key("lj_cut");
    EXPECT_EQ(k.path(), "md/force/lj_cut");
    k.scope = "pppm/fft";
    EXPECT_EQ(k.path(), "md/force/lj_cut/pppm/fft");
}

// ── ProfileSite ────────────────────────────────────────────────────────────

TEST(ProfileSite, ConstructorInternsEqualLiteralsToOneId)
{
    const ProfileSite a("test_profile/region");
    const ProfileSite b("test_profile/region");
    EXPECT_EQ(a.id(), b.id());
    EXPECT_EQ(ProfileSite::name(a.id()), "test_profile/region");
}

// ── Profile ────────────────────────────────────────────────────────────────

TEST(Profile, RegisterSiteIsIdempotent)
{
    Profile p("cpu", "steady_clock");
    const SiteId a = p.register_site(key("lj_cut"));
    const SiteId b = p.register_site(key("bond_harmonic", ProfileCategory::bond));
    EXPECT_EQ(p.register_site(key("lj_cut")), a);
    EXPECT_NE(a, b);
    EXPECT_EQ(p.size(), 2u);
}

TEST(Profile, RegisterSiteAppendsOrdinalForSecondInstance)
{
    Profile p("cpu", "steady_clock");
    const int first = 0;
    const int second = 0;
    const SiteId a = p.register_site(key("lj_cut"), &first);
    const SiteId b = p.register_site(key("lj_cut"), &second);
    EXPECT_NE(a, b);
    EXPECT_EQ(p.key(a).path(), "md/force/lj_cut");
    EXPECT_EQ(p.key(b).path(), "md/force/lj_cut#2");
    EXPECT_EQ(p.register_site(key("lj_cut"), &second), b);
    EXPECT_EQ(p.register_site(key("lj_cut"), &first), a);
}

// A nested solver builds new components for every solve; they continue the
// sites of the ones they replace.
TEST(Profile, ReleaseLetsTheNextInstanceTakeOverTheSite)
{
    Profile p("cpu", "steady_clock");
    const ProfileKey key{"scf", "fock", ProfileCategory::electronic, "fock", ""};
    const std::array<int, 3> objects{};
    const SiteId first = p.register_site(key, objects.data());
    p.record(first, 1.0);
    p.release(objects.data());
    EXPECT_EQ(p.stat_of(objects.data()).calls, 1u); // still readable
    EXPECT_EQ(p.register_site(key, &objects[1]), first);
    EXPECT_EQ(p.stat(first).calls, 1u);
    // The site is in use again: a second live instance gets its own.
    const SiteId second = p.register_site(key, &objects[2]);
    EXPECT_NE(second, first);
    EXPECT_EQ(p.key(second).component, "fock#2");
    EXPECT_EQ(p.size(), 2u);
}

TEST(Profile, RegisterSitePrefersTheReleasedSiteOfTheSameInstance)
{
    Profile p("cpu", "steady_clock");
    const ProfileKey key{"scf", "fock", ProfileCategory::electronic, "fock", ""};
    const std::array<int, 2> objects{};
    const SiteId first = p.register_site(key, objects.data());
    const SiteId second = p.register_site(key, &objects[1]);
    p.release(objects.data());
    p.release(&objects[1]);
    EXPECT_EQ(p.register_site(key, &objects[1]), second);
    EXPECT_EQ(p.register_site(key, objects.data()), first);
}

TEST(Profile, CategoryOfScopeSiteIsParentCategory)
{
    Profile p("cpu", "steady_clock");
    const SiteId parent = p.register_site(key("pme", ProfileCategory::kspace));
    const ProfileSite fft("test_profile/category_fft");
    EXPECT_EQ(p.category(p.scope_site(parent, fft.id())), ProfileCategory::kspace);
    EXPECT_EQ(p.category(kNoSite), ProfileCategory::other);
}

TEST(Profile, DropCountsLostSamples)
{
    Profile p("cuda", "cuda_event");
    p.drop(3);
    EXPECT_EQ(p.dropped_samples(), 3u);
    EXPECT_NE(p.json().find("\"incomplete\":true"), std::string::npos);
}

TEST(Profile, RegisterSiteThrowsOnScopeKey)
{
    Profile p("cpu", "steady_clock");
    ProfileKey k = key("pppm");
    k.scope = "pppm/fft";
    EXPECT_THROW(p.register_site(k), std::invalid_argument);
}

TEST(Profile, RecordAccumulatesMinMax)
{
    Profile p("cpu", "steady_clock");
    const SiteId s = p.register_site(key("lj_cut"));
    p.record(s, 2.0);
    p.record(s, 1.0);
    const ProfileStat& st = p.stat(s);
    EXPECT_EQ(st.calls, 2u);
    EXPECT_DOUBLE_EQ(st.total_s, 3.0);
    EXPECT_DOUBLE_EQ(st.min_s, 1.0);
    EXPECT_DOUBLE_EQ(st.max_s, 2.0);
    EXPECT_DOUBLE_EQ(st.sumsq_s2, 5.0);
}

TEST(Profile, RecordDropsWhenSiteUnknown)
{
    Profile p("cpu", "steady_clock");
    p.record(kNoSite, 1.0);
    p.record(7, 1.0);
    EXPECT_EQ(p.dropped_samples(), 2u);
    EXPECT_EQ(p.size(), 0u);
}

TEST(Profile, ScopeSiteComposesParentKey)
{
    Profile p("cpu", "steady_clock");
    const SiteId parent = p.register_site(key("pppm", ProfileCategory::kspace));
    const ProfileSite fft("test_profile/fft");
    const SiteId s = p.scope_site(parent, fft.id());
    EXPECT_EQ(p.scope_site(parent, fft.id()), s);
    EXPECT_TRUE(p.is_scope(s));
    EXPECT_FALSE(p.is_scope(parent));
    EXPECT_EQ(p.key(s).path(), "md/force/pppm/test_profile/fft");
    EXPECT_EQ(p.key(s).category, ProfileCategory::kspace);
}

TEST(Profile, AddAccumulatesMetric)
{
    Profile p("cpu", "steady_clock");
    const SiteId s = p.register_site(key("lj_cut"));
    p.add(s, Metric::bytes_h2d, 10);
    p.add(s, Metric::bytes_h2d, 5);
    EXPECT_EQ(p.metrics(s)[static_cast<std::size_t>(Metric::bytes_h2d)], 15u);
}

TEST(Profile, TraceKeepsEventsOnlyAtTraceLevel)
{
    Profile p("cpu", "steady_clock");
    const SiteId s = p.register_site(key("lj_cut"));
    p.set_level(ProfileLevel::scopes);
    p.trace(s, 3, 10, 20);
    EXPECT_TRUE(p.trace_events().empty());
    p.set_level(ProfileLevel::trace);
    p.trace(s, 3, 10, 20);
    ASSERT_EQ(p.trace_events().size(), 1u);
    EXPECT_EQ(p.trace_events()[0].step, 3);
    EXPECT_EQ(p.trace_events()[0].t1_ns, 20);
}

TEST(Profile, SetLoopAccumulatesWallAndSteps)
{
    Profile p("cpu", "steady_clock");
    p.set_loop(0.5, 1, 10, 4);
    p.set_loop(0.25, 1, 11, 5);
    EXPECT_DOUBLE_EQ(p.loop_seconds(), 0.75);
    EXPECT_EQ(p.steps(), 2);
    EXPECT_EQ(p.nlocal(), 11);
    EXPECT_EQ(p.nghost(), 5);
}

TEST(Profile, ResetKeepsSites)
{
    Profile p("cpu", "steady_clock");
    const SiteId s = p.register_site(key("lj_cut"));
    p.record(s, 1.0);
    p.set_loop(1.0, 1, 1, 1);
    p.reset();
    EXPECT_EQ(p.size(), 1u);
    EXPECT_EQ(p.stat(s).calls, 0u);
    EXPECT_EQ(p.steps(), 0);
    EXPECT_EQ(p.register_site(key("lj_cut")), s);
}

TEST(Profile, SuspensionRestoresLevel)
{
    Profile p("cpu", "steady_clock");
    p.set_level(ProfileLevel::scopes);
    {
        Profile::Suspension suspend(p);
        EXPECT_EQ(p.level(), ProfileLevel::off);
    }
    EXPECT_EQ(p.level(), ProfileLevel::scopes);
}

TEST(Profile, ByCategorySumsComponentSitesOnly)
{
    Profile p("cpu", "steady_clock");
    const SiteId a = p.register_site(key("bond_harmonic", ProfileCategory::bond));
    const SiteId b = p.register_site(key("angle_harmonic", ProfileCategory::bond));
    const ProfileSite region("test_profile/bonded");
    p.record(a, 1.0);
    p.record(b, 2.0);
    p.record(p.scope_site(a, region.id()), 4.0);
    const auto cats = p.by_category();
    EXPECT_DOUBLE_EQ(cats[static_cast<std::size_t>(ProfileCategory::bond)].total_s, 3.0);
}

TEST(Profile, SiteTableHashChangesWithSites)
{
    Profile p("cpu", "steady_clock");
    Profile q("cpu", "steady_clock");
    p.register_site(key("lj_cut"));
    q.register_site(key("lj_cut"));
    EXPECT_EQ(p.site_table_hash(), q.site_table_hash());
    q.register_site(key("coul_long"));
    EXPECT_NE(p.site_table_hash(), q.site_table_hash());
}

TEST(Profile, SetRanksThrowsOnSizeMismatch)
{
    Profile p("cpu", "steady_clock");
    p.register_site(key("lj_cut"));
    EXPECT_EQ(p.ranks(), nullptr);
    EXPECT_THROW(p.set_ranks(Profile::Ranks{}), std::invalid_argument);
    Profile::Ranks r;
    r.sites.assign(1, RankSpread{1.0, 2.0, 3.0});
    p.set_ranks(r);
    ASSERT_NE(p.ranks(), nullptr);
    EXPECT_DOUBLE_EQ(p.ranks()->sites[0].max, 3.0);
}

TEST(Profile, JsonListsEverySite)
{
    Profile p("cpu", "steady_clock");
    p.set_level(ProfileLevel::components);
    const SiteId a = p.register_site(key("lj_cut"));
    p.register_site(key("bond_harmonic", ProfileCategory::bond));
    p.record(a, 0.5);
    const std::string j = p.json();
    EXPECT_NE(j.find("\"schema\":\"atomiverse.profile/1\""), std::string::npos);
    EXPECT_NE(j.find("\"backend\":\"cpu\""), std::string::npos);
    EXPECT_NE(j.find("\"level\":\"components\""), std::string::npos);
    EXPECT_NE(j.find("\"key\":\"md/force/lj_cut\""), std::string::npos);
    EXPECT_NE(j.find("\"key\":\"md/force/bond_harmonic\""), std::string::npos);
    EXPECT_NE(j.find("\"category\":\"bond\""), std::string::npos);
}

TEST(Profile, StatOfSumsEveryPhaseOfOneComponent)
{
    Profile p("cpu", "steady_clock");
    p.set_level(ProfileLevel::components);
    const int component = 0;
    const int other = 0;
    p.record(p.register_site(key("nh"), &component), 0.25);
    p.record(p.register_site(ProfileKey{"md", "end_of_step", ProfileCategory::pair, "nh", ""}, &component), 0.5);
    p.record(p.register_site(key("nh"), &other), 4.0);
    const ProfileStat stat = p.stat_of(&component);
    EXPECT_DOUBLE_EQ(stat.total_s, 0.75);
    EXPECT_DOUBLE_EQ(stat.min_s, 0.25);
    EXPECT_DOUBLE_EQ(stat.max_s, 0.5);
    EXPECT_EQ(stat.calls, 2U);
}

TEST(Profile, StatOfIsEmptyForAnUnknownComponent)
{
    Profile p("cpu", "steady_clock");
    p.set_level(ProfileLevel::components);
    p.record(p.register_site(ProfileKey{"md", "runtime", ProfileCategory::comm, "comm", ""}), 1.0);
    const int stranger = 0;
    EXPECT_EQ(p.stat_of(&stranger).calls, 0U);
    EXPECT_EQ(p.stat_of(nullptr).calls, 0U);
}
