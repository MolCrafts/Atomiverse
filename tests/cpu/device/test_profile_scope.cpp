/// @file tests/cpu/device/test_profile_scope.cpp
/// @brief Unit tests of cpu/device/profile_scope.h: the class
///        `cpu::ProfileScope` and the macro `ATV_PROFILE_SCOPE_ON` built on
///        it.

#include <gtest/gtest.h>

#include "atomiverse/cpu/device/profile_scope.h"

using namespace ATV;

namespace {

/// A profile with one running component site.
struct Running {
    Profile profile{"cpu", "steady_clock"};
    SiteId parent = profile.register_site(
        ProfileKey{"md", "force", ProfileCategory::kspace, "pppm", ""});
    Running() { profile.set_active(parent); }
};

} // namespace

TEST(ProfileScope, DestructorRecordsScopeSiteAtScopesLevel) {
    Running r;
    r.profile.set_level(ProfileLevel::scopes);
    const ProfileSite site("test_profile_scope/fft");
    {
        cpu::ProfileScope scope(&r.profile, site);
    }
    ASSERT_EQ(r.profile.size(), 2u);
    EXPECT_TRUE(r.profile.is_scope(1));
    EXPECT_EQ(r.profile.stat(1).calls, 1u);
    EXPECT_EQ(r.profile.key(1).path(), "md/force/pppm/test_profile_scope/fft");
}

TEST(ProfileScope, ConstructorSkipsBelowScopesLevel) {
    Running r;
    r.profile.set_level(ProfileLevel::components);
    const ProfileSite site("test_profile_scope/fft");
    {
        cpu::ProfileScope scope(&r.profile, site);
    }
    EXPECT_EQ(r.profile.size(), 1u);
}

TEST(ProfileScope, ConstructorAcceptsNullProfile) {
    const ProfileSite site("test_profile_scope/fft");
    cpu::ProfileScope scope(nullptr, site);
    SUCCEED();
}

TEST(ProfileScope, DestructorTracesAtTraceLevel) {
    Running r;
    r.profile.set_level(ProfileLevel::trace);
    r.profile.set_step(4);
    const ProfileSite site("test_profile_scope/halo");
    {
        cpu::ProfileScope scope(&r.profile, site);
    }
    ASSERT_EQ(r.profile.trace_events().size(), 1u);
    EXPECT_EQ(r.profile.trace_events()[0].step, 4);
    EXPECT_LE(r.profile.trace_events()[0].t0_ns,
              r.profile.trace_events()[0].t1_ns);
}

TEST(ProfileScope, MacroRecordsUnderActiveSite) {
    Running r;
    r.profile.set_level(ProfileLevel::scopes);
    Profile* profile = &r.profile;
    for (int i = 0; i < 3; ++i) {
        ATV_PROFILE_SCOPE_ON(profile, "test_profile_scope/loop");
    }
    ASSERT_EQ(r.profile.size(), 2u);
    EXPECT_EQ(r.profile.stat(1).calls, 3u);
}
