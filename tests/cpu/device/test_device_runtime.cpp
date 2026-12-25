/// @file tests/cpu/device/test_device_runtime.cpp
/// @brief Unit tests of cpu/device/device_runtime.h: the class
///        `cpu::device::DeviceRuntime` (its profile ownership).

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/device/device_runtime.h"

using namespace ATV;

TEST(DeviceRuntime, ConstructorDefaultsToComponentsLevel) {
    cpu::device::DeviceRuntime device;
    EXPECT_EQ(device.profile().level(), ProfileLevel::components);
    EXPECT_EQ(device.profile().backend(), "cpu");
}

TEST(DeviceRuntime, PublishProfilePointsContextAtProfile) {
    cpu::device::DeviceRuntime device;
    cpu::Context ctx;
    device.publish_profile(ctx);
    EXPECT_EQ(ctx.profile, &device.profile());
}

TEST(DeviceRuntime, EnableProfilingSetsLevelAndClearsSamples) {
    cpu::device::DeviceRuntime device;
    const SiteId s = device.profile().register_site(
        ProfileKey{"md", "force", ProfileCategory::pair, "lj_cut", ""});
    device.profile().record(s, 1.0);
    device.enable_profiling(ProfileLevel::scopes);
    EXPECT_EQ(device.profile().level(), ProfileLevel::scopes);
    EXPECT_EQ(device.profile().stat(s).calls, 0u);
    EXPECT_EQ(device.profile().size(), 1u);
}
