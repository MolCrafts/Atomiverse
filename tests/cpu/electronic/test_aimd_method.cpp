/// @file tests/cpu/electronic/test_aimd_method.cpp
/// @brief Unit tests of the AIMD wrappers of cpu/electronic/aimd_method.h:
///        `CarParrinelloMethod` (constructor validation, method ownership and
///        the nested-node / nuclear-clock protocols of `internal::MethodNode`)
///        and `XlBomdMethod` (XL policy on the owned method).

#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/electronic/aimd_method.h"

namespace
{
// A final, move-only method can be composed but cannot be subclassed.
struct MethodProbe final
{
    MethodProbe() = default;
    MethodProbe(const MethodProbe&) = delete;
    MethodProbe(MethodProbe&&) = default;
    MethodProbe& operator=(const MethodProbe&) = delete;
    MethodProbe& operator=(MethodProbe&&) = delete;
    ~MethodProbe() = default;
    bool cpmd_ = false, xl_bomd_ = false;
    std::optional<ATV::cpu::electronic::ElectronicThermostat> cpmd_thermostat_;
    double cpmd_mu_ = 0, dt = 0;
    int xl_bomd_k_ = 0, builds = 0, launches = 0, destroys = 0;
    [[nodiscard]] bool provides_energy() const { return true; }
    [[nodiscard]] bool provides_force() const { return true; }
    [[nodiscard]] bool requires_full_frame() const { return true; }
    [[nodiscard]] bool requires_tag_index() const { return false; }
    [[nodiscard]] ATV::BigInt default_budget() const { return 37; }
    [[nodiscard]] bool timestep_required() const { return cpmd_; }
    [[nodiscard]] bool timestep_in_femtoseconds() const { return true; }
    void set_timestep(double value) { dt = value; }
    void build_on(ATV::cpu::Runtime& /*unused*/) { ++builds; }
    ATV::BigInt run_nested_erased(ATV::cpu::Context& /*unused*/, ATV::cpu::Frame& /*unused*/, ATV::BigInt budget)
    {
        ++launches;
        return budget;
    }
    void destroy_on(ATV::cpu::Runtime& /*unused*/) { ++destroys; }
};
} // namespace

TEST(CarParrinelloMethod, ConstructorComposesMethodThroughNodeAndClockProtocols)
{
    ATV::cpu::electronic::CarParrinelloMethod<MethodProbe> cp{MethodProbe{}, 1000};
    ATV::cpu::DriverNode& node = cp;
    ASSERT_NE(node.timestep_consumer(), nullptr);
    node.timestep_consumer()->set_timestep(0.25);
    EXPECT_TRUE(node.timestep_consumer()->timestep_required());
    EXPECT_EQ(node.default_budget(), 37);
    ATV::cpu::Runtime runtime;
    ATV::cpu::Context context;
    ATV::cpu::Frame frame;
    node.build_on(runtime);
    EXPECT_EQ(node.run_nested_erased(context, frame, 3), 3);
    node.destroy_on(runtime);
    EXPECT_DOUBLE_EQ(cp.method().cpmd_mu_, 1000);
    EXPECT_DOUBLE_EQ(cp.method().dt, 0.25);
    EXPECT_EQ(cp.method().builds, 1);
    EXPECT_EQ(cp.method().launches, 1);
    EXPECT_EQ(cp.method().destroys, 1);
}

// A driver converts its step to fs only for a consumer that asks for it.
TEST(CarParrinelloMethod, TimestepInFemtosecondsIsThatOfTheMethod)
{
    ATV::cpu::electronic::CarParrinelloMethod<MethodProbe> cp{MethodProbe{}, 1000};
    ATV::cpu::DriverNode& node = cp;
    ASSERT_NE(node.timestep_consumer(), nullptr);
    EXPECT_TRUE(node.timestep_consumer()->timestep_in_femtoseconds());
}

TEST(CarParrinelloMethod, ConstructorRejectsNegativeElectronicMass)
{
    EXPECT_THROW((ATV::cpu::electronic::CarParrinelloMethod<MethodProbe>{MethodProbe{}, -1}), std::invalid_argument);
}

TEST(CarParrinelloMethod, ConstructorHandsTheThermostatToTheMethod)
{
    using ATV::cpu::electronic::ElectronicThermostat;
    ATV::cpu::electronic::CarParrinelloMethod<MethodProbe> free{MethodProbe{}, 1000};
    EXPECT_FALSE(free.method().cpmd_thermostat_.has_value());
    ATV::cpu::electronic::CarParrinelloMethod<MethodProbe> cp{MethodProbe{}, 1000, ElectronicThermostat{2e-5, 20.0}};
    const ElectronicThermostat given = cp.method().cpmd_thermostat_.value_or(ElectronicThermostat{});
    EXPECT_DOUBLE_EQ(given.ekin_target_ha(), 2e-5);
    EXPECT_DOUBLE_EQ(given.tau_e_fs(), 20.0);
}

TEST(XlBomdMethod, ConstructorSetsXlPolicyOnOwnedMethod)
{
    ATV::cpu::electronic::XlBomdMethod<MethodProbe> xl{MethodProbe{}, 7};
    EXPECT_TRUE(xl.method().xl_bomd_);
    EXPECT_EQ(xl.method().xl_bomd_k_, 7);
    EXPECT_FALSE(xl.timestep_required());
}
