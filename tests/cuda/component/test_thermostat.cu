/// @file tests/cuda/component/test_thermostat.cu
/// @brief cuda::Thermostat (cuda/component/thermostat.cuh): the Kind's declared
///        profile category.
///
/// Instantiates the kind only — no device work.

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/cuda/component/thermostat.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Thermostat
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Thermostat, ProfileCategoryIsModify) { EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::modify); }
