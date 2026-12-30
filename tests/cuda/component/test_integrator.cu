/// @file tests/cuda/component/test_integrator.cu
/// @brief cuda::Integrator (cuda/component/integrator.cuh): the Kind's declared
///        profile category.
///
/// Instantiates the kind only — no device work.

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/cuda/component/integrator.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Integrator
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Integrator, ProfileCategoryIsModify) { EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::modify); }
