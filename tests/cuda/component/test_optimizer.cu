/// @file tests/cuda/component/test_optimizer.cu
/// @brief cuda::Optimizer (cuda/component/optimizer.cuh): the Kind's declared
///        profile category.
///
/// Instantiates the kind only — no device work.

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/cuda/component/optimizer.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Optimizer
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Optimizer, ProfileCategoryIsModify) { EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::modify); }
