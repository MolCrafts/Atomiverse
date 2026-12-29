/// @file tests/cuda/component/test_constraint.cu
/// @brief cuda::Constraint (cuda/component/constraint.cuh): the Kind's declared
///        profile category.
///
/// Instantiates the kind only — no device work.

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/cuda/component/constraint.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Constraint
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Constraint, ProfileCategoryIsModify) { EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::modify); }
