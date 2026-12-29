/// @file tests/cuda/component/test_barostat.cu
/// @brief cuda::Barostat (cuda/component/barostat.cuh): the Kind's declared
///        profile category.
///
/// Instantiates the kind only — no device work.

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/cuda/component/barostat.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Barostat
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Barostat, ProfileCategoryIsModify) { EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::modify); }
