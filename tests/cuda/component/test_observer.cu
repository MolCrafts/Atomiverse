/// @file tests/cuda/component/test_observer.cu
/// @brief cuda::Observer role flags.
///
/// Instantiates the kind only — no device work. Needs the CUDA language
/// (box.cuh uses __host__/__device__).

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/observer.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Observer
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Observer, RoleIsFrameImmutableDeferred)
{
    const ATV::Role r = ProbeStub{}.role();
    EXPECT_EQ(r, ATV::RoleFlag::FrameImmutable | ATV::RoleFlag::Deferred);
}

TEST(Observer, ProfileCategoryIsModify) { EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::modify); }
