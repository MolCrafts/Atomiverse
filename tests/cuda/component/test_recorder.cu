/// @file tests/cuda/component/test_recorder.cu
/// @brief cuda::Recorder role flags.
///
/// Instantiates the kind only — no device work. Needs the CUDA language
/// (box.cuh uses __host__/__device__).

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/recorder.cuh"

namespace {

class ProbeStub : public ATV::cuda::Recorder {
  public:
    std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Recorder, RoleIncludesExternalIO) {
    const ATV::Role r = ProbeStub{}.role();
    EXPECT_EQ(r, ATV::RoleFlag::FrameImmutable | ATV::RoleFlag::Deferred
                     | ATV::RoleFlag::ExternalIO);
}

TEST(Recorder, ProfileCategoryIsOutput) {
    EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::output);
}
