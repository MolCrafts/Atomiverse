/// @file tests/cuda/component/test_component.cu
/// @brief cuda/component/component.cuh: cuda::Component default capability
///        probes (provides_energy / provides_force / provides_hessian) and the
///        request flags a cuda::LaunchContext inherits from its Context.
///
/// Host-side objects only — no device work. Needs the CUDA language
/// (box.cuh uses __host__/__device__).

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/cuda/component/component.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Component, ProvidesEnergyDefaultsFalse) { EXPECT_FALSE(ProbeStub{}.provides_energy()); }

TEST(Component, ProvidesForceDefaultsFalse) { EXPECT_FALSE(ProbeStub{}.provides_force()); }

TEST(Component, ProfileCategoryDefaultsToOther)
{
    EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::other);
}

TEST(Component, ProvidesHessianDefaultsFalse) { EXPECT_FALSE(ProbeStub{}.provides_hessian()); }

// A LaunchContext copies the request flags of its parent Context::exec
// (default member initializers), so a nested launch inherits them.
TEST(LaunchContext, ConstructorInheritsParentRequests)
{
    ATV::cuda::Context runtime;
    ATV::cuda::Frame frame;
    runtime.exec = {nullptr, false, false, true, true};
    const ATV::cuda::LaunchContext launch{runtime, frame, 0, 2};
    EXPECT_FALSE(launch.forces_requested);
    EXPECT_FALSE(launch.stress_requested);
    EXPECT_TRUE(launch.initializing_forces);
    EXPECT_TRUE(launch.trial_evaluation);
}
