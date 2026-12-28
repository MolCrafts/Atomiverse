/// @file tests/cuda/component/test_potential.cu
/// @brief cuda::Potential capability probes.
///
/// Instantiates kinds only — no device work. Needs the CUDA language
/// (box.cuh uses __host__/__device__).

#include <gtest/gtest.h>

#include <string>

#include "atomiverse/cuda/component/potential.cuh"

namespace
{

class ProbeStub : public ATV::cuda::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cuda::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace

TEST(Potential, ProvidesEnergyReturnsTrue) { EXPECT_TRUE(ProbeStub{}.provides_energy()); }

TEST(Potential, ProvidesForceReturnsTrue) { EXPECT_TRUE(ProbeStub{}.provides_force()); }

TEST(Potential, ProfileCategoryIsPair) { EXPECT_EQ(ProbeStub{}.profile_category(), ATV::ProfileCategory::pair); }
