/// @file tests/cuda/dynamics/test_md.cu
/// @brief Unit tests of `cuda::md::MD` (cuda/dynamics/md.cuh): the preset's
///        `install_defaults` attaches no termination criterion.
#include <gtest/gtest.h>

#include <string>

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"

namespace {

/// @brief The real `cuda::md::VelocityVerlet`, the integrator
///        `cuda::md::MD::validate_components()` accepts.
class StubIntegrator : public ATV::cuda::md::VelocityVerlet {
  public:
    StubIntegrator() : ATV::cuda::md::VelocityVerlet(/*dt [fs]=*/1.0) {}
};

class StubForceEvaluator : public ATV::cuda::Potential {
  public:
    std::string name() const override { return "stub_force"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

} // namespace

/// A time budget is not a policy: MD attaches no default handler.
TEST(MD, BuildAttachesNoDefaultCriterion) {
    using namespace ATV;
    cuda::md::MD d;
    StubIntegrator integ;
    StubForceEvaluator force;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    d.build();
    EXPECT_FALSE(d.has_criterion());
}

TEST(MD, SetRespaStoresValidatedLevelSchedule) {
    ATV::cuda::md::MD driver;
    EXPECT_EQ(driver.respa(), nullptr);
    driver.set_respa(ATV::md::Respa({4}));
    ASSERT_NE(driver.respa(), nullptr);
    EXPECT_EQ(driver.respa()->loop(0), 4);
    ATV::md::Respa invalid({4});
    invalid.set_level(ATV::md::RespaTerm::bond, 2)
        .set_level(ATV::md::RespaTerm::pair, 1);
    EXPECT_THROW(driver.set_respa(invalid), std::invalid_argument);
    EXPECT_EQ(driver.respa()->loop(0), 4);
}
