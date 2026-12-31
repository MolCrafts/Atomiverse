/// @file tests/cuda/dynamics/test_md.cu
/// @brief Unit tests of `cuda::md::MD` (cuda/dynamics/md.cuh): the preset's
///        `install_defaults` attaches no termination criterion, and `run`
///        checks the masses before the upload and returns the whole state.
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"

namespace
{

/// @brief The real `cuda::md::VelocityVerlet`, the integrator
///        `cuda::md::MD::validate_components()` accepts.
class StubIntegrator : public ATV::cuda::md::VelocityVerlet
{
  public:
    StubIntegrator() : ATV::cuda::md::VelocityVerlet(/*dt [fs]=*/1.0) {}
};

class StubForceEvaluator : public ATV::cuda::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "stub_force"; }
    void launch(const ATV::cuda::LaunchContext& /*ctx*/) override {}
};

} // namespace

/// A time budget is not a policy: MD attaches no default handler.
TEST(MD, BuildAttachesNoDefaultCriterion)
{
    using namespace ATV;
    cuda::md::MD d;
    StubIntegrator integ;
    StubForceEvaluator force;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    d.build();
    EXPECT_FALSE(d.has_criterion());
}

TEST(MD, SetRespaStoresValidatedLevelSchedule)
{
    ATV::cuda::md::MD driver;
    EXPECT_EQ(driver.respa(), nullptr);
    driver.set_respa(ATV::md::Respa({4}));
    ASSERT_NE(driver.respa(), nullptr);
    EXPECT_EQ(driver.respa()->loop(0), 4);
    ATV::md::Respa invalid({4});
    invalid.set_level(ATV::md::RespaTerm::bond, 2);
    invalid.set_level(ATV::md::RespaTerm::pair, 1);
    EXPECT_THROW(driver.set_respa(invalid), std::invalid_argument);
    for (const auto term : {ATV::md::RespaTerm::efield, ATV::md::RespaTerm::addforce})
    {
        ATV::md::Respa inner({2, 3});
        inner.set_level(term, 1);
        EXPECT_THROW(driver.set_respa(inner), std::invalid_argument);
    }
    EXPECT_EQ(driver.respa()->loop(0), 4);
}

namespace
{

/// Two free atoms whose Frame came without the listed state columns.
ATV::cpu::Frame bare_frame()
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20.0);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[i] = 5.0 + 5.0 * i;
        frame.span(kAtom_mass)[i] = 12.0;
    }
    for (const char* key : {"vx", "vy", "vz", "fx", "fy", "fz", "tag", "charge", "image"})
        frame.block("atoms").mark_unset(key);
    return frame;
}

} // namespace

TEST(MD, RunReturnsTheStateALaterRunContinuesFrom)
{
    using namespace ATV;
    auto frame = bare_frame();
    cuda::md::MD sim;
    sim.set_integrator(cuda::md::VelocityVerlet{1.0});
    sim.on(md::Phase::force).add(StubForceEvaluator{});
    sim.build();
    sim.run(frame, 1);
    const auto& atoms = frame.block("atoms");
    for (const char* key : {"vx", "vy", "vz", "fx", "fy", "fz", "tag", "image"})
        EXPECT_FALSE(atoms.unset(key)) << key;
    EXPECT_TRUE(atoms.unset("charge"));
}

TEST(MD, RunCompilesComponentsMountedWithoutABuild)
{
    using namespace ATV;
    auto frame = bare_frame();
    for (const auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
        frame.span(key)[0] = frame.span(key)[1] = 0.01;
    cuda::md::MD sim;
    sim.set_integrator(cuda::md::VelocityVerlet{1.0});
    sim.on(md::Phase::force).add(StubForceEvaluator{});
    sim.run(frame, 1);
    EXPECT_TRUE(sim.is_built());
    EXPECT_NE(frame.span(kAtom_x)[0], 5.0);

    cuda::md::MD empty;
    auto other = bare_frame();
    EXPECT_THROW(empty.run(other, 1), std::runtime_error);
}

TEST(MD, RunRefusesAZeroMassAtEveryRunBoundary)
{
    using namespace ATV;
    auto frame = bare_frame();
    cuda::md::MD sim;
    sim.set_integrator(cuda::md::VelocityVerlet{1.0});
    sim.on(md::Phase::force).add(StubForceEvaluator{});
    sim.build();
    frame.span(kAtom_mass)[1] = 0;
    EXPECT_THROW(sim.run(frame, 1), std::invalid_argument);
    EXPECT_TRUE(std::as_const(frame).block("atoms").unset("vx"));
    frame.span(kAtom_mass)[1] = 12.0;
    EXPECT_NO_THROW(sim.run(frame, 1));
    frame.span(kAtom_mass)[1] = 0;
    EXPECT_THROW(sim.run(frame, 1), std::invalid_argument);
}
