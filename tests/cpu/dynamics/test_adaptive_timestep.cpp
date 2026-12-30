/// @brief Analytic single-selection tests on a uniform force.
#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "cpu/driver/driver_test_helpers.h"

namespace
{
using namespace ATV;

class AdaptiveTimestep : public testing::Test
{
    cpu::Frame frame_ = atv_test::make_trivial_frame();
    cpu::md::MD sim_;

  protected:
    cpu::Frame& frame() { return frame_; }
    cpu::md::MD& sim() { return sim_; }

    void SetUp() override
    {
        sim().set_units("lj");
        sim().set_integrator(cpu::md::VelocityVerlet{0.01});
    }
};

TEST_F(AdaptiveTimestep, ConstructorRejectsInvalidBounds)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(sim().set_adaptive_timestep(nan), std::invalid_argument);
    EXPECT_THROW(sim().set_adaptive_timestep(0), std::invalid_argument);
    EXPECT_THROW(sim().set_adaptive_timestep(1, 0), std::invalid_argument);
    EXPECT_THROW(sim().set_adaptive_timestep(1, 1, -1), std::invalid_argument);
    EXPECT_THROW(sim().set_adaptive_timestep(1, 1, {}, 0), std::invalid_argument);
    EXPECT_THROW(sim().set_adaptive_timestep(1, 1, 1, 1), std::invalid_argument);
    EXPECT_THROW(sim().set_adaptive_timestep(1, 1, {}, {}, nan), std::invalid_argument);
    EXPECT_THROW(sim().set_adaptive_timestep(1, 1, {}, {}, {}, 0), std::invalid_argument);
    sim().set_adaptive_timestep(1, 1, 0);
    EXPECT_THROW(sim().set_adaptive_timestep(1), std::logic_error);
}

TEST_F(AdaptiveTimestep, SelectRestLeavesFiniteInactiveLimit)
{
    sim().set_evaluator(atv_test::NoOpForce{});
    sim().set_adaptive_timestep(1);
    sim().run(frame(), 0);
    EXPECT_DOUBLE_EQ(sim().timestep(), 1e20);
}

TEST_F(AdaptiveTimestep, SelectForceOnlyUsesMass)
{
    frame().span(kAtom_mass)[0] = 4;
    sim().set_evaluator(cpu::md::FixAddForce{2, 0, 0, 0});
    sim().set_adaptive_timestep(1);
    sim().run(frame(), 0);
    // 1 = (2/4) h²/2
    EXPECT_DOUBLE_EQ(sim().timestep(), 2);
}

TEST_F(AdaptiveTimestep, SelectAlignedDriftCorrectsOnce)
{
    frame().span(kAtom_vx)[0] = 1;
    sim().set_evaluator(cpu::md::FixAddForce{2, 0, 0, 0});
    sim().set_adaptive_timestep(1);
    sim().run(frame(), 0);
    // Both bounds give h=1, predicting 2 lengths, hence h/2.
    EXPECT_DOUBLE_EQ(sim().timestep(), 0.5);
}

TEST_F(AdaptiveTimestep, UnfixContinuesWithLastSelectedInterval)
{
    frame().span(kAtom_vx)[0] = 1;
    sim().set_evaluator(cpu::md::FixAddForce{2, 0, 0, 0});
    sim().set_adaptive_timestep(1);
    sim().run(frame(), 1);
    // Constant a=2 gives h=1/2, then v=2 and h=1/(2+1/2).
    EXPECT_DOUBLE_EQ(sim().time(), 0.5);
    EXPECT_DOUBLE_EQ(sim().timestep(), 0.4);
    ASSERT_NE(sim().adaptive_timestep(), nullptr);
    EXPECT_DOUBLE_EQ(sim().adaptive_timestep()->xmax(), 1);
    sim().unfix("adaptive_timestep");
    EXPECT_EQ(sim().adaptive_timestep(), nullptr);
    sim().run(frame(), 2);
    EXPECT_DOUBLE_EQ(sim().timestep(), 0.4);
    EXPECT_DOUBLE_EQ(sim().time(), 1.3);
    EXPECT_NEAR(frame().span(kAtom_vx)[0], 3.6, 1e-6);
}

TEST_F(AdaptiveTimestep, SelectPerpendicularWorkUsesNormProduct)
{
    frame().span(kAtom_vx)[0] = 2;
    sim().set_evaluator(cpu::md::FixAddForce{0, 4, 0, 0});
    sim().set_adaptive_timestep(1, 1, {}, {}, 1);
    sim().run(frame(), 0);
    EXPECT_DOUBLE_EQ(sim().timestep(), 0.125);
}

TEST_F(AdaptiveTimestep, SelectFloorOverridesWork)
{
    frame().span(kAtom_vx)[0] = 2;
    sim().set_evaluator(cpu::md::FixAddForce{0, 4, 0, 0});
    sim().set_adaptive_timestep(1, 1, 0.75, 1, 1);
    sim().run(frame(), 0);
    EXPECT_DOUBLE_EQ(sim().timestep(), 0.75);
}

TEST_F(AdaptiveTimestep, SelectRejectsNonfiniteVelocityAndRecovers)
{
    frame().span(kAtom_vx)[0] = std::numeric_limits<StorageReal>::infinity();
    sim().set_evaluator(atv_test::NoOpForce{});
    sim().set_adaptive_timestep(1, 1, 0.1, 0.25);
    EXPECT_THROW(sim().run(frame(), 0), std::invalid_argument);
    auto fresh = atv_test::make_trivial_frame();
    sim().run(fresh, 0);
    EXPECT_DOUBLE_EQ(sim().timestep(), 0.25);
    EXPECT_DOUBLE_EQ(sim().time(), 0);
}

TEST_F(AdaptiveTimestep, SelectVelocityOnlyRestrictsGroup)
{
    auto pair = atv_test::make_trivial_frame(2);
    pair.span(kAtom_vx)[0] = 100;
    pair.span(kAtom_vy)[1] = 4;
    pair.block("atoms").insert(cpu::kAtomGroupMask.key,
                               cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    pair.span(cpu::kAtomGroupMask)[0] = 1;
    pair.span(cpu::kAtomGroupMask)[1] = 6;
    sim().set_evaluator(atv_test::NoOpForce{});
    sim().set_adaptive_timestep(1, 1, {}, {}, {}, 2);
    sim().run(pair, 0);
    EXPECT_DOUBLE_EQ(sim().timestep(), 0.25);
}

TEST_F(AdaptiveTimestep, SelectHandlesExtremeVelocityNorm)
{
    const auto speed = std::numeric_limits<StorageReal>::max() / 2;
    frame().span(kAtom_vx)[0] = speed;
    sim().set_evaluator(atv_test::NoOpForce{});
    sim().set_adaptive_timestep(speed);
    sim().run(frame(), 0);
    EXPECT_DOUBLE_EQ(sim().timestep(), 1);
}

TEST_F(AdaptiveTimestep, SelectPreservesMotionOriginsOnLateMount)
{
    auto pair = atv_test::make_trivial_frame(2);
    pair.span(kAtom_type)[1] = 1;
    pair.span(kAtom_vx)[0] = 1;
    sim().set_evaluator(cpu::md::FixAddForce{1, 0, 0, 0});
    sim().set_adaptive_timestep(0.1);
    sim().run(pair, 1);
    const double start = sim().time();
    const double first = sim().timestep();
    sim().set_observer(cpu::md::FixMove{0, 0, 0.5, 1, 0.01});
    sim().set_observer(cpu::md::Deform{cpu::md::Deform::Mode::erate, 0.1, 0.01});
    sim().run(pair, 2);
    const double elapsed = sim().time() - start;
    EXPECT_LT(elapsed, 2 * first);
    EXPECT_NEAR(pair.box.length(0), 10 + elapsed, 1e-12);
    EXPECT_NEAR(pair.span(kAtom_z)[1], 0.5 * elapsed, 1e-7);
}

class ClockReader final : public cpu::Component, public cpu::TimestepConsumer
{
  public:
    [[nodiscard]] std::string name() const override { return "clock_reader"; }
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return true; }
    [[nodiscard]] bool timestep_in_femtoseconds() const override { return true; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    void set_timestep(double dt) override
    {
        if (std::abs(dt - 5.0) < 1e-12)
            ++updates_;
    }
    [[nodiscard]] int updates() const { return updates_; }

  private:
    int updates_ = 0;
};

TEST_F(AdaptiveTimestep, SelectPublishesChangedIntervalOnceInFemtoseconds)
{
    ClockReader reader;
    sim().set_units("metal");
    sim().set_evaluator(atv_test::NoOpForce{});
    sim().on(md::Phase::initial_integrate).add_ref(reader);
    sim().on(md::Phase::final_integrate).add_ref(reader);
    sim().set_adaptive_timestep(0.1, 1, {}, 0.005);
    sim().run(frame(), 1);
    EXPECT_EQ(reader.updates(), 1);
    EXPECT_DOUBLE_EQ(sim().time(), 0.005);
}
} // namespace
