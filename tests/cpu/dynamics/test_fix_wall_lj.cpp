#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "wall_lj_helpers.h"

using ATV::cpu::md::FixWallLJ126;
using ATV::cpu::md::FixWallLJ93;

TEST(FixWallLJ93, ConstructorRejectsInvalidParameters) { atv_test::invalid_wall<FixWallLJ93>(); }
TEST(FixWallLJ126, ConstructorRejectsInvalidParameters) { atv_test::invalid_wall<FixWallLJ126>(); }

// epsilon = 1/2, sigma = 2. Supply the unshifted coefficients independently.
TEST(FixWallLJ93, LaunchAddsRequestedOwnedContributions) { atv_test::wall_faces<FixWallLJ93>(9, 3, 512. / 15, 4); }
TEST(FixWallLJ126, LaunchAddsRequestedOwnedContributions) { atv_test::wall_faces<FixWallLJ126>(12, 6, 8192, 128); }
TEST(FixWallLJ93, LaunchRejectsSlabBeforeWriting) { atv_test::rejected_slab<FixWallLJ93>(); }
TEST(FixWallLJ126, LaunchRejectsSlabBeforeWriting) { atv_test::rejected_slab<FixWallLJ126>(); }

TEST(FixWallLJ93, ConstructorRejectsInvalidRamp)
{
    constexpr double limit = std::numeric_limits<double>::max();
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, std::numeric_limits<double>::infinity(), 0, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, -limit, 1, 1, 3, limit, 0, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, 1, -1, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, 1, 2, 2), std::invalid_argument);
    EXPECT_THROW(FixWallLJ93(0, -1, 0, 1, 1, 3, 1, 2, 1), std::invalid_argument);
}

TEST(FixWallLJ93, RampReportsPrescribedMotion)
{
    const FixWallLJ93 fixed(0, -1, 2, 1, 1, 3);
    EXPECT_FALSE(fixed.ramp().has_value());
    const FixWallLJ93 moving(0, -1, 2, 1, 1, 3, 2.5, 1, 4);
    const auto& ramp = moving.ramp();
    ASSERT_TRUE(ramp.has_value());
    EXPECT_DOUBLE_EQ(ramp->stop, 2.5);
    EXPECT_EQ(ramp->first, 1);
    EXPECT_EQ(ramp->last, 4);
}

TEST(FixWallLJ93, LaunchSamplesRampAtDriftedCoordinates)
{
    using namespace ATV;
    cpu::Context ctx;
    constexpr BigInt last = std::numeric_limits<BigInt>::max();
    constexpr BigInt first = last - 2;
    for (int side : {-1, 1})
    {
        FixWallLJ93 wall(1, side, 4, 1, 1, 3, 4 - 2 * side, first, last);
        const auto check = [&](BigInt step, bool setup, double gap) {
            cpu::Frame frame(1);
            frame.span(kAtom_y)[0] = 4 - 3 * side;
            frame.span(kAtom_fy)[0] = 0;
            frame.meta.get(kEnergy) = 0;
            frame.meta.get(kStress)[1] = 0;
            ctx.exec.initializing_forces = setup;
            wall.launch({ctx, frame, slot_of(md::Phase::post_force), step});
            // Integrated LJ half-space with unit parameters, shifted at d=3.
            const auto raw = [](double d) { return 2 / (15 * std::pow(d, 9)) - 1 / std::pow(d, 3); };
            const double g = gap < 3 ? 1.2 / std::pow(gap, 10) - 3 / std::pow(gap, 4) : 0;
            EXPECT_NEAR(frame.meta.get(kEnergy), raw(gap) - raw(3), 1e-12);
            EXPECT_NEAR(frame.span(kAtom_fy)[0], -side * g, 1e-12);
            EXPECT_NEAR(frame.meta.get(kStress)[1], gap * g, 1e-12);
            EXPECT_NEAR(wall.last_reaction(), side * g, 1e-12);
        };
        check(0, false, 3);
        check(first, true, 3);
        check(first, false, 2);
        check(first + 1, true, 2);
        check(last - 1, false, 1);
        check(last, false, 1);
    }
}

TEST(FixWallLJ93, LaunchRejectsMovingContactBeforeWriting)
{
    using namespace ATV;
    cpu::Context ctx;
    cpu::Frame frame(2);
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_fx)[0] = 0;
    frame.meta.get(kEnergy) = 0;
    frame.meta.get(kStress)[0] = 0;
    FixWallLJ93 wall(0, -1, 0, 1, 1, 3, 1, 0, 1);
    wall.launch({ctx, frame, slot_of(evaluate::Phase::evaluate), 0});
    const double reaction = wall.last_reaction();
    const double energy = frame.meta.get(kEnergy);
    const double force = frame.span(kAtom_fx)[0];
    const double virial = frame.meta.get(kStress)[0];
    EXPECT_THROW(wall.launch({ctx, frame, slot_of(md::Phase::force), 0}), std::runtime_error);
    EXPECT_EQ(wall.last_reaction(), reaction);
    EXPECT_EQ(frame.meta.get(kEnergy), energy);
    EXPECT_EQ(frame.span(kAtom_fx)[0], force);
    EXPECT_EQ(frame.meta.get(kStress)[0], virial);
}

TEST(FixWallLJ93, LaunchHoldsExactStopAfterRamp)
{
    using namespace ATV;
    cpu::Context ctx;
    cpu::Frame frame(1);
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_fx)[0] = 0;
    frame.meta.get(kEnergy) = 0;
    // Adding the rounded displacement to this distant start would give zero instead of one.
    FixWallLJ93 wall(0, -1, -1e20, 1, 1, 3, 1, 0, 1);
    wall.launch({ctx, frame, slot_of(md::Phase::post_force), 5, true, false});
    // At unit gap the integrated half-space gives 9(2/15) - 3.
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -1.8, 1e-12);
}
