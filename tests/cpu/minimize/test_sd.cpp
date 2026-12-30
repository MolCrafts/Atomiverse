#include "atomiverse/cpu/minimize/sd.h"
#include "optimizer_test_helpers.h"

#include <numbers>

using namespace ATV;
using cpu::minimizer::SteepestDescent;
using minimizer::Phase;

TEST(SteepestDescent, ConstructorRejectsInvalidStepAndBound)
{
    for (double v : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(SteepestDescent{v}, std::invalid_argument);
        EXPECT_THROW(SteepestDescent(1, v), std::invalid_argument);
    }
}

TEST(SteepestDescent, BuildValidatesMobileMassAndMask)
{
    SteepestDescent sd(1);
    cpu::Frame f(1);
    cpu::Context ctx;
    for (double v : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_mass)[0] = v;
        EXPECT_THROW(sd.build({ctx, f}), std::invalid_argument);
    }
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    EXPECT_NO_THROW(sd.build({ctx, f}));
    f.span(minimizer::kAtomFixed)[0] = 2;
    EXPECT_THROW(sd.build({ctx, f}), std::invalid_argument);
}

TEST(SteepestDescent, LaunchRejectsNonfiniteForces)
{
    SteepestDescent sd(1);
    atv_test::minimize::expect_nonfinite_force_rejected(sd);
}

TEST(SteepestDescent, LaunchFirstMeasurementHasNoEnergyDifference)
{
    SteepestDescent sd(1);
    atv_test::minimize::expect_first_measurement_has_no_energy_difference(sd);
}

TEST(SteepestDescent, LaunchUsesConvertedAccelerationWithoutHistory)
{
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    SteepestDescent sd(0.25 / ctx.units.velocity_impulse.scale());
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 2;
    f.span(kAtom_x)[0] = f.span(kAtom_x)[1] = 6;
    f.span(kAtom_y)[0] = 5.5;
    f.span(kAtom_z)[0] = 6;
    f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = -1;
    f.span(kAtom_fy)[0] = -1;
    f.span(kAtom_fz)[0] = -3;
    f.span(kAtom_vx)[0] = 7;
    sd.build({ctx, f});
    sd.launch({ctx, f, slot_of(Phase::search_direction), 0});
    EXPECT_EQ(f.span(kAtom_x)[1], 5.875);
    EXPECT_EQ(f.span(kAtom_x)[0], 5.75);
    EXPECT_EQ(f.span(kAtom_y)[0], 5.25);
    EXPECT_EQ(f.span(kAtom_z)[0], 5.25);
    f.span(kAtom_fx)[0] = f.span(kAtom_fz)[0] = -0.75;
    f.span(kAtom_fy)[0] = -0.5;
    sd.launch({ctx, f, slot_of(Phase::search_direction), 1});
    EXPECT_EQ(f.span(kAtom_x)[0], 5.5625);
    EXPECT_EQ(f.span(kAtom_y)[0], 5.125);
    EXPECT_EQ(f.span(kAtom_z)[0], 5.0625);
    EXPECT_EQ(f.span(kAtom_vx)[0], 7);
}

TEST(SteepestDescent, LaunchPreservesDirectionWhenStepSquaredOverflows)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    cpu::Context ctx;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_fx)[0] = 3;
    f.span(kAtom_fy)[0] = 4;
    SteepestDescent sd(1e200, 1.25);
    sd.build({ctx, f});
    sd.launch({ctx, f, slot_of(Phase::search_direction), 0});
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 0.75);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[0], 1);
    EXPECT_EQ(f.span(kAtom_z)[0], 0);
}

TEST(SteepestDescent, LaunchClipsWhenStepNormExceedsDoubleRange)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    cpu::Context ctx;
    ctx.units = units::from_style("lj");
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = 3;
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = -1;
    SteepestDescent sd(1.3e308, 0.25);
    sd.build({ctx, f});
    sd.launch({ctx, f, slot_of(Phase::search_direction), 0});
    const double expected = 3 - 0.25 / std::numbers::sqrt2;
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], expected);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[0], expected);
    EXPECT_EQ(f.span(kAtom_z)[0], 0);
}

TEST(SteepestDescent, LaunchBoundsBeforeWrappingAndProjectsMetrics)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    cpu::Context ctx;
    ConvergenceMetrics m;
    ctx.loop.metrics = &m;
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    f.span(kAtom_mass)[1] = 1;
    f.span(kAtom_x)[0] = f.span(kAtom_x)[1] = 9.75;
    f.span(kAtom_image)(0, 0) = 3;
    f.span(kAtom_fx)[0] = 100;
    f.span(kAtom_fx)[1] = 3;
    f.span(kAtom_fy)[1] = -4;
    SteepestDescent sd(1, 1.25);
    for (int fixed : {0, 1})
    {
        f.span(minimizer::kAtomFixed)[1] = fixed;
        sd.build({ctx, f});
        sd.launch({ctx, f, slot_of(Phase::search_direction), 0});
        sd.launch({ctx, f, slot_of(Phase::convergence_check), 0});
        EXPECT_EQ(f.span(kAtom_x)[0], 9.75);
        EXPECT_EQ(f.span(kAtom_image)(0, 0), 3);
        EXPECT_EQ(f.span(kAtom_fx)[0], 100);
        EXPECT_EQ(f.span(kAtom_x)[1], 0.5);
        EXPECT_EQ(f.span(kAtom_y)[1], 9);
        EXPECT_EQ(f.span(kAtom_image)(1, 0), 1);
        EXPECT_EQ(f.span(kAtom_image)(1, 1), -1);
        EXPECT_EQ(m.max_force, fixed ? 0 : 5);
        EXPECT_DOUBLE_EQ(m.rms_force, fixed ? 0 : std::sqrt(25. / 3));
        EXPECT_FALSE(m.has_displacement);
        EXPECT_EQ(m.energy_change, 1e30);
    }
}

TEST(SteepestDescent, LaunchAcceptsUphillStepsAndReportsEnergyChange)
{
    cpu::Frame f(1);
    cpu::Context ctx;
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_x)[0] = 6;
    SteepestDescent sd(3);
    sd.build({ctx, f});
    for (double expected : {3., 9.})
    {
        f.span(kAtom_fx)[0] = 5 - f.span(kAtom_x)[0];
        sd.launch({ctx, f, slot_of(Phase::search_direction), 0});
        EXPECT_EQ(f.span(kAtom_x)[0], expected);
        f.span(kAtom_fx)[0] = 5 - expected;
        f.meta.get(kEnergy) = expected == 3 ? 2 : 8;
        sd.launch({ctx, f, slot_of(Phase::convergence_check), 0});
    }
    EXPECT_EQ(sd.metrics().energy, 8);
    EXPECT_EQ(sd.metrics().energy_change, 6);
}

TEST(SteepestDescent, LaunchClipsEachAtomAfterMassWeighting)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    cpu::Context ctx;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = i + 1;
        f.span(kAtom_fx)[i] = 3;
        f.span(kAtom_fy)[i] = 4;
    }
    SteepestDescent sd(1, 3.75);
    sd.build({ctx, f});
    sd.launch({ctx, f, slot_of(Phase::search_direction), 0});
    // Only the unit-mass atom exceeds the cap. The second moves 5/2.
    EXPECT_NEAR(f.span(kAtom_x)[0], 2.25, 1e-12);
    EXPECT_NEAR(f.span(kAtom_y)[0], 3, 1e-12);
    EXPECT_NEAR(f.span(kAtom_x)[1], 1.5, 1e-12);
    EXPECT_NEAR(f.span(kAtom_y)[1], 2, 1e-12);
}

TEST(SteepestDescent, LaunchProjectsBeforeClippingAndMeasuresOnlyFreeAxes)
{
    cpu::minimizer::SteepestDescent optimizer(1., 0.025);

    atv_test::minimize::expect_axis_step(optimizer, 0.025, false);
}

TEST(SteepestDescent, BuildRejectsZeroMassAndCoupledWrappingOnPartiallyMobileRows)
{
    cpu::Context ctx;
    cpu::Frame frame(1);
    atv_test::minimize::lock_y(frame);
    SteepestDescent sd(1);
    frame.span(kAtom_mass)[0] = 0;
    EXPECT_THROW(sd.build({ctx, frame}), std::invalid_argument);
    frame.span(kAtom_mass)[0] = 1;
    auto h = cpu::Box::cubic(10).cell();
    h(0, 1) = 1;
    frame.box.set_cell(h);
    EXPECT_THROW(sd.build({ctx, frame}), std::invalid_argument);
}

TEST(SteepestDescent, LaunchWrapsOnlyFreeComponents)
{
    cpu::Context ctx;
    ctx.units = units::from_style("lj");
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    atv_test::minimize::lock_y(frame);
    frame.span(kAtom_mass)[0] = 1;
    frame.block("atoms").mark_unset("image");
    frame.span(kAtom_y)[0] = 11;
    frame.span(kAtom_fx)[0] = -1;
    SteepestDescent sd(1);
    sd.build({ctx, frame});
    sd.launch({ctx, frame, slot_of(Phase::search_direction), 0});
    EXPECT_FALSE(frame.block("atoms").unset("image"));
    EXPECT_EQ(frame.span(kAtom_y)[0], 11);
    EXPECT_EQ(frame.span(kAtom_image)(0, 1), 0);
    EXPECT_EQ(frame.span(kAtom_x)[0], 9);
    EXPECT_EQ(frame.span(kAtom_image)(0, 0), -1);
}

TEST(SteepestDescent, LaunchRetainsInteriorImagesAndCountsAnExactFaceCrossing)
{
    cpu::Context ctx;
    ctx.units = units::from_style("lj");
    cpu::Frame frame(1);
    frame.box = cpu::Box::orthorhombic(8, 9, 10);
    atv_test::minimize::lock_y(frame);
    frame.span(kAtom_mass)[0] = 1;
    frame.span(kAtom_x)[0] = 6;
    frame.span(kAtom_y)[0] = 7;
    frame.span(kAtom_z)[0] = 9;
    frame.span(kAtom_fx)[0] = 1;
    frame.span(kAtom_image)(0, 0) = -2;
    SteepestDescent sd(1);
    sd.build({ctx, frame});
    sd.launch({ctx, frame, slot_of(Phase::search_direction), 0});
    EXPECT_EQ(frame.span(kAtom_x)[0], 7);
    EXPECT_EQ(frame.span(kAtom_y)[0], 7);
    EXPECT_EQ(frame.span(kAtom_image)(0, 0), -2);
    sd.launch({ctx, frame, slot_of(Phase::search_direction), 1});
    EXPECT_EQ(frame.span(kAtom_x)[0], 0);
    EXPECT_EQ(frame.span(kAtom_image)(0, 0), -1);
}
