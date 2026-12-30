#include "atomiverse/cpu/potentials/angle_cosine_squared_restricted.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;
using Bend = cpu::AngleCosineSquaredRestricted;

struct AngleCosineSquaredRestricted : testing::Test
{
    cpu::Frame frame{3};
    cpu::Context context;

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_x)[i] = i == 0 ? 9 : 0;
            frame.span(kAtom_y)[i] = i == 2 ? 2 : 0;
            frame.span(kAtom_z)[i] = 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 3);
        frame.add_angle(0, 1, 2, 0);
        frame.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleCosineSquaredRestricted, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(Bend({}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(Bend({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(Bend({2}, {INFINITY}), std::invalid_argument);
}

TEST_F(AngleCosineSquaredRestricted, LaunchRejectsMissingType)
{
    frame.span(kAtom_angle_type)(1, 0) = 2;
    Bend angle({2}, {0});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
}

TEST_F(AngleCosineSquaredRestricted, LaunchSumsMixedTypesWithSharedAtoms)
{
    // Full batches plus a tail. At a right angle E=K p² and dE/dc=-2 K p,
    // where p=cos(theta0). The wrapped legs are -x and 2y.
    for (int m = 1; m < 17; ++m)
        frame.add_angle(0, 1, 2, 2 * (m % 2));
    Bend angle({2, 99, 3}, {0, 1, std::numbers::pi / 3});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 24., 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 60., 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[2], -30., 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[1], 30., 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[1], -60., 1e-12);
    EXPECT_NEAR(frame.meta.get(kStress)[3], -60., 1e-12);
}

TEST_F(AngleCosineSquaredRestricted, LaunchEvaluatesEnergyOnly)
{
    // v = (-1, 2, 0) gives c² = 1/5. For p=0 the ratio is 1/4.
    frame.span(kAtom_x)[2] = 9;
    Bend angle({4}, {std::numbers::pi / 2});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, false});
    EXPECT_NEAR(frame.meta.get(kEnergy), 1., 1e-14);
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 1., 1e-14);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCosineSquaredRestricted, LaunchEvaluatesStressWithoutForces)
{
    // At c=0, p=1 and K=2 the xy virial is -2 K.
    Bend angle({2}, {0});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], -4);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], 0);
}

TEST_F(AngleCosineSquaredRestricted, LaunchEvaluatesForcesWithoutStress)
{
    // At c=0, p=1 the first force is +2 K along y.
    Bend angle({2}, {0});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 4);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCosineSquaredRestricted, LaunchRejectsSingularBatchesWithoutGradients)
{
    // sqrt(2)*sqrt(8) rounds above four, so |c| alone misses both parallel cases.
    for (int m = 1; m < 16; ++m)
        frame.add_angle(0, 1, 2, 0);
    Bend angle({2}, {1});
    angle.build({context, frame});
    frame.span(kAtom_y)[0] = 1;
    for (int scale : {-2, 0, 2})
    {
        frame.span(kAtom_x)[2] = -scale;
        frame.span(kAtom_y)[2] = scale;
        EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
    }
}

TEST_F(AngleCosineSquaredRestricted, LaunchRejectsUnrepresentableDenominator)
{
    frame.span(kAtom_x)[2] = 1;
    frame.span(kAtom_y)[2] = 1e-10;
    Bend angle({2}, {1});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
}
} // namespace
