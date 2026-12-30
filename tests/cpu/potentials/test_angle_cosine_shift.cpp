#include "atomiverse/cpu/potentials/angle_cosine_shift.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;

using Bend = cpu::AngleCosineShift;

struct AngleCosineShift : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context context;

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        // Two right angles with shared middle leg and a wrapped first atom.
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_x)[i] = i == 0 || i == 3 ? 9 : 0;
            frame.span(kAtom_y)[i] = i >= 2 ? 2 : 0;
            frame.span(kAtom_z)[i] = 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 4);
        frame.add_angle(0, 1, 2, 0);
        frame.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleCosineShift, LaunchAccumulatesSparseDeltaTypesWithoutForces)
{
    frame.add_angle(1, 2, 3, 2);
    // E = 2(1 - sin 0) + 3(1 - sin(pi/6)). The xy virials have opposite signs.
    Bend angle({2, 99, 3}, {0, 1, std::numbers::pi / 6}, Bend::Convention::delta);
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, true});
    EXPECT_NEAR(frame.meta.get(kEnergy), 3.5, 1e-14);
    EXPECT_NEAR(frame.meta.get(kStress)[3], -2 + 3 * std::sqrt(3.) / 2, 1e-14);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], 0);
}

TEST_F(AngleCosineShift, LaunchSumsSharedEndpointsAcrossMixedTypes)
{
    // At a right angle each delta term contributes K(1-sin theta0)
    // and a transverse force K cos theta0 on the wrapped left endpoint.
    for (int m = 1; m < 17; ++m)
        frame.add_angle(0, 1, 2, m % 2);
    Bend angle({2, 3}, {0, std::numbers::pi / 6}, Bend::Convention::delta);
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    const double transverse = 18 + 12 * std::numbers::sqrt3;
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 30., 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], transverse, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[1], -transverse, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[2], -0.5 * transverse, 1e-12);
    EXPECT_NEAR(frame.meta.get(kStress)[3], -transverse, 1e-12);
}

TEST_F(AngleCosineShift, LaunchRetainsOffsetWithoutGradients)
{
    Bend shift({4}, {std::numbers::pi / 6});
    Bend delta({2}, {std::numbers::pi / 6}, Bend::Convention::delta);
    shift.build({context, frame});
    delta.build({context, frame});
    shift.launch({context, frame, 0, 0, false, false});
    const double well = frame.meta.get(kEnergyAngle);
    EXPECT_NEAR(well, -3, 1e-14);
    frame.meta.get(kEnergyAngle) = 0;
    delta.launch({context, frame, 0, 0, false, false});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle) - well, 4, 1e-14);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCosineShift, LaunchReversesTorqueAcrossReference)
{
    // At pi/2 the endpoint torque around z is -K cos(theta0).
    for (double sign : {-1., 1.})
    {
        Bend angle({4}, {std::numbers::pi / 2 + sign * std::numbers::pi / 6});
        angle.build({context, frame});
        frame.span(kAtom_fy)[0] = 0;
        angle.launch({context, frame, 0, 0, true, false});
        EXPECT_NEAR(-frame.span(kAtom_fy)[0], sign, 1e-14);
    }
}

TEST_F(AngleCosineShift, LaunchRejectsMissingCoefficient)
{
    frame.span(kAtom_angle_type)(1, 0) = 1;
    Bend angle({2}, {0});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
}

TEST_F(AngleCosineShift, LaunchRejectsCollapsedLeg)
{
    frame.span(kAtom_x)[0] = 10;
    Bend angle({2}, {0});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
}

TEST_F(AngleCosineShift, LaunchKeepsTransverseForceWhenCosineRoundsToMinusOne)
{
    // u=(-1,0,0), v=(1,1e-10,0). At theta0=pi/2, g=-1/0.001 to roundoff.
    frame.span(kAtom_x)[2] = 1;
    frame.span(kAtom_y)[2] = 1e-10;
    Bend angle({2}, {std::numbers::pi / 2});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 1e-7, 1e-15);
}

TEST_F(AngleCosineShift, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(Bend({}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(Bend({NAN}, {0}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {INFINITY}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {0}, static_cast<Bend::Convention>(2)), std::invalid_argument);
}

TEST_F(AngleCosineShift, LaunchMatchesPeriodicShift)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, periodic cube 10, pair_style zero 3.5,
    // cosine/shift 5 107, angle 1 2 3, run 0, thermo_modify norm no, eangle and f.
    const double xyz[3][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {0.125, 1, 9.875}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    cpu::AngleCosineShift angle({5}, {107 * std::numbers::pi / 180});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), -4.757591082633388, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -0.01916935922842103, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[1], 0.7997882655857889, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fz)[2], -0.4531423528718418, 1e-12);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}
} // namespace
