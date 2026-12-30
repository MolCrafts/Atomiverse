#include "atomiverse/cpu/potentials/angle_cosine_periodic.h"
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using namespace ATV;
using Bend = cpu::AngleCosinePeriodic;

struct AngleCosinePeriodic : testing::Test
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

TEST_F(AngleCosinePeriodic, DeclareGhostsCoversResolvedEndpoints)
{
    const Bend angle({5}, {-1}, {3});
    GhostContract expected;
    expected.declare(base_fields::kEngine);
    GhostContract actual;
    actual.declare(angle.declare_ghosts());
    EXPECT_EQ(actual, expected);
}

TEST_F(AngleCosinePeriodic, LaunchMatchesWrappedSeventhHarmonic)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, periodic cube 10, zero 3.5, cosine/periodic 5 -1 7,
    // angle 1 2 3, thermo_modify norm no, run 0: eangle, gather_atoms f, vol * pressure NULL angle.
    const double xyz[3][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {0.125, 1, 9.875}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    Bend angle({5}, {-1}, {7});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 0.3791589350650016, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -0.013103274899862793, 1e-14);
    EXPECT_NEAR(frame.meta.get(kStress)[5], -0.2528750065744354, 1e-13);
}

TEST_F(AngleCosinePeriodic, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(Bend({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1, -1}, {1}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({NAN}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(Bend({INFINITY}, {-1}, {1}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {0}, {3}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {-2}, {3}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {-1}), std::invalid_argument);
}

TEST_F(AngleCosinePeriodic, LaunchRejectsMissingCoefficient)
{
    frame.span(kAtom_angle_type)(1, 0) = 1;
    Bend angle({1}, {1}, {3});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
}

TEST_F(AngleCosinePeriodic, LaunchRejectsCollapsedPeriodicLeg)
{
    frame.span(kAtom_x)[0] = 10;
    Bend angle({1}, {1}, {3});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
}

TEST_F(AngleCosinePeriodic, LaunchAccumulatesMixedOrdersAcrossSharedTriples)
{
    // At c = 0 both energies are 2. T1' = 1 and T3' = -3 give g = 2 and 6.
    // The wrapped legs (-1,0,0) and (0,2,0) give Fi_y = -g and Fk_x = g/2.
    for (int m = 1; m < 17; ++m)
        frame.add_angle(0, 1, 2, m % 2);
    Bend angle({1, 9}, {1, -1}, {1, 3});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    EXPECT_EQ(frame.meta.get(kEnergyAngle), 34);
    EXPECT_EQ(frame.span(kAtom_fy)[0], -66);
    EXPECT_EQ(frame.span(kAtom_fy)[1], 66);
    EXPECT_EQ(frame.span(kAtom_fx)[1], -33);
    EXPECT_EQ(frame.span(kAtom_fx)[2], 33);
    EXPECT_EQ(frame.meta.get(kStress)[3], 66);
}

TEST_F(AngleCosinePeriodic, LaunchEnergyOnlyPreservesForcesAndStress)
{
    // T2(0) = -1, so E = C for positive sign.
    Bend angle({5}, {1}, {2});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, false});
    EXPECT_EQ(frame.meta.get(kEnergy), 5);
    EXPECT_EQ(frame.meta.get(kEnergyAngle), 5);
    EXPECT_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCosinePeriodic, LaunchVirialOnlyPreservesForces)
{
    // At c = 0, Wxy = dE/dc = -6 for C = 9, B = +1, n = 3.
    Bend angle({9}, {1}, {3});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, true});
    EXPECT_EQ(frame.meta.get(kStress)[3], -6);
    EXPECT_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_EQ(frame.span(kAtom_fx)[2], 0);
}

TEST_F(AngleCosinePeriodic, LaunchKeepsTransverseGradientAtRoundedLinearAngle)
{
    // At c rounding to -1, dE/dc = 2 C B. Only the cross product resolves the bend.
    frame.span(kAtom_x)[2] = 1;
    frame.span(kAtom_y)[2] = 1e-10;
    Bend angle({5}, {1}, {7});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.span(kAtom_fy)[0], -1e-9, 1e-17);
}

TEST_F(AngleCosinePeriodic, LaunchFoldedOddOrderHasZeroGradientInCartesianCoordinates)
{
    frame.span(kAtom_x)[2] = 8;
    frame.span(kAtom_y)[2] = 0;
    Bend angle({9}, {1}, {3});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    EXPECT_EQ(frame.meta.get(kEnergyAngle), 4);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_EQ(frame.span(kAtom_fx)[2], 0);
    EXPECT_EQ(frame.meta.get(kStress)[0], 0);
}
} // namespace
