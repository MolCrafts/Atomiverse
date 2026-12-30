#include "atomiverse/cpu/potentials/angle_cross.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;

struct AngleCross : testing::Test
{
    cpu::Frame frame{3};
    cpu::Context context;
    // u=(-1,0,0), v=(0,2,0), p=1/2, q=1, d=0. Hence E=1,
    // dE/dr=2, dE/ds=1 and dE/dtheta=2.5.
    cpu::AngleCross angle{{2}, {-1}, {3}, {0.5}, {1}, {std::numbers::pi / 2}};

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

TEST_F(AngleCross, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleCross({}, {}, {}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCross({1}, {2}, {3}, {1, 2}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCross({1}, {NAN}, {3}, {1}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCross({1}, {2}, {3}, {1}, {1}, {INFINITY}), std::invalid_argument);
}

TEST_F(AngleCross, DeclareGhostsCoversBondedEndpoints)
{
    GhostContract expected;
    expected.declare(base_fields::kEngine);
    GhostContract actual;
    actual.declare(angle.declare_ghosts());
    EXPECT_EQ(actual, expected);
}

TEST_F(AngleCross, LaunchAccumulatesOnlyEnergy)
{
    frame.meta.get(kEnergy) = 3;
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 4);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCross, LaunchProjectsForcesWithoutStress)
{
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 2.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], -1.25);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[2], -1);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCross, LaunchTalliesStressWithoutForces)
{
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], -2);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[1], -2);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], -2.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
}

TEST_F(AngleCross, LaunchSumsSharedAtomsAcrossMixedTypesAndTail)
{
    for (int m = 1; m < 17; ++m)
        frame.add_angle(0, 1, 2, m % 2);
    // Type 1 has p=-1, q=1/2, d=0, E=1.5 and angular derivative -3.
    cpu::AngleCross mixed({2, -3}, {-1, 2}, {3, -2}, {0.5, 2}, {1, 1.5}, {std::numbers::pi / 2, std::numbers::pi / 2});
    mixed.build({context, frame});
    mixed.launch({context, frame, 0, 0, true, true});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 21, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 6, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], -1.5, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[2], -33, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[1], 34.5, 1e-12);
    EXPECT_NEAR(frame.meta.get(kStress)[3], 1.5, 1e-12);
}

TEST_F(AngleCross, LaunchKeepsRadialForcesOnStraightLegs)
{
    // At theta = pi the radial derivatives gain -pi/2 and 3pi/2.
    frame.span(kAtom_x)[2] = 2;
    frame.span(kAtom_y)[2] = 0;
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2 - std::numbers::pi / 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], -1 - 3 * std::numbers::pi / 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
}

TEST_F(AngleCross, LaunchKeepsBendWhenCosineRoundsToMinusOne)
{
    // The transverse projection is (dE/dtheta) * v_y / (0.001 r s).
    frame.span(kAtom_x)[2] = 2;
    frame.span(kAtom_y)[2] = 1e-10;
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 1.25e-7, 1e-15);
}

TEST_F(AngleCross, LaunchRejectsOutOfRangeRawTypes)
{
    for (int type : {-1, 1})
    {
        frame.span(kAtom_angle_type)(1, 0) = type;
        angle.build({context, frame});
        EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
        angle.destroy({context, frame});
    }
}

TEST_F(AngleCross, LaunchRejectsZeroMinimumImageLeg)
{
    frame.span(kAtom_x)[0] = 10;
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
}
} // namespace
