#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/angle_fourier_simple.h"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
struct AngleFourierSimple : testing::Test
{
    cpu::Frame f{3};
    cpu::Context ctx;
    void SetUp() override
    {
        f.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_x)[i] = i == 0 ? 1 : 0;
            f.span(kAtom_y)[i] = i == 2 ? 1 : 0;
            f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.rebuild_tag_index(0, 3);
        f.add_angle(0, 1, 2, 0);
        f.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleFourierSimple, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleFourierSimple({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({NAN}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {INFINITY}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourierSimple({1}, {1}, {-INFINITY}), std::invalid_argument);
}

TEST_F(AngleFourierSimple, LaunchThirdHarmonicIsStationaryAtSixtyDegrees)
{
    // Unit vectors along (1,1,0) and (0,1,1) give x=1/2 and T'_3=12x²-3=0.
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_z)[2] = 1;
    cpu::AngleFourierSimple angle({2}, {0.5}, {-3});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 1);
    EXPECT_NEAR(f.span(kAtom_fz)[0], 0, 1e-14);
    EXPECT_NEAR(f.meta.get(kStress)[4], 0, 1e-14);
}

TEST_F(AngleFourierSimple, LaunchVirialOnlyDifferentiatesSignedFirstMode)
{
    cpu::AngleFourierSimple angle({-2}, {3}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 6);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleFourierSimple, LaunchZeroOrderKeepsTheOffset)
{
    cpu::AngleFourierSimple angle({2}, {-3}, {0});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), -4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleFourierSimple, LaunchCollinearModesHaveZeroForce)
{
    f.span(kAtom_y)[2] = 0;
    f.span(kAtom_x)[2] = -2;
    cpu::AngleFourierSimple angle({2, 2, 2, 0}, {1, 1, 0, 1}, {2, 3, 0.5, 0.5});
    angle.build({ctx, f});
    for (int type = 0; type < 4; ++type)
    {
        f.span(kAtom_angle_type)(1, 0) = type;
        f.clear_tag_index();
        f.rebuild_tag_index(0, 3);
        f.meta.get(kEnergy) = 0;
        angle.launch({ctx, f, type, 0, true, true});
        constexpr double expected[] = {4, 0, 2, 0};
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), expected[type]);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], 0);
    }
}

TEST_F(AngleFourierSimple, LaunchFractionalModeDistinguishesEndpointsAndRequests)
{
    f.span(kAtom_x)[2] = 2;
    f.span(kAtom_y)[2] = 0;
    cpu::AngleFourierSimple angle({2}, {-1}, {0.5});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    f.span(kAtom_x)[2] = -2;
    angle.launch({ctx, f, 1, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 2);
    EXPECT_THROW(angle.launch({ctx, f, 2, 0, true, false}), std::runtime_error);
    EXPECT_THROW(angle.launch({ctx, f, 3, 0, false, true}), std::runtime_error);

    // sqrt(2) * sqrt(8) can exceed 4 even for exactly opposite legs.
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_y)[2] = -2;
    EXPECT_THROW(angle.launch({ctx, f, 4, 0, true, true}), std::runtime_error);
}

TEST_F(AngleFourierSimple, LaunchFractionalModeResolvesOneUlpFromStraight)
{
    f.span(kAtom_x)[0] = 1.1;
    f.span(kAtom_y)[0] = 1.3;
    f.span(kAtom_x)[2] = -1.1;
    f.span(kAtom_y)[2] = -1.3;
    cpu::AngleFourierSimple angle({1}, {1}, {0.5});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1);
    EXPECT_THROW(angle.launch({ctx, f, 1, 0, true, false}), std::runtime_error);
    EXPECT_THROW(angle.launch({ctx, f, 2, 0, false, true}), std::runtime_error);

    // For a normal along +z, fi = (uy, -ux, 0)/(2 |u|²) at the limit.
    f.span(kAtom_y)[2] = std::nextafter(f.span(kAtom_y)[2], StorageReal{0});
    angle.launch({ctx, f, 3, 0, true, true});
    EXPECT_NEAR(f.span(kAtom_fx)[0], 1.3 / 5.8, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fy)[0], -1.1 / 5.8, 1e-14);
}

TEST_F(AngleFourierSimple, LaunchFractionalModeResolvesNearlyOppositeLegs)
{
    // At θ = π - atan(δ), E = 1 + sin(atan(δ)/2) and -dE/dθ = cos(atan(δ)/2)/2.
    // Here 1 + δ² rounds to 1, so the transverse force magnitude rounds to 1/2.
    constexpr double delta = 0x1p-30;
    f.span(kAtom_x)[2] = -1;
    f.span(kAtom_y)[2] = delta;
    cpu::AngleFourierSimple angle({1}, {1}, {0.5});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1 + delta / 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], delta / 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[1], -delta / 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);

    angle.launch({ctx, f, 1, 0, true, false});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], -0.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[1], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -delta / 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], -0.5);
}

TEST_F(AngleFourierSimple, LaunchRejectsUnknownType)
{
    f.span(kAtom_angle_type)(1, 0) = 1;
    cpu::AngleFourierSimple angle({1}, {1}, {1});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleFourierSimple, LaunchRejectsWrappedZeroLeg)
{
    f.span(kAtom_x)[0] = 10;
    cpu::AngleFourierSimple angle({1}, {1}, {1});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0, false, false}), std::runtime_error);
}
} // namespace
