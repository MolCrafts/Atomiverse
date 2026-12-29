#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/angle_mm3.h"

#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{
using namespace ATV;

struct AngleMM3 : testing::Test
{
    cpu::Frame frame{3};
    cpu::Context ctx;
    cpu::AngleMM3 angle{{0, 0, 4.125}, {0, 0, 107.5 * std::numbers::pi / 180}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(20);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_x)[i] = i == 0 ? 1 : 0;
            frame.span(kAtom_y)[i] = 0;
            frame.span(kAtom_z)[i] = 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        frame.span(kAtom_x)[2] = 19;
        frame.rebuild_tag_index(0, 3);
        frame.add_angle(1, 2, 3, 2);
        frame.meta.get(kStress).fill(0);
        angle.build({ctx, frame});
    }
};

TEST_F(AngleMM3, KPreservesRawTypeOrder)
{
    static_assert(std::is_same_v<decltype(angle.K()), const std::vector<double>&>);
    EXPECT_EQ(angle.K(), (std::vector<double>{0, 0, 4.125}));
}

TEST_F(AngleMM3, Theta0PreservesRawTypeOrder)
{
    static_assert(std::is_same_v<decltype(angle.theta0()), const std::vector<double>&>);
    EXPECT_EQ(angle.theta0(), (std::vector<double>{0, 0, 107.5 * std::numbers::pi / 180}));
}

TEST_F(AngleMM3, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::AngleMM3({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMM3({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMM3({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleMM3({1}, {INFINITY}), std::invalid_argument);
}

TEST_F(AngleMM3, LaunchHonorsForceAndVirialRequestsBelowSineFloor)
{
    // LAMMPS 22 Jul 2025 Update 4, metal, angle_style mm3, K=4.125,
    // theta0=107.5 degrees, legs (1,0,0) and (-1,2^-12,0). run 0,
    // eangle, gather_atoms f and pressure NULL angle * volume / nktv2p.
    frame.span(kAtom_y)[2] = 0.000244140625;
    for (bool force : {false, true})
    {
        for (bool virial : {false, true})
        {
            frame.meta.get(kEnergy) = frame.meta.get(kEnergyAngle) = 0;
            frame.meta.get(kStress).fill(0);
            frame.span(kAtom_fy)[0] = 0;
            angle.launch({ctx, frame, 0, 0, force, virial});
            EXPECT_NEAR(frame.meta.get(kEnergy), 4.094548069612178, 4e-8);
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), frame.meta.get(kEnergy));
            const double fy = force ? 3.1404326545500316 : 0;
            const double xy = virial ? 1.8718436178843947e-7 : 0;
            EXPECT_NEAR(frame.span(kAtom_fy)[0], fy, force ? 3e-8 : 0);
            EXPECT_NEAR(frame.meta.get(kStress)[3], xy, virial ? 1.8e-15 : 0);
        }
    }
}

TEST_F(AngleMM3, LaunchCollinearLegsHaveZeroTransverseProjection)
{
    // Both projections c*u/A - v/R and c*v/B - u/R vanish for parallel or antiparallel legs.
    for (int x : {19, 2})
    {
        frame.span(kAtom_x)[2] = x;
        angle.launch({ctx, frame, 0, 0, true, true});
        EXPECT_GT(frame.meta.get(kEnergyAngle), 0);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (int i = 0; i < 3; ++i)
                EXPECT_EQ(frame.span(key)[i], 0);
        }
        for (double w : frame.meta.get(kStress))
            EXPECT_EQ(w, 0);
    }
}

TEST_F(AngleMM3, LaunchRejectsUnknownType)
{
    frame.span(kAtom_angle_type)(1, 0) = 3;
    EXPECT_THROW(angle.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(AngleMM3, LaunchRejectsUnresolvedTag)
{
    frame.span(kAtom_angle_atom)(1, 0) = 42;
    EXPECT_THROW(angle.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(AngleMM3, LaunchRejectsCoincidenceAfterWrapping)
{
    frame.span(kAtom_x)[0] = 20;
    EXPECT_THROW(angle.launch({ctx, frame, 0, 0, false, false}), std::runtime_error);
    frame.span(kAtom_x)[0] = 1;
    frame.span(kAtom_x)[2] = 0;
    EXPECT_THROW(angle.launch({ctx, frame, 0, 0, true, true}), std::runtime_error);
}
} // namespace
