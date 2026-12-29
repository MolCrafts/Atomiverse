/// @file tests/cpu/dynamics/test_deform_wiggle.cpp
/// @brief Single cell updates and exchange jumps from the sinusoidal law.
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/deform_wiggle.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cmath>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
using cpu::md::DeformWiggle;
using Remap = DeformWiggle::Remap;
constexpr int kEnd = slot_of(md::Phase::end_of_step);
constexpr int kExchange = slot_of(md::Phase::pre_exchange);

TEST(DeformWiggle, ConstructorPreservesWaveParameters)
{
    const DeformWiggle drive{5, -0.25, 4, Remap::velocity, 7};
    EXPECT_EQ(drive.axis(), 5);
    EXPECT_DOUBLE_EQ(drive.amplitude(), -0.25);
    EXPECT_DOUBLE_EQ(drive.period(), 4);
    EXPECT_EQ(drive.remap(), Remap::velocity);
    EXPECT_EQ(drive.elapsed_steps(), 7);
}

TEST(DeformWiggle, ConstructorRejectsInvalidWave)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(DeformWiggle(-1, 1, 4), std::invalid_argument);
    EXPECT_THROW(DeformWiggle(6, 1, 4), std::invalid_argument);
    EXPECT_THROW(DeformWiggle(0, inf, 4), std::invalid_argument);
    EXPECT_THROW(DeformWiggle(0, 1, 0), std::invalid_argument);
    EXPECT_THROW(DeformWiggle(0, 1, inf), std::invalid_argument);
    EXPECT_THROW(DeformWiggle(0, 1e308, 1), std::invalid_argument);
    EXPECT_THROW(DeformWiggle(0, 1, 4, Remap::velocity, -1), std::invalid_argument);
}

TEST(DeformWiggle, SetTimestepRejectsInvalidClock)
{
    DeformWiggle drive{0, 1, 4};
    EXPECT_THROW(drive.set_timestep(0), std::invalid_argument);
    EXPECT_THROW(drive.set_timestep(std::nan("")), std::invalid_argument);
}

TEST(DeformWiggle, BuildRejectsDegenerateOrAmbiguousCycles)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    DeformWiggle stretch{0, -10, 4};
    EXPECT_THROW(stretch.build({ctx, f}), std::invalid_argument);
    stretch.set_timestep(1);
    EXPECT_THROW(stretch.build({ctx, f}), std::invalid_argument);
    DeformWiggle shear{3, 4, 2};
    shear.set_timestep(1);
    EXPECT_THROW(shear.build({ctx, f}), std::invalid_argument);
    auto h = f.box.cell();
    h(0, 1) = 4.5;
    f.box.set_cell(h);
    DeformWiggle squeeze{0, 2, 4};
    squeeze.set_timestep(1);
    EXPECT_THROW(squeeze.build({ctx, f}), std::invalid_argument);
    DeformWiggle tilt{5, 1, 4};
    tilt.set_timestep(1);
    EXPECT_THROW(tilt.build({ctx, f}), std::invalid_argument);
    f.box = cpu::Box(cpu::Box::cubic(10).cell(), {true, false, true});
    EXPECT_THROW(tilt.build({ctx, f}), std::invalid_argument);
}

TEST(DeformWiggle, LaunchRemapsOneEntryAtBothExtrema)
{
    // r = H (1/4, 1/2, 3/4), so adding ±2 to H_ij moves r_i by ±2 s_j.
    constexpr int row[] = {0, 1, 2, 1, 0, 0};
    constexpr int col[] = {0, 1, 2, 2, 2, 1};
    cpu::Context ctx;
    for (int axis = 0; axis < 6; ++axis)
    {
        for (int sign : {-1, 1})
        {
            cpu::Frame f(1);
            auto h = cpu::Box::cubic(12).cell();
            h(0, 1) = 2;
            h(0, 2) = 1;
            h(1, 2) = 1;
            f.box.set_cell(h);
            f.span(kAtom_x)[0] = 4.75;
            f.span(kAtom_y)[0] = 6.75;
            f.span(kAtom_z)[0] = 9;
            DeformWiggle drive{axis, 2, 4};
            drive.set_timestep(1);
            drive.build({ctx, f});
            drive.launch({ctx, f, kEnd, sign > 0 ? 0 : 2});
            h(row[axis], col[axis]) += 2 * sign;
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                    EXPECT_DOUBLE_EQ(f.box.cell()(i, j), h(i, j));
            }
            const auto xyz = f.box.to_fractional({f.span(kAtom_x)[0], f.span(kAtom_y)[0], f.span(kAtom_z)[0]});
            for (int i = 0; i < 3; ++i)
                EXPECT_NEAR(xyz[i], 0.25 * (i + 1), 1e-14);
        }
    }
}

TEST(DeformWiggle, LaunchUsesLastRateOncePerSignedCrossing)
{
    // At half and full periods H_xy has returned to zero and u = ±π.
    cpu::Context ctx;
    for (int sign : {-1, 1})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(10);
        DeformWiggle drive{5, 2, 4, Remap::velocity};
        drive.set_timestep(1);
        drive.build({ctx, f});
        drive.launch({ctx, f, kEnd, sign > 0 ? 3 : 1});
        f.span(kAtom_y)[0] = 11;
        f.span(kAtom_y)[1] = -1;
        for (int a = 0; a < 2; ++a)
        {
            f.span(kAtom_x)[a] = 2;
            f.span(kAtom_z)[a] = 3;
            f.span(kAtom_vx)[a] = 0;
        }
        drive.launch({ctx, f, kExchange, 4});
        drive.launch({ctx, f, kExchange, 4});
        for (int a = 0; a < 2; ++a)
        {
            const int jump = 1 - 2 * a;
            EXPECT_EQ(f.span(kAtom_image)(a, 1), jump);
            EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[a], static_cast<StorageReal>(-sign * jump * std::numbers::pi));
        }
    }
}

TEST(DeformWiggle, LaunchRecoversReferenceFromRestart)
{
    // At t=T/4 the y length is 12. At T/2 it is 10, with boxlo higher by 1.
    cpu::Context ctx;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_y)[0] = 5;
    DeformWiggle drive{1, 2, 4, Remap::velocity, 1};
    drive.set_timestep(1);
    drive.build({ctx, f});
    drive.launch({ctx, f, kEnd, 0});
    EXPECT_DOUBLE_EQ(f.box.length(1), 10);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[0], 4);
}

TEST(DeformWiggle, LaunchRejectsOverflow)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    DeformWiggle drive{0, 1, 4, Remap::position, std::numeric_limits<BigInt>::max()};
    drive.set_timestep(1);
    drive.build({ctx, f});
    EXPECT_THROW(drive.launch({ctx, f, kEnd, 0}), std::overflow_error);
}
} // namespace
