#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_wall_reflect.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;
using cpu::md::FixWallReflect;

TEST(FixWallReflect, ConstructorRejectsInvalidFace) {
    EXPECT_THROW(FixWallReflect(-1, 1, 0), std::invalid_argument);
    EXPECT_THROW(FixWallReflect(3, 1, 0), std::invalid_argument);
    EXPECT_THROW(FixWallReflect(0, 0, 0), std::invalid_argument);
    EXPECT_THROW(FixWallReflect(0, -2, 0), std::invalid_argument);
    EXPECT_THROW(FixWallReflect(0, -1, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    EXPECT_THROW(FixWallReflect(0, 1, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
}

TEST(FixWallReflect, BuildAcceptsPeriodicLateralAxes) {
    cpu::Frame frame(1);
    frame.box = cpu::Box(Mat3::cubic(8), {true, true, false});
    cpu::Context ctx;
    FixWallReflect wall(2, 1, 8);
    EXPECT_NO_THROW(wall.build({ctx, frame}));
}

TEST(FixWallReflect, BuildRejectsPeriodicCell) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(8);
    cpu::Context ctx;
    FixWallReflect wall(2, 1, 1);
    EXPECT_THROW(wall.build({ctx, frame}), std::invalid_argument);
}

TEST(FixWallReflect, LaunchMirrorsOnlyStrictOwnedCrossingsOncePerFace) {
    cpu::Frame frame(4);
    frame.set_nlocal(3);
    frame.set_nghost(1);
    cpu::Context ctx;
    constexpr double initial[] = {-5, -1, 0, -5};
    constexpr double reflected[] = {3, -1, 0, -5};
    for (int i = 0; i < 4; ++i) {
        frame.span(kAtom_x)[i] = initial[i];
        frame.span(kAtom_vx)[i] = -2;
        frame.span(kAtom_y)[i] = 3;
        frame.span(kAtom_vy)[i] = 4;
        frame.span(kAtom_vz)[i] = -0.0;
    }
    const cpu::LaunchContext drift{ctx, frame,
                                   slot_of(md::Phase::post_integrate), 1};
    FixWallReflect(0, -1, -1).launch(drift);
    FixWallReflect(1, 1, 2).launch(drift);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(frame.span(kAtom_x)[i], reflected[i]);
        EXPECT_EQ(frame.span(kAtom_vx)[i], i == 0 ? 2 : -2);
        EXPECT_EQ(frame.span(kAtom_y)[i], i == 3 ? 3 : 1);
        EXPECT_EQ(frame.span(kAtom_vy)[i], i == 3 ? 4 : -4);
        EXPECT_TRUE(std::signbit(frame.span(kAtom_vz)[i]));
    }
    FixWallReflect(0, 1, 0).launch(drift);
    EXPECT_EQ(frame.span(kAtom_x)[0], -3);
    EXPECT_EQ(frame.span(kAtom_vx)[0], -2);
}
