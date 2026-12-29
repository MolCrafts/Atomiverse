#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_recenter.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using cpu::md::FixRecenter;
using Axis = FixRecenter::Axis;

TEST(FixRecenter, LaunchUsesTriclinicImagesAndChangesOnlyPositions)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    auto h = Mat3::diagonal(8, 6, 4);
    h(0, 1) = 2;
    f.box = cpu::Box(h);
    f.span(kAtom_image)(0, 1) = 1;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 3;
    f.span(kAtom_vx)[1] = 7;
    f.span(kAtom_fx)[1] = 9;
    FixRecenter fix({Axis::initial, Axis::disabled, 4.0});
    fix.build({ctx, f});
    // Initially H n = (2,6,0) on atom 0. Atom 1 then drifts by 4 in x,
    // moving the center by 3. Translation (-3,0,4) has length 5.
    f.span(kAtom_x)[1] = 4;
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(fix.com(), (std::array{3.5, 1.5, 0.0}));
    EXPECT_EQ(fix.shift(), (std::array{-3.0, 0.0, 4.0}));
    EXPECT_DOUBLE_EQ(fix.distance(), 5);
    EXPECT_EQ(f.span(kAtom_x)[0], -3);
    EXPECT_EQ(f.span(kAtom_x)[1], 1);
    EXPECT_EQ(f.span(kAtom_y)[0], 0);
    EXPECT_EQ(f.span(kAtom_z)[1], 4);
    EXPECT_EQ(f.span(kAtom_image)(0, 1), 1);
    EXPECT_EQ(f.span(kAtom_vx)[1], 7);
    EXPECT_EQ(f.span(kAtom_fx)[1], 9);
}
