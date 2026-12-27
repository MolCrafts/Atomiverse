#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_spring_self.h"
#include "atomiverse/cpu/frame/frame.h"

#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using cpu::md::FixSpringSelf;

TEST(FixSpringSelf, ConstructorRejectsInvalidParameters) {
    for (double k : {0., -1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((FixSpringSelf{k}), std::invalid_argument);
    for (auto dir : {"", "xx", "yx", "XYZ", "qx"})
        EXPECT_THROW((FixSpringSelf{1, dir}), std::invalid_argument);
}

TEST(FixSpringSelf, BuildRejectsDuplicateTags) {
    cpu::Context ctx;
    cpu::Frame f(2);
    f.span(kAtom_tag)[1] = f.span(kAtom_tag)[0];
    f.rebuild_tag_index(0, 2);
    FixSpringSelf spring(1);
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
}

TEST(FixSpringSelf, InitializeForcesUsesInitialImages) {
    cpu::Context ctx;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(8);
    f.span(kAtom_image)(0, 0) = -3;
    f.rebuild_tag_index(0, 1);
    FixSpringSelf spring(2);
    spring.build({ctx, f});
    spring.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(spring.last_energy(), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST(FixSpringSelf, LaunchAddsProjectedForceAndEnergyByTag) {
    cpu::Context ctx;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(8);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_x)[0] = 7;
    f.rebuild_tag_index(0, 2);
    FixSpringSelf spring(2, "xz", 1);
    spring.build({ctx, f});
    const TagInt order[] = {1, 0};
    ASSERT_TRUE(f.restore_import_order(order, 2));
    ASSERT_EQ(f.span(kAtom_type)[1], 1);
    f.span(kAtom_image)(1, 0) = 1;
    f.span(kAtom_x)[1] = 5;
    f.span(kAtom_y)[1] = 3;
    f.span(kAtom_z)[1] = -2;
    f.span(kAtom_fx)[1] = 1;
    f.span(kAtom_fy)[1] = -1;
    f.span(kAtom_x)[0] = 3;
    f.meta.get(kEnergy) = 4;
    f.meta.get(kStress)[0] = 9;
    spring.launch({ctx, f, 0, 1});
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], -11);
    EXPECT_EQ(f.span(kAtom_fy)[1], -1);
    EXPECT_EQ(f.span(kAtom_fz)[1], 4);
    EXPECT_EQ(spring.last_energy(), 40);
    EXPECT_EQ(f.meta.get(kEnergy), 44);
    EXPECT_EQ(f.meta.get(kStress)[0], 9);
}

TEST(FixSpringSelf, LaunchRespectsEnergyOnlyRequest) {
    cpu::Context ctx;
    cpu::Frame f(1);
    f.rebuild_tag_index(0, 1);
    FixSpringSelf spring(4);
    spring.build({ctx, f});
    f.span(kAtom_y)[0] += 2;
    spring.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(f.span(kAtom_fy)[0], 0);
    EXPECT_EQ(spring.last_energy(), 8);
}

TEST(FixSpringSelf, LaunchRejectsMissingTag) {
    cpu::Context ctx;
    cpu::Frame f(1);
    f.rebuild_tag_index(0, 1);
    FixSpringSelf spring(4);
    spring.build({ctx, f});
    f.span(kAtom_tag)[0] += 10;
    f.clear_tag_index();
    f.rebuild_tag_index(0, 1);
    EXPECT_THROW(spring.launch({ctx, f, 0, 0}), std::runtime_error);
}
