#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_gravity.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;
using cpu::md::FixGravity;

TEST(FixGravity, ConstructorRejectsUndefinedFields) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(FixGravity(0, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(FixGravity(inf, 1, 0, 0), std::invalid_argument);
    EXPECT_THROW(FixGravity(1, 0, -inf, 0), std::invalid_argument);
    EXPECT_THROW(FixGravity(1, 1, 0, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
}

TEST(FixGravity, LaunchAddsMassWeightedForceAndStoredPositionEnergy) {
    cpu::Frame f(3);
    cpu::Context ctx;
    FixGravity gravity(5, 3e307, -4e307, 0);
    f.meta.get(kEnergy) = 10;
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_mass)[i] = i;
        f.span(kAtom_x)[i] = 2;
        f.span(kAtom_y)[i] = 1;
        f.span(kAtom_z)[i] = 3;
        f.span(kAtom_image)(i, 0) = 2;
        f.span(kAtom_fx)[i] = 1;
        f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    gravity.launch({ctx, f, 0, 0});
    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[i], 1 + 3 * i);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[i], -4 * i);
        EXPECT_EQ(f.span(kAtom_fz)[i], 0);
    }
    EXPECT_DOUBLE_EQ(gravity.last_energy(), -6);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 4);
}

TEST(FixGravity, LaunchEnergyOnlyPreservesForce) {
    cpu::Frame f(1);
    cpu::Context ctx;
    f.span(kAtom_mass)[0] = 2;
    f.span(kAtom_z)[0] = 3;
    f.span(kAtom_fz)[0] = 7;
    FixGravity gravity(-1, 0, 0, 2);
    gravity.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(f.span(kAtom_fz)[0], 7);
    EXPECT_EQ(gravity.last_energy(), 6);
}

TEST(FixGravity, InitializeForcesSeedsFirstKick) {
    cpu::Frame f(1);
    cpu::Context ctx;
    f.span(kAtom_mass)[0] = 2;
    f.span(kAtom_fz)[0] = 0;
    FixGravity gravity(1, 0, 0, -2);
    gravity.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_fz)[0], -2);
}

TEST(FixGravity, ForceRevisionTracksEffectiveVectorAcrossAssignment) {
    FixGravity gravity(1, 1, 0, 0);
    const auto revision = gravity.force_revision();
    gravity = FixGravity(1, 2, 0, 0);
    EXPECT_EQ(gravity.force_revision(), revision);
    gravity = FixGravity(1, 0, 1, 0);
    EXPECT_NE(gravity.force_revision(), revision);
}
