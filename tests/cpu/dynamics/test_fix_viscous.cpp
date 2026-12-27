#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/fix_viscous.h"

using namespace ATV;
using cpu::md::FixViscous;

TEST(FixViscous, ConstructorRejectsInvalidCoefficients) {
    EXPECT_THROW(FixViscous(std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    EXPECT_THROW(FixViscous(1, {{0, 1}}), std::invalid_argument);
    EXPECT_THROW(FixViscous(1, {{1, std::numeric_limits<double>::quiet_NaN()}}),
                 std::invalid_argument);
    EXPECT_THROW(FixViscous(2, {{1, std::numeric_limits<double>::max()}}),
                 std::invalid_argument);
}

TEST(FixViscous, BuildRequiresPositiveTypesAndVelocityColumns) {
    cpu::Context ctx;
    cpu::Frame f(1);
    FixViscous drag(1);
    f.span(kAtom_type)[0] = -1;
    EXPECT_THROW(drag.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_type)[0] = 1;
    f.block("atoms").erase(kAtom_vy.key);
    EXPECT_THROW(drag.build({ctx, f}), std::invalid_argument);
    f.block("atoms").erase(kAtom_type.key);
    EXPECT_THROW(drag.build({ctx, f}), std::invalid_argument);
}

TEST(FixViscous, LaunchAddsOnlyOwnedDragIndependentOfMass) {
    cpu::Context ctx;
    cpu::Frame f(5);
    f.set_nlocal(4);
    f.set_nghost(1);
    const int high = std::numeric_limits<int>::max();
    FixViscous drag(2, {{2, 1.5}, {3, 0}, {high, -1}});
    const int types[] = {1, 2, 3, high, 0};
    const double g[] = {2, 3, 0, -2, 0};
    f.meta.get(kEnergy) = 17;
    f.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
    const auto stress = f.meta.get(kStress);
    for (int i = 0; i < 5; ++i) {
        f.span(kAtom_type)[i] = types[i];
        f.span(kAtom_mass)[i] = i + 1;
        f.span(kAtom_vx)[i] = 1;
        f.span(kAtom_vy)[i] = -2;
        f.span(kAtom_vz)[i] = 0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 4;
    }
    drag.build({ctx, f});
    drag.launch({ctx, f, 0, 0});
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(f.span(kAtom_fx)[i], 4 - g[i]);
        EXPECT_EQ(f.span(kAtom_fy)[i], 4 + 2 * g[i]);
        EXPECT_EQ(f.span(kAtom_fz)[i], 4);
    }
    EXPECT_EQ(f.meta.get(kEnergy), 17);
    EXPECT_EQ(f.meta.get(kStress), stress);
}

TEST(FixViscous, InitializeForcesSeedsFirstKickOnlyWhenRequested) {
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_vx)[0] = 3;
    f.span(kAtom_fx)[0] = 1;
    FixViscous drag(0.5);
    drag.initialize_forces({ctx, f, 0, 0, false});
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    drag.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_fx)[0], -0.5);
}
