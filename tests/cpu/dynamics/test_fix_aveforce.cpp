#include "atomiverse/cpu/dynamics/fix_aveforce.h"
#include "force_projection_helpers.h"

using namespace ATV;
using cpu::md::FixAveForce;

TEST(FixAveForce, ConstructorRejectsNonfiniteOffsetsAndNonpositiveTypes) {
    EXPECT_THROW(FixAveForce(0, std::numeric_limits<double>::infinity(), 0),
                 std::invalid_argument);
    EXPECT_THROW(FixAveForce(0, 0, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
    EXPECT_THROW(FixAveForce(0, 0, 0, 0), std::invalid_argument);
}

TEST(FixAveForce, BuildRequiresPositiveTypesOnlyForSelection) {
    atv_test::projection_types<FixAveForce>();
}

TEST(FixAveForce, InitializeForcesAveragesEnabledAxesAcrossOwnedRows) {
    cpu::Context ctx;
    cpu::Frame f(3);
    f.set_nlocal(2);
    f.set_nghost(1);
    auto x = f.span(kAtom_fx), y = f.span(kAtom_fy), z = f.span(kAtom_fz);
    for (int i = 0; i < 3; ++i) {
        x[i] = 2 * i;
        y[i] = 3 * i;
        z[i] = 4 * i;
    }
    FixAveForce fix(0, std::nullopt, -0.125);
    fix.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(fix.last_original_force(), (std::array<double, 3>{2, 3, 4}));
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(x[i], i == 2 ? 4 : 1);
        EXPECT_EQ(y[i], 3 * i);
        EXPECT_EQ(z[i], i == 2 ? 8 : 1.875);
    }
}

TEST(FixAveForce, LaunchRefreshesSelectedTotalsOnlyOnForceRequests) {
    cpu::Context ctx;
    cpu::Frame f(2);
    auto types = f.span(kAtom_type);
    types[0] = 1;
    types[1] = 2;
    auto x = f.span(kAtom_fx);
    x[0] = 5;
    x[1] = 7;
    FixAveForce fix(2, 0, 0, 1);
    fix.build({ctx, f});
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(x[0], 7);
    EXPECT_EQ(x[1], 7);
    EXPECT_EQ(fix.last_original_force()[0], 5);
    types[0] = 2;
    fix.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(fix.last_original_force()[0], 5);
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(fix.last_original_force(), (std::array<double, 3>{}));
    FixAveForce observe(std::nullopt, std::nullopt, std::nullopt);
    x[1] = 9;
    observe.launch({ctx, f, 0, 0});
    EXPECT_EQ(observe.last_original_force()[0], 16);
    EXPECT_EQ(x[0], 7);
    EXPECT_EQ(x[1], 9);
}
