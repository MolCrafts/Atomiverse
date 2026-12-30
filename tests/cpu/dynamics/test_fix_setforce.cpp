#include "atomiverse/cpu/dynamics/fix_setforce.h"
#include "force_projection_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::md::FixSetForce;

TEST(FixSetForce, ConstructorRejectsInvalidForceAndType)
{
    EXPECT_THROW(FixSetForce(0, NAN, 0), std::invalid_argument);
    EXPECT_THROW(FixSetForce(INFINITY, 0, 0), std::invalid_argument);
    EXPECT_THROW(FixSetForce(0, 0, 0, 0), std::invalid_argument);
}
TEST(FixSetForce, BuildRequiresValidSelectionAndLocalVerlet)
{
    atv_test::projection_types<FixSetForce>();
    cpu::Context ctx;
    cpu::Frame f(1);
    FixSetForce fix(0, 0, 0);
    ctx.mpi_size = 2;
    EXPECT_THROW(fix.build({ctx, f}), std::runtime_error);
}

TEST(FixSetForce, InitializeForcesSumsAllAxesWithoutReplacement)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    FixSetForce fix(std::nullopt, std::nullopt, std::nullopt);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_fx)[i] = 1;
        f.span(kAtom_fy)[i] = 2;
        f.span(kAtom_fz)[i] = -3;
    }
    fix.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(fix.original_force(), (std::array<double, 3>{2, 4, -6}));
    EXPECT_EQ(f.span(kAtom_fz)[0], -3);
}

TEST(FixSetForce, LaunchSumsBeforeWritingAndReselectsOwnedRows)
{
    cpu::Context ctx;
    cpu::Frame f(4);
    f.set_nlocal(3);
    f.set_nghost(1);
    FixSetForce fix(0, std::nullopt, 5, 1);
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_type)[i] = i == 2 ? 2 : 1;
        f.span(kAtom_fx)[i] = i + 1;
        f.span(kAtom_fy)[i] = -2;
        f.span(kAtom_fz)[i] = 4;
    }
    fix.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(fix.original_force(), (std::array<double, 3>{3, -4, 8}));
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(f.span(kAtom_fx)[i], i < 2 ? 0 : i + 1);
        EXPECT_EQ(f.span(kAtom_fy)[i], -2);
        EXPECT_EQ(f.span(kAtom_fz)[i], i < 2 ? 5 : 4);
        f.span(kAtom_type)[i] = 2;
    }
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(fix.original_force(), (std::array<double, 3>{}));
}
