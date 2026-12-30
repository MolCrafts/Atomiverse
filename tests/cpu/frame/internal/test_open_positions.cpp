/// @file tests/cpu/frame/internal/test_open_positions.cpp
/// @brief Unit tests of cpu/frame/internal/open_positions.h: the lattice shift
///        of the image flags and the guard that makes a wrapped molecule whole.

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/frame/pbc.h"

using namespace ATV;
using cpu::internal::OpenPositions;

namespace
{

/// Three atoms in a tilted cell: a bond across two faces, and one atom inside.
cpu::Frame tilted()
{
    Mat3 cell = Mat3::diagonal(10.0, 9.0, 8.0);
    cell(0, 1) = 2.5;
    cell(0, 2) = -1.0;
    cell(1, 2) = 1.5;
    cpu::Frame f(3);
    f.box = cpu::Box(cell);
    const double r[3][3] = {{0.4, 0.3, 0.2}, {-0.5, -0.4, -0.3}, {5.0, 4.0, 3.0}};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_x)[i] = r[i][0];
        f.span(kAtom_y)[i] = r[i][1];
        f.span(kAtom_z)[i] = r[i][2];
    }
    return f;
}

} // namespace

TEST(OpenPositions, ImageOffsetIsTheLatticeVectorOfTheFlags)
{
    const cpu::Frame f = tilted();
    const ImageInt flags[6] = {0, 0, 0, 1, -2, 3};
    const Vec3 none = cpu::internal::image_offset(f.box, flags, 0);
    const Vec3 shift = cpu::internal::image_offset(f.box, flags, 1);
    EXPECT_EQ(none[0], 0);
    EXPECT_EQ(none[1], 0);
    EXPECT_EQ(none[2], 0);
    EXPECT_DOUBLE_EQ(shift[0], 1 * 10.0 - 2 * 2.5 + 3 * -1.0);
    EXPECT_DOUBLE_EQ(shift[1], -2 * 9.0 + 3 * 1.5);
    EXPECT_DOUBLE_EQ(shift[2], 3 * 8.0);
}

TEST(OpenPositions, ConstructorUndoesTheWrapAndDestructorRestoresIt)
{
    const cpu::Frame whole = tilted();
    cpu::Frame f = whole;
    cpu::md::wrap_owned(f, f.nlocal());
    const cpu::Frame wrapped = f;
    ASSERT_NE(f.span(kAtom_x)[1], whole.span(kAtom_x)[1]);
    {
        const OpenPositions open(f);
        for (int i = 0; i < 3; ++i)
        {
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                EXPECT_NEAR(f.span(key)[i], whole.span(key)[i], 1e-14) << "atom " << i;
            for (int d = 0; d < 3; ++d)
                EXPECT_EQ(f.span(kAtom_image)(i, d), 0) << "atom " << i;
        }
        // A second guard finds nothing left to move.
        const OpenPositions again(f);
        EXPECT_NEAR(f.span(kAtom_x)[1], whole.span(kAtom_x)[1], 1e-14);
    }
    for (int i = 0; i < 3; ++i)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_EQ(f.span(key)[i], wrapped.span(key)[i]) << "atom " << i;
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(f.span(kAtom_image)(i, d), wrapped.span(kAtom_image)(i, d)) << "atom " << i;
    }
}

TEST(OpenPositions, ConstructorIgnoresFlagsTheCallerNeverGave)
{
    cpu::Frame f = tilted();
    f.block("atoms").mark_unset("image");
    const OpenPositions open(f);
    EXPECT_EQ(f.span(kAtom_x)[1], tilted().span(kAtom_x)[1]);
    EXPECT_TRUE(f.block("atoms").unset("image"));
}
