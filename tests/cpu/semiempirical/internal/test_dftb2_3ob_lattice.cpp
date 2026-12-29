/// @file tests/cpu/semiempirical/internal/test_dftb2_3ob_lattice.cpp
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"

using namespace ATV;
using cpu::semiempirical::internal::DftbImages;

TEST(DftbImages, ForEachRetainsBothSignsOfEverySelfImage)
{
    // Six simple cubic nearest images at 3 Å, the next shell starts at 3 sqrt(2).
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(3.);
    cpu::FramePairs pairs(frame, 4., cpu::NeighborListMode::Full);
    DftbImages images(pairs.context(), 4.);
    int count = 0;
    double moment = 0.;
    images.for_each(0, 16., [&](int b, double x, double y, double z, double r2) {
        EXPECT_EQ(b, 0);
        EXPECT_DOUBLE_EQ(r2, 9.);
        moment += x + y + z;
        ++count;
    });
    EXPECT_EQ(count, 6);
    EXPECT_DOUBLE_EQ(moment, 0.);
}

TEST(DftbImages, ForEachTranslatesAcrossSkewFace)
{
    cpu::Frame frame(2);
    Mat3 cell = Mat3::diagonal(6., 5., 7.);
    cell(0, 1) = 1.5;
    frame.box = cpu::Box(cell);
    frame.span(kAtom_x)[0] = 1.;
    frame.span(kAtom_y)[0] = .25;
    frame.span(kAtom_x)[1] = 2.75;
    frame.span(kAtom_y)[1] = 4.75;
    cpu::FramePairs pairs(frame, 1., cpu::NeighborListMode::Full);
    DftbImages images(pairs.context(), 1.);
    int count = 0;
    // B - A - H[:,1] = (0.25,-0.5,0) Å.
    images.for_each(0, 1., [&](int b, double x, double y, double z, double) {
        EXPECT_EQ(b, 1);
        // Differences of coordinates up to 7 Å: exact to the rounding of those, not of the small result.
        EXPECT_NEAR(x, .25, 1e-14);
        EXPECT_NEAR(y, -.5, 1e-14);
        EXPECT_NEAR(z, 0., 1e-14);
        ++count;
    });
    EXPECT_EQ(count, 1);
}
