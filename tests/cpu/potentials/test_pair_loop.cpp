/// @file tests/cpu/potentials/test_pair_loop.cpp
#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/pair_loop.h"

using namespace ATV;

TEST(PairLoop, RunIncludesPairsBeyondOptionalListCoverage) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_x)[0] = 0;
    frame.span(kAtom_x)[1] = 2;
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] =
            frame.span(kAtom_fz)[i] = 0;
    }
    cpu::md::PairList short_list;
    short_list.cutoff = 1;
    cpu::Context ctx;
    ctx.md.pair_list = &short_list;
    cpu::md::PairLoop loop;
    // U = r² / 2, inside a radius of 3.
    const auto kernel = cpu::md::RadialKernel{
        9.0, [](double r2) { return cpu::md::PairTerm{-1, 0.5 * r2}; }};
    const auto sums = loop.run({ctx, frame, 0, 0}, kernel, "harmonic");
    EXPECT_DOUBLE_EQ(sums.energy, 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -2);
}
