/// @file tests/cpu/potentials/test_pair_loop.cpp
#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/pair_loop.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;

TEST(PairLoop, RunRejectsMissingOrShortList)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_x)[0] = 0;
    frame.span(kAtom_x)[1] = 2;
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    }
    auto pairs = atv_test::all_pairs_half(2);
    cpu::Context ctx;
    cpu::md::PairLoop loop;
    // U = r² / 2, inside a radius of 3.
    const auto kernel = cpu::md::RadialKernel{9.0, [](double r2) { return cpu::md::PairTerm{-1, 0.5 * r2}; }};
    EXPECT_THROW(loop.run({ctx, frame, 0, 0}, kernel, "harmonic"), std::runtime_error);
    ctx.md.pair_list = &pairs;
    pairs.cutoff = 2.9;
    EXPECT_THROW(loop.run({ctx, frame, 0, 0}, kernel, "harmonic"), std::runtime_error);
    pairs.cutoff = 3;
    EXPECT_DOUBLE_EQ(loop.run({ctx, frame, 0, 0}, kernel, "harmonic").energy, 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -2);
}

TEST(PairLoop, RunRequiresOptInForCoincidentSites)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    }
    const auto pairs = atv_test::all_pairs_half(2);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::md::PairLoop loop;
    const auto radial = cpu::md::RadialKernel{9.0, [](double) { return cpu::md::PairTerm{0, 1}; }};
    struct Soft : decltype(radial)
    {
        bool hard;
        [[nodiscard]] bool singular_at_zero(int /*unused*/) const { return hard; }
    };
    const cpu::LaunchContext launch{ctx, frame, 0, 0};
    EXPECT_DOUBLE_EQ(loop.run(launch, radial, "radial").energy, 0);
    EXPECT_DOUBLE_EQ(loop.run(launch, Soft{radial, false}, "soft").energy, 1);
    EXPECT_THROW(loop.run(launch, Soft{radial, true}, "soft"), std::runtime_error);
}
