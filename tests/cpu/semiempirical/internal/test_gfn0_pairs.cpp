/// @file tests/cpu/semiempirical/internal/test_gfn0_pairs.cpp
/// @brief Candidate selection and analytic radial slope for molecular GFN0.
#include "atomiverse/cpu/semiempirical/internal/gfn0_pairs.h"

#include <array>
#include <cmath>
#include <numbers>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using cpu::semiempirical::internal::Gfn0Count;
using cpu::semiempirical::internal::Gfn0Pairs;

TEST(Gfn0Count, SlopeAtCovalentRadiusIsTheErfDerivative)
{
    const Gfn0Count bond(3., 3.);
    EXPECT_DOUBLE_EQ(bond.value(), .5);
    EXPECT_NEAR(bond.slope(), -2.5 / std::sqrt(std::numbers::pi), 1.e-15);
}

TEST(Gfn0Pairs, CoordinationUsesOnlyListedOwnersEvenWithDuplicateImages)
{
    cpu::Frame f(3);
    f.grow(5);
    f.set_nghost(2);
    cpu::Context ctx;
    cpu::PairList list;
    list.inum = list.n_rows = 3;
    list.ilist = {2, 0, 1};
    list.firstneigh = {0, 1, 1};
    list.numneigh = {1, 0, 3};
    list.neighbors = {2, 3, 4, 2};
    list.total_pairs = 4;
    list.cutoff = 22.;
    ctx.md.full_pair_list = &list;
    const int owner[] = {0, 1, 2, 0, 0};
    ctx.md.image_owner = owner;
    ctx.md.image_owner_rows = 5;
    std::array<int, 3> seen{};
    const Gfn0Pairs::Point xyz[] = {{0, 0, 0}, {2, 0, 0}, {3, 0, 0}};
    const Gfn0Pairs pairs({ctx, f}, 40. * units::kBohrInAngstrom, xyz, seen);
    for (int pass = 0; pass < 2; ++pass)
    {
        int count = 0;
        pairs.coordination([&](int i, int j, const auto& d, double r2) {
            ++count;
            EXPECT_EQ(i, 2);
            EXPECT_EQ(j, 0);
            EXPECT_EQ(d[0], 3.);
            EXPECT_EQ(r2, 9.);
        });
        EXPECT_EQ(count, 1);
    }
}

TEST(Gfn0Pairs, CoordinationRechecksTheInclusiveEndpointDuringSkinReuse)
{
    const double reach = 40. * units::kBohrInAngstrom;
    auto f = atv_test::semiempirical::make_h2(40.05 * units::kBohrInAngstrom);
    f.box = cpu::Box(cpu::Box::cubic(80.).cell(), {false, false, false});
    cpu::NeighborList<> neighbor(reach, .3);
    cpu::FramePairs snapshot(f, neighbor);
    const auto ctx = snapshot.context();
    auto& frame = ctx.frame;
    const auto& list = *ctx.runtime.md.full_pair_list;
    ASSERT_EQ(list.total_pairs, 2);
    std::array<int, 2> seen{};
    Gfn0Pairs::Point xyz[2]{};
    auto check = [&](double bohr, int expected, bool rebuild) {
        SCOPED_TRACE(bohr);
        frame.span(kAtom_x)[1] = bohr * units::kBohrInAngstrom;
        const bool stale = neighbor.decide_reneighbor(ctx.runtime, frame, false);
        EXPECT_EQ(stale, rebuild);
        if (stale)
            neighbor.launch(ctx);
        xyz[1][0] = frame.span(kAtom_x)[1] * units::kAngstromInBohr;
        const Gfn0Pairs pairs(ctx, reach, xyz, seen);
        int count = 0;
        pairs.coordination([&](int i, int j, const auto&, double) {
            EXPECT_EQ(i, 1);
            EXPECT_EQ(j, 0);
            ++count;
        });
        EXPECT_EQ(count, expected);
    };
    check(40.05, 0, false);
    check(39.95, 1, false);
    check(40., 1, false);
    check(40.05, 0, false);
    EXPECT_EQ(neighbor.n_rebuilds(), 1);
    check(42., 0, true);
    EXPECT_EQ(list.total_pairs, 0);
    check(1.4, 1, true);
    EXPECT_EQ(neighbor.n_rebuilds(), 3);
}
