/// @file tests/cpu/neighbor/test_nearest_pairs.cpp
/// @brief Unit tests of `cpu::NearestPairs`: one entry per pair of atoms, at
///        the minimum-image displacement, in cells wider and narrower than
///        twice the cutoff.

#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

using namespace ATV;

namespace
{

/// A cubic lattice of sites. Without jitter an even one has sites half a cell apart, a tie of two images.
cpu::Frame sites(int side, double jitter, const cpu::Box& box)
{
    cpu::Frame f(side * side * side);
    f.box = box;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        const int layer = i / (side * side);
        const double e = jitter * std::sin(12.9 * i);
        const Vec3 r =
            box.to_cartesian({1. * (i % side) / side + e, 1. * (i / side % side) / side - e, 1. * layer / side + e});
        f.span(kAtom_x)[i] = r[0];
        f.span(kAtom_y)[i] = r[1];
        f.span(kAtom_z)[i] = r[2];
    }
    return f;
}

void expect_minimum_image(const cpu::Frame& f, double cutoff, cpu::NeighborListMode mode, bool keep = false)
{
    cpu::FramePairs list(f, cutoff + 0.1, mode);
    const auto ctx = list.context();
    cpu::NearestPairs pairs(ctx, mode, cutoff, "test");
    cpu::PairList store;
    if (keep)
        pairs.keep_nearest(store);
    std::map<std::pair<int, int>, int> seen;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
            ++seen[{std::min(i, j), std::max(i, j)}];
            double x = f.span(kAtom_x)[i] - f.span(kAtom_x)[j];
            double y = f.span(kAtom_y)[i] - f.span(kAtom_y)[j];
            double z = f.span(kAtom_z)[i] - f.span(kAtom_z)[j];
            f.box.min_image(x, y, z);
            EXPECT_NEAR(r2, x * x + y * y + z * z, 1e-10);
            EXPECT_NEAR(r2, dx * dx + dy * dy + dz * dz, 1e-12);
        });
    }
    const int visits = mode == cpu::NeighborListMode::Half ? 1 : 2;
    int expected = 0;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        for (int j = i + 1; j < f.nlocal(); ++j)
        {
            double x = f.span(kAtom_x)[i] - f.span(kAtom_x)[j];
            double y = f.span(kAtom_y)[i] - f.span(kAtom_y)[j];
            double z = f.span(kAtom_z)[i] - f.span(kAtom_z)[j];
            f.box.min_image(x, y, z);
            const bool inside = std::sqrt(x * x + y * y + z * z) <= cutoff;
            expected += inside ? 1 : 0;
            EXPECT_EQ((seen[{i, j}]), inside ? visits : 0) << i << " " << j;
        }
    }
    EXPECT_GT(expected, 0);
}

} // namespace

TEST(NearestPairs, ForEachVisitsMinimumImageOnce)
{
    Mat3 cell = Mat3::diagonal(8., 8., 8.);
    cell(0, 1) = 2;
    cell(1, 2) = -1;
    for (const auto mode : {cpu::NeighborListMode::Half, cpu::NeighborListMode::Full})
    {
        for (const auto& box :
             {cpu::Box::cubic(8.), cpu::Box(cell), cpu::Box{Mat3::diagonal(8., 8., 8.), {true, false, true}}})
        {
            for (const double cutoff : {3.1, 5.3, 9.7})
                expect_minimum_image(sites(3, 0.03, box), cutoff, mode);
        }
    }
}

TEST(NearestPairs, ForEachSelectsByOwnerAcrossPeriodicFaces)
{
    // Row 2 is at x = 6. Its nearest image to row 0 is at x = -3.
    const auto f = sites(3, 0, cpu::Box::cubic(9.));
    cpu::FramePairs list(f, 5.4, cpu::NeighborListMode::Full);
    const auto ctx = list.context();
    const cpu::NearestPairs pairs(ctx, cpu::NeighborListMode::Full, 5.3, "test");
    int visits = 0;
    const auto visit = [&](int j, double dx, double, double, double r2) {
        ++visits;
        EXPECT_EQ(j, 2);
        EXPECT_NEAR(dx, 3., 1e-12);
        EXPECT_NEAR(r2, 9., 1e-12);
    };
    pairs.for_each(0, visit, [](int j) { return j == 2; });
    EXPECT_EQ(visits, 1);
}

TEST(NearestPairs, ForEachCountsATieOfTwoImagesOnce)
{
    Mat3 cell = Mat3::diagonal(8., 8., 8.);
    cell(0, 1) = 4;
    for (const auto mode : {cpu::NeighborListMode::Half, cpu::NeighborListMode::Full})
    {
        for (const auto& box : {cpu::Box::cubic(8.), cpu::Box(cell)})
            expect_minimum_image(sites(4, 0, box), 5.1, mode);
    }
}

TEST(NearestPairs, KeepNearestWalksTheSamePairs)
{
    for (const auto mode : {cpu::NeighborListMode::Half, cpu::NeighborListMode::Full})
    {
        for (const double cutoff : {3.1, 5.3})
            expect_minimum_image(sites(4, 0.03, cpu::Box::cubic(8.)), cutoff, mode, true);
    }
}

TEST(NearestPairs, ConstructorRejectsMissingOrShortList)
{
    const auto f = sites(2, 0, cpu::Box::cubic(8.));
    cpu::FramePairs list(f, 3, cpu::NeighborListMode::Half);
    const auto ctx = list.context();
    EXPECT_NO_THROW(cpu::NearestPairs(ctx, cpu::NeighborListMode::Half, 3, "test"));
    EXPECT_THROW(cpu::NearestPairs(ctx, cpu::NeighborListMode::Half, 3.1, "test"), std::runtime_error);
    EXPECT_THROW(cpu::NearestPairs(ctx, cpu::NeighborListMode::Full, 3, "test"), std::runtime_error);
}

TEST(NearestPairs, ConstructorRejectsImagesWithoutOwners)
{
    const auto f = sites(2, 0, cpu::Box::cubic(8.));
    cpu::FramePairs list(f, 3, cpu::NeighborListMode::Half);
    auto ctx = list.context();
    ctx.runtime.md.image_owner = nullptr;
    EXPECT_THROW(cpu::NearestPairs(ctx, cpu::NeighborListMode::Half, 3, "test"), std::runtime_error);
}

TEST(NearestPairs, ListReturnsThePublishedList)
{
    const auto f = sites(2, 0, cpu::Box::cubic(8.));
    cpu::FramePairs list(f, 3, cpu::NeighborListMode::Half);
    const auto ctx = list.context();
    EXPECT_EQ(&cpu::NearestPairs(ctx, cpu::NeighborListMode::Half, 3, "test").list(), ctx.runtime.md.pair_list);
}
