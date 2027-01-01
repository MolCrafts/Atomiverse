/// @file tests/cpu/neighbor/test_frame_pairs.cpp
/// @brief Unit tests of `cpu::FramePairs`: every image pair within the reach
///        is listed, for a periodic cell and for a cluster without one.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

using namespace ATV;

namespace
{

cpu::Frame scattered(int n)
{
    cpu::Frame f(n);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_x)[i] = 7 * std::sin(12.9 * i);
        f.span(kAtom_y)[i] = 7 * std::sin(78.2 * i + 1);
        f.span(kAtom_z)[i] = 7 * std::sin(37.7 * i + 2);
    }
    return f;
}

int entries(cpu::FramePairs& pairs, cpu::NeighborListMode mode)
{
    const auto ctx = pairs.context();
    const auto* list = mode == cpu::NeighborListMode::Half ? ctx.runtime.md.pair_list : ctx.runtime.md.full_pair_list;
    return list ? list->total_pairs : -1;
}

/// Ordered pairs (i, image of j) of `f` closer than `reach`.
int ordered_pairs(const cpu::Frame& f, double reach, int images)
{
    int count = 0;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        for (int j = 0; j < f.nlocal(); ++j)
        {
            for (int a = -images; a <= images; ++a)
            {
                for (int b = -images; b <= images; ++b)
                {
                    for (int c = -images; c <= images; ++c)
                    {
                        if (i == j && !a && !b && !c)
                            continue;
                        const Vec3 d =
                            Vec3{f.span(kAtom_x)[i] - f.span(kAtom_x)[j], f.span(kAtom_y)[i] - f.span(kAtom_y)[j],
                                 f.span(kAtom_z)[i] - f.span(kAtom_z)[j]} +
                            f.box.to_cartesian(Vec3{1. * a, 1. * b, 1. * c});
                        count += d.norm() < reach ? 1 : 0;
                    }
                }
            }
        }
    }
    return count;
}

} // namespace

TEST(FramePairs, ConstructorListsEveryImagePairOfACell)
{
    auto f = scattered(20);
    Mat3 cell = Mat3::diagonal(9., 10., 11.);
    cell(0, 1) = 2;
    for (const auto& box : {cpu::Box::orthorhombic(9., 10., 11.), cpu::Box(cell)})
    {
        f.box = box;
        const int expected = ordered_pairs(f, 6.5, 4);
        cpu::FramePairs full(f, 6.5, cpu::NeighborListMode::Full);
        EXPECT_EQ(entries(full, cpu::NeighborListMode::Full), expected);
        cpu::FramePairs half(f, 6.5, cpu::NeighborListMode::Half);
        EXPECT_EQ(2 * entries(half, cpu::NeighborListMode::Half), expected);
    }
}

TEST(FramePairs, ConstructorListsAClusterWithoutCell)
{
    const auto f = scattered(20);
    cpu::FramePairs pairs(f, 6.5, cpu::NeighborListMode::Full);
    EXPECT_EQ(entries(pairs, cpu::NeighborListMode::Full), ordered_pairs(f, 6.5, 0));
    EXPECT_EQ(pairs.context().frame.nghost(), 0);
}

TEST(FramePairs, ConstructorRejectsReachOfZero)
{
    EXPECT_THROW(cpu::FramePairs(scattered(2), 0, cpu::NeighborListMode::Half), std::invalid_argument);
}

TEST(FramePairs, ContextPublishesOnlyTheRequestedList)
{
    const auto f = scattered(4);
    cpu::FramePairs pairs(f, 5, cpu::NeighborListMode::Half);
    const auto ctx = pairs.context();
    ASSERT_NE(ctx.runtime.md.pair_list, nullptr);
    EXPECT_EQ(ctx.runtime.md.full_pair_list, nullptr);
    EXPECT_EQ(ctx.runtime.md.pair_list->cutoff, 5);
    EXPECT_EQ(ctx.frame.nlocal(), 4);
}

TEST(FramePairs, ConstructorBuildsFullListOnRegisteredProviderIncludingSkin)
{
    auto frame = scattered(10);
    frame.box = cpu::Box::cubic(8.);
    cpu::NeighborList<> neighbor(3., .5);
    cpu::FramePairs pairs(frame, neighbor);
    EXPECT_EQ(neighbor.n_rebuilds(), 1);
    EXPECT_EQ(entries(pairs, cpu::NeighborListMode::Full), ordered_pairs(frame, 3.5, 4));
    EXPECT_EQ(pairs.context().runtime.md.pair_list, nullptr);
    ASSERT_NE(pairs.context().runtime.md.full_pair_list, nullptr);
    EXPECT_DOUBLE_EQ(pairs.context().runtime.md.full_pair_list->cutoff, 3.);
    EXPECT_DOUBLE_EQ(pairs.context().runtime.md.neighbor_skin, .5);
}
