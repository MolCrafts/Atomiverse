/// @file tests/cpu/multiscale/internal/test_site_pairs.cpp
/// @brief Analytic Cartesian differences on three sites and a periodic corner.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/site_pairs.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace
{
using namespace ATV;
using cpu::multiscale::internal::SitePairs;

constexpr std::array<TagInt, 3> tags{std::numeric_limits<TagInt>::max(), 0, 11};

struct Triangle
{
    cpu::Frame frame{3};
    cpu::PairList pairs{.inum = 3,
                        .n_rows = 3,
                        .ilist = {2, 0, 1},
                        .numneigh = {1, 0, 2},
                        .firstneigh = {2, 0, 0},
                        .neighbors = {1, 0, 1},
                        .total_pairs = 3,
                        .cutoff = 4};

    Triangle()
    {
        frame.span(kAtom_tag)[0] = tags[2];
        frame.span(kAtom_tag)[1] = tags[0];
        frame.span(kAtom_tag)[2] = tags[1];
        frame.span(kAtom_x)[0] = 1;
        frame.span(kAtom_x)[1] = 2;
        frame.span(kAtom_x)[2] = 4;
        frame.span(kAtom_y)[2] = 1;
        frame.span(kAtom_z)[2] = .5;
    }

    void add_image()
    {
        frame.box = cpu::Box(Mat3::diagonal(10, 8, 8), {true, true, false});
        frame.set_capacity(4);
        frame.set_nghost(1);
        frame.span(kAtom_x)[0] = 9.5;
        frame.span(kAtom_y)[0] = .125;
        frame.span(kAtom_z)[0] = .5;
        frame.span(kAtom_x)[1] = .25;
        frame.span(kAtom_y)[1] = 7.75;
        frame.copy_row(3, 0);
        frame.span(kAtom_x)[3] -= 10;
        frame.span(kAtom_y)[3] += 8;
        pairs.n_rows = 4;
        pairs.numneigh = {0, 2, 0, 0};
        pairs.firstneigh = {2, 0, 0, 2};
        pairs.neighbors = {0, 3};
        pairs.total_pairs = 2;
    }
};

TEST(SitePairs, ConstructorRejectsInvalidSiteOrderRadiusOrCapacity)
{
    EXPECT_THROW(SitePairs(std::array<TagInt, 1>{1}, 2, 1), std::invalid_argument);
    EXPECT_THROW(SitePairs(std::vector<TagInt>(4097), 2, 1), std::invalid_argument);
    EXPECT_THROW(SitePairs(std::array<TagInt, 2>{1, -1}, 2, 1), std::invalid_argument);
    EXPECT_THROW(SitePairs(std::array<TagInt, 3>{1, 0, 1}, 2, 1), std::invalid_argument);
    for (double bad : {0., -1., std::numeric_limits<double>::min(), std::numeric_limits<double>::max(),
                       std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(SitePairs(tags, bad, 1), std::invalid_argument);
    EXPECT_THROW(SitePairs(tags, 2, 0), std::invalid_argument);
}

TEST(SitePairs, ResolveOrdersSparseTagsAndOrientsBothDirectionsAcrossReorderedRows)
{
    Triangle t;
    SitePairs resolver(tags, 4, 3);
    const auto bonds = resolver.resolve(t.frame, t.pairs);
    ASSERT_EQ(bonds.size(), 3u);
    // Site coordinates in tag order are (2,0,0), (4,1,1/2), (1,0,0).
    const std::array<Vec3, 3> expected{Vec3{2, 1, .5}, Vec3{-1, 0, 0}, Vec3{-3, -1, -.5}};
    for (int k = 0; k < 3; ++k)
    {
        EXPECT_EQ(bonds[k].i, k == 2 ? 1 : 0);
        EXPECT_EQ(bonds[k].j, k == 0 ? 1 : 2);
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(bonds[k].delta[d], expected[k][d]);
    }
}

TEST(SitePairs, ResolveUsesShiftedImageOnceEvenWhenTheUnshiftedOwnerIsAlsoInTheList)
{
    Triangle t;
    t.add_image();
    SitePairs resolver(tags, 2, 1);
    const auto bonds = resolver.resolve(t.frame, t.pairs);
    ASSERT_EQ(bonds.size(), 1u);
    EXPECT_EQ(bonds[0].i, 0);
    EXPECT_EQ(bonds[0].j, 2);
    EXPECT_EQ(bonds[0].delta.x(), -.75);
    EXPECT_EQ(bonds[0].delta.y(), .375);
    EXPECT_EQ(bonds[0].delta.z(), .5);
}

TEST(SitePairs, ResolveAcceptsSuccessiveImageShiftsButRejectsFractionalTurnsFarFromTheOwner)
{
    Triangle t;
    t.add_image();
    SitePairs resolver(tags, 2, 1);
    auto x = t.frame.span(kAtom_x);
    x[0] = 0;
    t.frame.box = cpu::Box(Mat3::diagonal(10.1, 8, 8), {true, true, false});
    // The halo adds one stored period per forwarding step.
    x[3] = x[0];
    for (int k = 0; k < 8; ++k)
        x[3] -= static_cast<StorageReal>(10.1);
    EXPECT_TRUE(resolver.resolve(t.frame, t.pairs).empty());

    t.frame.box = cpu::Box(Mat3::diagonal(10, 8, 8), {true, true, false});
    x[3] = 5120;
    EXPECT_TRUE(resolver.resolve(t.frame, t.pairs).empty());
    x[3] += 1.25;
    EXPECT_THROW((void)resolver.resolve(t.frame, t.pairs), std::invalid_argument);
    if constexpr (std::numeric_limits<StorageReal>::digits > 24)
    {
        x[3] = 167772161.25;
        EXPECT_THROW((void)resolver.resolve(t.frame, t.pairs), std::invalid_argument);
    }
}

TEST(SitePairs, ResolveRejectsLostOffsetsAndOneUlpImageErrorsInLargeCells)
{
    Triangle t;
    t.add_image();
    SitePairs resolver(tags, 2, 1);
    auto x = t.frame.span(kAtom_x);
    const auto length = std::ldexp(StorageReal{1}, std::numeric_limits<StorageReal>::digits + 2);
    t.frame.box = cpu::Box(Mat3::diagonal(length, 8, 8), {true, true, false});
    x[0] = 0;
    x[3] = length;
    EXPECT_TRUE(resolver.resolve(t.frame, t.pairs).empty());
    x[3] = std::nextafter(length, 2 * length);
    EXPECT_THROW((void)resolver.resolve(t.frame, t.pairs), std::invalid_argument);
    // Both naive differences round to exactly one period despite the unit error.
    x[0] = 1;
    x[3] = length;
    EXPECT_THROW((void)resolver.resolve(t.frame, t.pairs), std::invalid_argument);
    x[0] = length;
    x[3] = 1;
    EXPECT_THROW((void)resolver.resolve(t.frame, t.pairs), std::invalid_argument);
}

TEST(SitePairs, ResolveExcludesExactCutoffAndReevaluatesTheSameListAtCurrentCoordinates)
{
    Triangle t;
    SitePairs resolver(tags, 1, 1);
    EXPECT_TRUE(resolver.resolve(t.frame, t.pairs).empty());
    t.frame.span(kAtom_x)[1] = std::nextafter(StorageReal{2}, StorageReal{1});
    ASSERT_EQ(resolver.resolve(t.frame, t.pairs).size(), 1u);
    t.frame.span(kAtom_x)[1] = 2;
    EXPECT_TRUE(resolver.resolve(t.frame, t.pairs).empty());
}

TEST(SitePairs, ResolveUsesTheStoredCoordinateDifferenceAtTheCutoffInEitherOrientation)
{
    cpu::Frame frame(2);
    frame.span(kAtom_tag)[0] = 0;
    frame.span(kAtom_tag)[1] = 1;
    cpu::PairList pairs{.inum = 2,
                        .n_rows = 2,
                        .ilist = {0, 1},
                        .numneigh = {1, 0},
                        .firstneigh = {0, 0},
                        .neighbors = {1},
                        .total_pairs = 1,
                        .cutoff = 7};
    SitePairs resolver(std::array<TagInt, 2>{0, 1}, 6.5, 1);
    // In float storage, 6.6f - 0.1f rounds to 6.5f. Widening the operands
    // first gives 6.499999903142452 and incorrectly includes the pair.
    constexpr auto edge = static_cast<StorageReal>(6.6);
    int d = 0;
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        auto q = frame.span(key);
        q[0] = static_cast<StorageReal>(.1);
        for (int center : {0, 1})
        {
            pairs.numneigh[center] = 1;
            pairs.numneigh[1 - center] = 0;
            pairs.neighbors[0] = 1 - center;
            q[1] = edge;
            EXPECT_TRUE(resolver.resolve(frame, pairs).empty());
            q[1] = std::nextafter(edge, StorageReal{7});
            EXPECT_TRUE(resolver.resolve(frame, pairs).empty());
            q[1] = std::nextafter(edge, StorageReal{0});
            const auto bonds = resolver.resolve(frame, pairs);
            ASSERT_EQ(bonds.size(), 1u);
            EXPECT_EQ(bonds[0].delta[d], std::nextafter(StorageReal{6.5}, StorageReal{0}));
        }
        q[0] = q[1] = 0;
        ++d;
    }
}

TEST(SitePairs, ResolveRejectsInsufficientCoverageAndMalformedRows)
{
    const Triangle t;
    SitePairs resolver(tags, 4, 3);
    auto rejects = [&](auto change) {
        auto p = t.pairs;
        change(p);
        EXPECT_THROW((void)resolver.resolve(t.frame, p), std::invalid_argument);
    };
    rejects([](auto& p) { p.cutoff = std::nextafter(4., 0.); });
    rejects([](auto& p) { p.cutoff = std::numeric_limits<double>::quiet_NaN(); });
    rejects([](auto& p) { --p.inum; });
    rejects([](auto& p) { --p.n_rows; });
    rejects([](auto& p) { p.ilist.pop_back(); });
    rejects([](auto& p) { p.ilist[0] = 0; });
    rejects([](auto& p) { p.ilist[0] = 3; });
    rejects([](auto& p) { p.numneigh.pop_back(); });
    rejects([](auto& p) { p.firstneigh.pop_back(); });
    rejects([](auto& p) { p.firstneigh[0] = 0; });
    rejects([](auto& p) { p.firstneigh[1] = -1; });
    rejects([](auto& p) { p.numneigh[0] = std::numeric_limits<int>::max(); });
    rejects([](auto& p) { p.numneigh[0] = -1; });
    rejects([](auto& p) { --p.numneigh[0]; });
    rejects([](auto& p) { p.neighbors.pop_back(); });
    rejects([](auto& p) { p.neighbors[0] = 3; });
    rejects([](auto& p) { p.neighbors[0] = -1; });
    rejects([](auto& p) { p.neighbors[0] = 2; });
}

TEST(SitePairs, ResolveRejectsMissingOwnersFieldsAndInvalidPositions)
{
    Triangle t;
    SitePairs resolver(tags, 4, 3);
    auto rejects = [&](auto change) {
        auto frame = t.frame;
        change(frame);
        EXPECT_THROW((void)resolver.resolve(frame, t.pairs), std::invalid_argument);
    };
    rejects([](auto& f) { f.set_nlocal(2); });
    rejects([](auto& f) {
        constexpr int invalid = std::numeric_limits<int>::min();
        f.blocks.at("atoms") = cpu::Block(invalid);
        f.meta.get(kNMax) = invalid;
    });
    rejects([](auto& f) {
        Mat3 tilted = Mat3::diagonal(12, 12, 12);
        tilted(0, 1) = 1;
        f.box = cpu::Box(tilted);
    });
    rejects([](auto& f) { f.span(kAtom_tag)[1] = tags[2]; });
    rejects([](auto& f) { f.span(kAtom_tag)[1] = 8; });
    rejects([](auto& f) { f.block("atoms").mark_unset("y"); });
    rejects([](auto& f) { f.block("atoms").erase("tag"); });
    rejects([](auto& f) { f.span(kAtom_z)[0] = std::numeric_limits<StorageReal>::infinity(); });
    rejects([](auto& f) { f.span(kAtom_x)[0] = 2; });
}

TEST(SitePairs, ResolveRejectsAmbiguousBoxesAndInvalidGhostRows)
{
    Triangle t;
    t.add_image();
    SitePairs resolver(tags, 2, 3);
    auto rejects = [&](auto change) {
        auto f = t.frame;
        change(f);
        EXPECT_THROW((void)resolver.resolve(f, t.pairs), std::invalid_argument);
    };
    rejects([](auto& f) { f.box = cpu::Box::orthorhombic(10, 8, 4); });
    rejects([](auto& f) { f.span(kAtom_x)[3] += .01; });
    rejects([](auto& f) { f.span(kAtom_z)[3] += 8; });
    rejects([](auto& f) { f.span(kAtom_tag)[3] = 8; });
    rejects([](auto& f) { f.copy_row(3, 0); });
    t.pairs.numneigh[3] = 1;
    t.pairs.firstneigh[3] = 1;
    t.pairs.numneigh[1] = 1;
    EXPECT_THROW((void)resolver.resolve(t.frame, t.pairs), std::invalid_argument);
}

TEST(SitePairs, ResolveKeepsPreviousResultAfterDuplicateOrCapacityFailure)
{
    Triangle t;
    SitePairs resolver(tags, 2.5, 2);
    const auto saved = resolver.resolve(t.frame, t.pairs);
    ASSERT_EQ(saved.size(), 2u);
    t.frame.span(kAtom_x)[1] = 2.25;
    auto duplicate = t.pairs;
    duplicate.numneigh = {1, 1, 1};
    duplicate.firstneigh = {2, 0, 1};
    duplicate.neighbors = {0, 0, 1};
    EXPECT_THROW((void)resolver.resolve(t.frame, duplicate), std::invalid_argument);
    EXPECT_EQ(saved[0].delta.x(), 2);
    EXPECT_EQ(saved[1].delta.x(), -1);
    t.frame.span(kAtom_x)[2] = 3;
    EXPECT_THROW((void)resolver.resolve(t.frame, t.pairs), std::invalid_argument);
    EXPECT_EQ(saved[0].delta.x(), 2);
    t.frame.span(kAtom_x)[2] = 4;
    const auto next = resolver.resolve(t.frame, t.pairs);
    ASSERT_EQ(next.size(), 2u);
    EXPECT_EQ(next[0].delta.x(), 1.75);
}

} // namespace
