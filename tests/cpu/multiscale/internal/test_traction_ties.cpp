/// @file tests/cpu/multiscale/internal/test_traction_ties.cpp
/// @brief Distributed attachments on a tilted square with interleaved volume nodes.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/internal/traction_ties.h"

namespace
{
using namespace ATV;
using cpu::fem::kNodePosition;
using cpu::multiscale::internal::add_traction_ties;

constexpr TagInt large = std::numeric_limits<TagInt>::max();
constexpr std::array<TagInt, 3> tags{large, 11, 0};
constexpr std::array rows{4, 0, 6, 2};
const std::vector<std::vector<int>> faces{{4, 0, 6}, {2, 6, 4}};

// An orthonormal pair multiplied by three, with normal (-2,-1,2)/3.
Vec3 site(double x, double y) { return Vec3{5, -3, 2} + Vec3{1, 2, 2} * x + Vec3{-2, 2, -1} * y; }

const std::array points{site(.5, .5), site(.75, .25), site(0, 0)};

cpu::Frame square()
{
    cpu::Frame f(4);
    constexpr std::array<TagInt, 4> order{0, 19, large, 11};
    for (int i = 0; i < 4; ++i)
        f.span(kAtom_tag)[i] = order[i];
    f.blocks.emplace("nodes", cpu::Block(7));
    const std::array vertices{site(0, 0), site(1, 0), site(1, 1), site(0, 1)};
    for (int d = 0; d < 3; ++d)
    {
        const auto key = kNodePosition[d];
        f.block("nodes").insert(key.key, {.dtype = key.dtype});
        for (int i = 0; i < 4; ++i)
            f.span(key)[rows[i]] = vertices[i][d];
    }
    return f;
}

TEST(TractionTies, AddTractionTiesPreservesSignedRowsAndSelectedTags)
{
    auto f = square();
    f.set_capacity(12);
    constexpr std::array<TagInt, 4> order{large, 0, 11, 19};
    ASSERT_TRUE(f.restore_import_order(order.data(), 4));
    f.release_tag_index();
    add_traction_ties(f, faces, tags, points, .5);
    // For side 3 and length 1/2 the correction to a point row h is
    // -(h0-2h1+h2-2h3) (1,-1,1,-1) / 12, the only zero-moment direction.
    EXPECT_EQ(f.block("ties").rows(), 3);
    const auto node = f.span(cpu::kTieNodes);
    const auto weight = f.span(cpu::kTieWeights);
    ASSERT_EQ(node.cols(), 4);
    ASSERT_EQ(weight.cols(), 4);
    constexpr int numerator[3][4]{{10, 2, 10, 2}, {7, 11, 7, -1}, {22, 2, -2, 2}};
    constexpr std::array corner{1, 3, 0, 2};
    for (int t = 0; t < 3; ++t)
    {
        EXPECT_EQ(f.span(cpu::kTieAtom)[t], tags[t]);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_EQ(node(t, i), rows[corner[i]]);
            EXPECT_NEAR(weight(t, i), numerator[t][corner[i]] / 24., 1e-12);
        }
    }
    EXPECT_EQ(f.span(kAtom_tag)[3], 19);
    EXPECT_TRUE(f.meta.get(cpu::kTagIndex).empty());
}

TEST(TractionTies, AddTractionTiesBalancesForcesMomentsAndVirtualWork)
{
    auto f = square();
    add_traction_ties(f, faces, tags, points, .5);
    const auto node = f.span(cpu::kTieNodes);
    const auto weight = f.span(cpu::kTieWeights);
    const std::array forces{Vec3{1, 2, 3}, Vec3{-3, 1, 7}, Vec3{4, -2, 1}};
    std::array<Vec3, 7> loads{};
    std::array<Vec3, 7> motion{};
    loads.fill(Vec3::zeros());
    for (int n = 0; n < 7; ++n)
        motion[n] = {.1 * n * n, 1. / (2 + n), 3. - n};
    Vec3 force = Vec3::zeros();
    Vec3 moment = Vec3::zeros();
    double work = 0;
    for (int t = 0; t < 3; ++t)
    {
        Vec3 displacement = Vec3::zeros();
        for (int j = 0; j < node.cols(); ++j)
        {
            const int n = node(t, j);
            loads[n] = loads[n] - forces[t] * weight(t, j);
            displacement = displacement + motion[n] * weight(t, j);
        }
        force = force + forces[t];
        moment = moment + points[t].cross(forces[t]);
        work += forces[t].dot(displacement);
    }
    for (int n = 0; n < 7; ++n)
    {
        const Vec3 x{f.span(kNodePosition[0])[n], f.span(kNodePosition[1])[n], f.span(kNodePosition[2])[n]};
        force = force + loads[n];
        moment = moment + x.cross(loads[n]);
        work += motion[n].dot(loads[n]);
        if (n % 2)
        {
            EXPECT_EQ(loads[n].norm(), 0);
        }
    }
    EXPECT_LT(force.norm(), 1e-12);
    EXPECT_LT(moment.norm(), 1e-11);
    EXPECT_NEAR(work, 0, 1e-12);
}

TEST(TractionTies, AddTractionTiesRejectsMissingOrAmbiguousAtomsAndInvalidFrames)
{
    const auto reject = [](auto edit) {
        auto f = square();
        edit(f);
        EXPECT_THROW(add_traction_ties(f, faces, tags, points, .5), std::invalid_argument);
        EXPECT_FALSE(f.blocks.contains("ties"));
    };
    reject([](auto& f) { f.span(kAtom_tag)[1] = large; });
    reject([](auto& f) { f.span(kAtom_tag)[1] = -1; });
    reject([](auto& f) { f.span(kAtom_tag)[3] = 23; });
    reject([](auto& f) { f.block("atoms").mark_unset("tag"); });
    reject([](auto& f) { f.block("atoms").restride("tag", 2); });
    reject([](auto& f) {
        f.set_nlocal(3);
        f.set_nghost(1);
    });
    reject([](auto& f) { f.meta = {}; });
    reject([](auto& f) { f.box = cpu::Box::cubic(20); });
    reject([](auto& f) { f.blocks.erase("nodes"); });
    reject([](auto& f) { f.block("nodes").erase("x"); });
    reject([](auto& f) { f.block("nodes").restride("y", 2); });
    reject([](auto& f) { f.block("nodes").mark_unset("z"); });
    reject([](auto& f) { f.span(kNodePosition[0])[4] = std::numeric_limits<double>::infinity(); });
}

TEST(TractionTies, AddTractionTiesResolvesAnExactEdgeOfANarrowInclinedPatchInAnyOrder)
{
    // Orthogonal integer vectors of length 127. The edge site and all four
    // corners are exact in binary, even at this aspect ratio.
    const Vec3 u{69, -42, -98};
    const Vec3 v{98, -21, 78};
    constexpr double width = 1. / 8192;
    const std::array corners{Vec3::zeros(), u, u + v * width, v * width};
    const std::array edge{u * .875};
    const std::array outside{edge[0] - v * 1e-10};
    const std::array one{large};
    // The gradient term in the single moment-free direction scales with
    // the mean inverse squared side length times the squared filter length.
    constexpr double s = (1 + width * width) / 128;
    constexpr double c = (12 * .875 - 6 * .125) * s / (1 + 36 * s);
    constexpr std::array expected{.125 + c, .875 - c, c, -c};
    std::array order{0, 1, 2, 3};
    do
    {
        auto f = square();
        for (int i = 0; i < 4; ++i)
        {
            for (int d = 0; d < 3; ++d)
                f.span(kNodePosition[d])[order[i]] = corners[i][d];
        }
        const std::vector<std::vector<int>> patch{{order[0], order[1], order[2]}, {order[2], order[3], order[0]}};
        constexpr double length = 127 * width / 8;
        EXPECT_THROW(add_traction_ties(f, patch, one, outside, length), std::invalid_argument);
        ASSERT_FALSE(f.blocks.contains("ties"));
        ASSERT_NO_THROW(add_traction_ties(f, patch, one, edge, length));
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(f.span(cpu::kTieWeights)(0, order[i]), expected[i], 1e-10);
    } while (std::ranges::next_permutation(order).found);
}

TEST(TractionTies, AddTractionTiesRejectsAHiddenMomentErrorAtADistantOrigin)
{
    auto f = square();
    // At 2^50 a unit sum error of 2^-54 causes a 1/16 moment defect.
    // Direct interpolation in double can round back to the input site.
    const std::vector<std::vector<int>> patch{{0, 1, 2}, {0, 2, 3}};
    const std::array one{large};
    for (int i = 0; i < 4; ++i)
    {
        f.span(kNodePosition[0])[i] = i == 1 || i == 2 ? 1 : 0;
        f.span(kNodePosition[1])[i] = i >= 2 ? 1 : 0;
        f.span(kNodePosition[2])[i] = 0x1p50;
    }
    const std::array far{Vec3{0, 0, 0x1p50}};
    EXPECT_THROW(add_traction_ties(f, patch, one, far, 1. / 6), std::invalid_argument);
    EXPECT_FALSE(f.blocks.contains("ties"));
    for (int i = 0; i < 4; ++i)
        f.span(kNodePosition[2])[i] = 100;
    const std::array near{Vec3{0, 0, 100}};
    EXPECT_NO_THROW(add_traction_ties(f, patch, one, near, 1. / 6));
}

TEST(TractionTies, AddTractionTiesRejectsUnrepresentableInterpolationInFrameCoordinates)
{
    auto f = square();
    const double z = .99 * std::numeric_limits<double>::max();
    for (int i = 0; i < 4; ++i)
    {
        f.span(kNodePosition[0])[i] = i == 1 || i == 2 ? 1 : 0;
        f.span(kNodePosition[1])[i] = i >= 2 ? 1 : 0;
        f.span(kNodePosition[2])[i] = z;
    }
    // On the constant-z patch the first three weights add up to 25/24.
    // The intermediate sum already overflows before the negative contribution.
    const std::vector<std::vector<int>> patch{{0, 1, 2}, {0, 2, 3}};
    const std::array one{large};
    const std::array location{Vec3{.75, .25, z}};
    EXPECT_THROW(add_traction_ties(f, patch, one, location, 1. / 6), std::invalid_argument);
    EXPECT_FALSE(f.blocks.contains("ties"));
}

TEST(TractionTies, AddTractionTiesRetriesFailuresAndPreservesExistingTies)
{
    auto f = square();
    auto repeated = tags;
    repeated[0] = repeated[1];
    EXPECT_THROW(add_traction_ties(f, faces, repeated, points, .5), std::invalid_argument);
    EXPECT_THROW(add_traction_ties(f, faces, {}, {}, .5), std::invalid_argument);
    EXPECT_THROW(add_traction_ties(f, faces, tags, {}, .5), std::invalid_argument);
    EXPECT_THROW(add_traction_ties(f, faces, tags, points, 0), std::invalid_argument);
    EXPECT_THROW(add_traction_ties(f, {}, tags, points, .5), std::invalid_argument);
    auto outside = points;
    outside.back() = site(2, 1);
    EXPECT_THROW(add_traction_ties(f, faces, tags, outside, .5), std::invalid_argument);
    EXPECT_FALSE(f.blocks.contains("ties"));
    add_traction_ties(f, faces, tags, points, .5);
    const auto before = f;
    EXPECT_THROW(add_traction_ties(f, faces, tags, points, .25), std::invalid_argument);
    for (int t = 0; t < 3; ++t)
    {
        EXPECT_EQ(f.span(cpu::kTieAtom)[t], before.span(cpu::kTieAtom)[t]);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_EQ(f.span(cpu::kTieNodes)(t, i), before.span(cpu::kTieNodes)(t, i));
            EXPECT_EQ(f.span(cpu::kTieWeights)(t, i), before.span(cpu::kTieWeights)(t, i));
        }
    }
}
} // namespace
