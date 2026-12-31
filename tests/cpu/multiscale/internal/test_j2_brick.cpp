/// @file tests/cpu/multiscale/internal/test_j2_brick.cpp
/// @brief Analytical fields and virtual work on a single solid.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/internal/j2_brick.h"
#include "extended_precision.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::J2Brick;
using ATV::cpu::multiscale::internal::J2Energy;
using ATV::cpu::multiscale::internal::J2History;
using ATV::cpu::multiscale::internal::J2Increment;
using Corners = std::array<Vec3, 8>;
const Corners kUnit{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};

TEST(J2Brick, ConstructorRejectsCollapsedInvertedAndUnresolvedCells)
{
    for (double z : {0., -0.01, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        auto nodes = kUnit;
        nodes[6].z() = z;
        EXPECT_THROW((void)J2Brick(nodes), std::invalid_argument);
    }
    // det J = (1 - 4x)^2 - x^2/4. The corners and quadrature points miss the fold at x = 1/4.
    const Corners folded{
        {{0, 0, 0}, {1, 0, 0}, {1, -3, .5}, {0, 1, 0}, {0, 0, 1}, {1, .5, -3}, {1, -2.5, -2.5}, {0, 1, 1}}};
    EXPECT_THROW((void)J2Brick(folded), std::invalid_argument);
    auto small = kUnit;
    for (auto& node : small)
        node = node * 0x1p-350;
    EXPECT_THROW((void)J2Brick(small), std::invalid_argument);
}

TEST(J2Brick, TrialPreservesThreeShearsAndTheirVirtualWorkFarFromTheOrigin)
{
    // E = 8, nu = 0. The three engineering shears (xy, xz, yz) give stresses (1/8, 1/4, 1/2).
    Corners nodes{};
    Corners before{};
    Corners after{};
    for (int a = 0; a < 8; ++a)
    {
        const auto& p = kUnit[a];
        nodes[a] = p + Vec3{0x1p49, -0x1p46, 0x1p50};
        before[a] = {0x1p41, -0x1p44, 0x1p39};
        after[a] = before[a] + Vec3{p.y() / 32 + p.z() / 16, p.z() / 8, 0};
    }
    const auto cell = J2Brick(nodes).trial(J2Increment(8, 0, 10, 4), before, after, {}, 0.5);
    double work = 0;
    for (int a = 0; a < 8; ++a)
    {
        // Each corner takes a quarter of each incident face load, scaled by one half.
        const auto n = kUnit[a] * 2 - Vec3{1, 1, 1};
        const auto& force = cell.force[a];
        EXPECT_NEAR(force.x(), -(n.y() + 2 * n.z()) / 64, 1e-15);
        EXPECT_NEAR(force.y(), -(n.x() + 4 * n.z()) / 64, 1e-15);
        EXPECT_NEAR(force.z(), -(2 * n.x() + 4 * n.y()) / 64, 1e-15);
        work -= force.dot(after[a] - before[a]);
    }
    EXPECT_NEAR(work, 21. / 512, 1e-15);
    EXPECT_NEAR(cell.energy.work, work, 1e-15);
    EXPECT_NEAR(cell.energy.elastic, 21. / 1024, 1e-15);
    EXPECT_EQ(cell.energy.yield_loss, 0);
}

TEST(J2Brick, TrialLocatesPointsByIncreasingXThenYThenZ)
{
    // u_x = xyz/16 has three independent derivatives reproduced exactly by trilinear interpolation.
    Corners u{};
    u[6].x() = 1. / 16;
    const auto cell = J2Brick(kUnit).trial(J2Increment(8, 0, 10, 4), {}, u, {}, 1);
    const auto coordinate = [](int bit) { return (1 + (2 * bit - 1) / std::numbers::sqrt3) / 2; };
    for (int q = 0; q < 8; ++q)
    {
        const double x = coordinate(q % 2);
        const double y = coordinate(q / 2 % 2);
        const double z = coordinate(q / 4);
        const auto& stress = cell.points[q].stress;
        EXPECT_NEAR(stress[0], y * z / 2, 1e-15);
        EXPECT_NEAR(stress[3], x * z / 4, 1e-15);
        EXPECT_NEAR(stress[5], x * y / 4, 1e-15);
    }
}

TEST(J2Brick, TrialIntegratesUnweightedPlasticPointsOnATaperedCell)
{
    // z = (1+x/2)t gives volume 5/4. Under axial strain 1/128, q_trial = 1/16 and
    // delta alpha = (1/16 - 1/32)/(3*4 + 4) = 1/512. The lateral plastic strains are -1/1024.
    auto nodes = kUnit;
    Corners u{};
    for (int a = 0; a < 8; ++a)
    {
        nodes[a].z() *= 1 + nodes[a].x() / 2;
        u[a].x() = nodes[a].x() / 128;
    }
    const auto cell = J2Brick(nodes).trial(J2Increment(8, 0, 1. / 32, 4), {}, u, {}, 0.5);
    for (const auto& point : cell.points)
    {
        EXPECT_NEAR(point.history.alpha, 1. / 512, 1e-16);
        EXPECT_NEAR(point.history.plastic[1], -1. / 1024, 1e-16);
        EXPECT_NEAR(point.stress[0], 3. / 64, 1e-15);
        EXPECT_NEAR(point.stress[2], 1. / 128, 1e-15);
        EXPECT_NEAR(point.energy.work, 3. / 8192, 1e-17);
    }
    // At zero initial strain the two remainders equal the stored energies.
    constexpr double scale = (5. / 8) / 131072;
    EXPECT_NEAR(cell.energy.elastic, 19 * scale, 1e-17);
    EXPECT_NEAR(cell.energy.hardening, scale, 1e-17);
    EXPECT_NEAR(cell.energy.yield_loss, 8 * scale, 1e-17);
    EXPECT_NEAR(cell.energy.elastic_remainder, 19 * scale, 1e-17);
    EXPECT_NEAR(cell.energy.hardening_remainder, scale, 1e-17);
    EXPECT_NEAR(cell.energy.work, 48 * scale, 1e-17);
}

TEST(J2Brick, TrialLeavesRigidTranslationAndInfinitesimalRotationStressFree)
{
    Corners motion{};
    for (int a = 0; a < 8; ++a)
        motion[a] = {7 - kUnit[a].y() / 64, 8 + kUnit[a].x() / 64, 11};
    const auto cell = J2Brick(kUnit).trial(J2Increment(8, 0, 1, 4), {}, motion, {}, 1);
    for (const auto& force : cell.force)
        EXPECT_NEAR(force.norm(), 0, 1e-15);
    EXPECT_NEAR(cell.energy.elastic, 0, 1e-30);
}

TEST(J2Brick, TrialKeepsEachAcceptedHistoryWhenAnAlternativeIsDiscarded)
{
    const J2Brick brick(kUnit);
    const J2Increment material(8, 0, 1. / 32, 4);
    std::array<J2History, 8> accepted{};
    Corners load{};
    for (int i = 0; i < 8; ++i)
    {
        const double p = (i + 1) / 65536.;
        accepted[i] = {{p, -p / 2, -p / 2, 0, 0, 0}, p};
        load[i].x() = kUnit[i].x() / 128;
    }
    const auto discarded = brick.trial(material, {}, load, accepted, 0);
    for (const auto& force : discarded.force)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(force[d], 0);
    }
    for (const auto term : {&J2Energy::elastic, &J2Energy::hardening, &J2Energy::yield_loss,
                            &J2Energy::elastic_remainder, &J2Energy::hardening_remainder, &J2Energy::work})
        EXPECT_EQ(discarded.energy.*term, 0);
    const auto retained = brick.trial(material, {}, {}, accepted, 1);
    for (int q = 0; q < 8; ++q)
    {
        const double p = (q + 1) / 65536.;
        EXPECT_GT(discarded.points[q].history.alpha, p);
        EXPECT_GT(discarded.points[q].energy.yield_loss, 0);
        EXPECT_EQ(accepted[q].alpha, p);
        EXPECT_EQ(retained.points[q].history.alpha, p);
        EXPECT_NEAR(retained.points[q].stress[0], -8 * p, 1e-17);
    }
    EXPECT_EQ(retained.energy.work, 0);
}

TEST(J2Brick, TrialRejectsInvalidInputsEvenAtZeroWeight)
{
    const J2Brick brick(kUnit);
    const J2Increment material(8, 0, 1, 4);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    for (double weight : {-0.01, 1.0001, std::numeric_limits<double>::infinity(), nan})
        EXPECT_THROW((void)brick.trial(material, {}, {}, {}, weight), std::invalid_argument);
    std::array<J2History, 8> history{};
    history.back().alpha = -1;
    EXPECT_THROW((void)brick.trial(material, {}, {}, history, 0), std::invalid_argument);
    Corners bad{};
    bad[0].z() = nan;
    EXPECT_THROW((void)brick.trial(material, bad, {}, {}, 0), std::invalid_argument);
    EXPECT_THROW((void)brick.trial(material, {}, bad, {}, 0), std::invalid_argument);
}

TEST(J2Brick, TrialRejectsUnrepresentableCellResults)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    Corners u{};
    for (int a = 0; a < 8; ++a)
        u[a].x() = kUnit[a].x() / 128;
    EXPECT_THROW(
        (void)J2Brick(kUnit).trial(J2Increment(8, 0, 10, 4), {}, u, {}, std::numeric_limits<double>::denorm_min()),
        std::invalid_argument);
    // Pointwise elastic energy is 2^55, total volume is 2^990. Forces still fit.
    auto large = kUnit;
    for (int a = 0; a < 8; ++a)
    {
        large[a] = large[a] * 0x1p330;
        u[a].x() = large[a].x() / 128;
    }
    const J2Brick brick(large);
    EXPECT_THROW((void)brick.trial(J2Increment(0x1p70, 0, 0x1p80, 4), {}, u, {}, 1), std::invalid_argument);
}

} // namespace
