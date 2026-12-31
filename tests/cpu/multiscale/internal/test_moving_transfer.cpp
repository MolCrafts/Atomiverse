/// @file tests/cpu/multiscale/internal/test_moving_transfer.cpp
/// @brief Transfer along projected and prescribed tracks over a moving surface.
#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/moving_transfer.h"
#include "extended_precision.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::moving_transfer;
using ATV::cpu::multiscale::internal::MovingFrame;
using ATV::cpu::multiscale::internal::prescribed_transfer;

struct Crossing
{
    Vec3 point, force;
    double rate;
    std::array<Vec3, 5> nodes;
    std::array<double, 5> temperatures{};

    explicit Crossing(double s)
        : point{0.75 - s / 2, 3. / 32 + s / 4, 2}, force{1 + s, 2 - s, 1 + 2 * s}, rate{2 * s - 1},
          nodes{{{0, 0, 0}, {1, s, 0}, {1, s - 1, 1 + s}, {0, -1, 0}, {0, 1, 0}}}
    {
        for (std::size_t i = 0; i < temperatures.size(); ++i)
            temperatures[i] = 300 + (1 + s) * i;
    }

    [[nodiscard]] MovingFrame view() const { return {{&point, 1}, {&force, 1}, {&rate, 1}, nodes, temperatures}; }
};

const std::vector<std::vector<int>> mixed{{0, 1, 4}, {0, 1, 2, 3}};

void expect_vector(const Vec3& actual, const Vec3& expected)
{
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(actual[d], expected[d], 1e-12);
}

TEST(MovingTransfer, MovingTransferIntegratesTwoPassesThroughTheSameEdge)
{
    // u = x, v = s x - y. Integrate (1-u+v,u,0,0,-v) outside [1/4,3/4]
    // and the bilinear row (1-u-v+uv,u-uv,uv,v-uv,0) inside it.
    const std::array weights{91, 95, 1, 1, 4};
    const std::array heat{639, -639, -1, 1, 0};
    const std::array<Vec3, 5> impulses{
        {{11559, 10281, 15838}, {10761, 12039, 13922}, {119, 121, 158}, {121, 119, 162}, {480, 480, 640}}};
    for (double sign : {1., -1.})
    {
        const Crossing a(sign > 0 ? 0 : 1);
        const Crossing b(sign > 0 ? 1 : 0);
        const double dt = sign > 0 ? 1 : 2.5;
        const auto result = moving_transfer(mixed, a.view(), b.view(), dt);
        ASSERT_EQ(result.gaps.size(), 1U);
        EXPECT_NEAR(result.gaps[0], 30601. / 15360, 1e-13);
        ASSERT_EQ(result.segments.size(), 3U);
        EXPECT_DOUBLE_EQ(result.segments[0].s1, 0.25);
        EXPECT_DOUBLE_EQ(result.segments[1].s1, 0.75);
        const auto& r = result.balance;
        EXPECT_EQ(r.events, 2U);
        EXPECT_EQ(r.loaded_events, 2U);
        ASSERT_EQ(r.weights.size(), weights.size());
        ASSERT_EQ(r.heat.size(), heat.size());
        ASSERT_EQ(r.impulse.size(), impulses.size());
        for (std::size_t i = 0; i < weights.size(); ++i)
        {
            EXPECT_NEAR(r.weights[i], weights[i] / 192., 1e-13);
            EXPECT_NEAR(r.heat[i], dt * heat[i] / 7680, 1e-13);
            expect_vector(r.impulse[i], impulses[i] * (dt / 15360));
        }
        expect_vector(r.surface_moment, Vec3{7181, -13902, 6800} * (dt / 15360));
        expect_vector(r.gap_moment, Vec3{-45901, 45902, 0} * (dt / 15360));
        expect_vector(r.kick_correction, Vec3{2, 4, 1} * (dt / 24));
        EXPECT_NEAR(r.nodal_work, sign * 2053 / 2560, 1e-12);
        EXPECT_NEAR(r.slip_work, sign * -4579 / 3840, 1e-12);
        EXPECT_NEAR(r.gap_work, sign * 119 / 7680, 1e-12);
        EXPECT_NEAR(r.work, sign * -3 / 8, 1e-12);
        // The total heat vanishes, but neither the nodal heat vector nor its temperature pairing does.
        EXPECT_NEAR(r.thermal_dual, -27 * dt / 2560, 1e-12);
    }
}

TEST(MovingTransfer, MovingTransferPreservesIndividualGapsAndAveragesRowsOnly)
{
    // Two stationary material points (barycentric rows 1,0,0 and 0,1/2,1/2)
    // on a translating triangle. Only the second point changes its vertical gap.
    const std::array<Vec3, 3> x{{{0, 0, 0}, {2, 0, 1}, {0, 2, 1}}};
    const std::array<Vec3, 3> y{{{1, 0, 2}, {3, 0, 3}, {1, 2, 3}}};
    const std::array<Vec3, 2> p{{{0, 0, -1}, {1, 1, 1}}};
    const std::array<Vec3, 2> q{{{1, 0, 1}, {2, 1, 5}}};
    const std::array<Vec3, 2> force{{{1, 2, 3}, {-1, -2, -3}}};
    const std::array rate{1., -1.};
    const std::array temperature{300., 320., 340.};
    const std::vector<std::vector<int>> faces{{0, 1, 2}};
    const auto result = moving_transfer(faces, {p, force, rate, x, temperature}, {q, force, rate, y, temperature}, 3);
    const auto& r = result.balance;
    ASSERT_EQ(result.gaps.size(), 2U);
    EXPECT_NEAR(result.gaps[0], -1, 1e-13);
    EXPECT_NEAR(result.gaps[1], 1, 1e-13);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_NEAR(r.weights[i], i == 0 ? 0.5 : 0.25, 1e-13);
        EXPECT_NEAR(r.heat[i], i == 0 ? 3. : -1.5, 1e-13);
        expect_vector(r.impulse[i], force[0] * (i == 0 ? 3. : -1.5));
    }
    EXPECT_NEAR(r.thermal_dual, -90, 1e-12);
    EXPECT_NEAR(r.nodal_work, 0, 1e-12);
    EXPECT_NEAR(r.slip_work, 0, 1e-12);
    EXPECT_NEAR(r.gap_work, -6, 1e-12);
    EXPECT_NEAR(r.work, -6, 1e-12);
}

TEST(MovingTransfer, MovingTransferPreservesWorkAndGapAfterTranslation)
{
    Crossing a(0);
    Crossing b(1);
    const Vec3 shift{4096, -512, 32};
    for (auto* frame : {&a, &b})
    {
        frame->point = frame->point + shift;
        for (auto& node : frame->nodes)
            node = node + shift;
    }
    const auto result = moving_transfer(mixed, a.view(), b.view(), 1);
    const auto& r = result.balance;
    expect_vector(r.surface_moment, Vec3{7181, -13902, 6800} / 15360 + shift.cross({1.5, 1.5, 2}));
    expect_vector(r.gap_moment, Vec3{-45901, 45902, 0} / 15360);
    EXPECT_NEAR(r.nodal_work, 2053. / 2560, 1e-12);
    EXPECT_NEAR(r.slip_work, -4579. / 3840, 1e-12);
    EXPECT_NEAR(r.gap_work, 119. / 7680, 1e-12);
}

TEST(MovingTransfer, MovingTransferCancelsOppositeLoadsBeforeScalingByTheGapOrTemperature)
{
    // The shape row is constant and both linear loads have zero mean.
    // Every nodal integral and each separate moment must vanish, even in a dense cloud.
    const std::vector<std::vector<int>> faces{{0, 1, 2}};
    const std::array<Vec3, 3> nodes{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    const std::array temperature{300., 300., 300.};
    for (std::size_t count : {1U, 1024U})
    {
        const double x = count == 1 ? 15. / 64 : 1. / 8;
        const double force = count == 1 ? 1e7 : 1e4;
        const double rate = count == 1 ? 1e8 : 1e4;
        const std::vector<Vec3> p(count, Vec3{x, 0, 4096});
        const std::vector<Vec3> f(count, Vec3{force, 0, 0});
        const std::vector<Vec3> g(count, Vec3{-force, 0, 0});
        const std::vector<double> q(count, rate);
        const std::vector<double> r(count, -rate);
        const auto result = moving_transfer(faces, {p, f, q, nodes, temperature}, {p, g, r, nodes, temperature}, 1);
        const auto& b = result.balance;
        expect_vector(b.surface_moment, Vec3::zeros());
        expect_vector(b.gap_moment, Vec3::zeros());
        EXPECT_NEAR(b.thermal_dual, 0, 1e-12);
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            expect_vector(b.impulse[i], Vec3::zeros());
            EXPECT_NEAR(b.heat[i], 0, 1e-12);
        }
    }
}

TEST(MovingTransfer, MovingTransferSeparatesRigidTranslationFromSlip)
{
    const std::vector<std::vector<int>> faces{{0, 1, 2}};
    const std::array<Vec3, 3> nodes{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    const Vec3 shift{1024, 1024, 1024};
    const std::array moved{nodes[0] + shift, nodes[1] + shift, nodes[2] + shift};
    const std::array p{Vec3{0.375, 0.25, 3}};
    const std::array q{p[0] + shift};
    const std::array force{Vec3{1e7, 1e7, 1e7}};
    const std::array rate{1e7};
    const std::array temperature{300., 300., 300.};
    const auto r =
        moving_transfer(faces, {p, force, rate, nodes, temperature}, {q, force, rate, moved, temperature}, 1);
    EXPECT_DOUBLE_EQ(r.balance.nodal_work, 30720000000.);
    EXPECT_DOUBLE_EQ(r.balance.work, 30720000000.);
    EXPECT_NEAR(r.balance.slip_work, 0, 1e-12);
    EXPECT_NEAR(r.balance.gap_work, 0, 1e-12);
}

TEST(MovingTransfer, MovingTransferPairsReversingHeatWithTheInterpolatedTemperature)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    const std::vector<std::vector<int>> faces{{0, 1, 2}};
    const std::array<Vec3, 3> nodes{{{0, 0, 0}, {1, 0, 8192}, {0, 1, 0}}};
    const std::array f{Vec3{0, 0, 1e7}};
    const std::array g{Vec3{0, 0, -1e7}};
    const std::array q{1e8};
    const std::array r{-1e8};
    const std::array a{300., 3000., 320.};
    const std::array b{1836., 440., 320.};
    for (double x : {0.17, 0.33, 0.375})
    {
        const std::array p{Vec3{x, 0, 0}};
        const auto result = moving_transfer(faces, {p, f, q, nodes, a}, {p, g, r, nodes, b}, 1);
        // The point and the steep ramp are stationary. At x=3/8 the two
        // temperature profiles interpolate to the same value, 1312.5.
        EXPECT_NEAR(result.balance.slip_work, 0, 1e-12);
        EXPECT_NEAR(result.balance.gap_work, 0, 1e-12);
        if (x == 0.375)
        {
            EXPECT_NEAR(result.balance.thermal_dual, 0, 1e-12);
        }
    }
}

TEST(MovingTransfer, MovingTransferCancelsReversingHeatAlongAnIsotherm)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // The path follows y = 7x. The temperature 300 + 2100x - 300y is constant.
    const std::array<Vec3, 3> x{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    const std::array p{Vec3{1. / 32, 7. / 32, 0}};
    const std::array q{Vec3{3. / 32, 21. / 32, 0}};
    const std::array f{Vec3::zeros()};
    const std::array t{300., 2400., 0.};
    const std::array left{1e8};
    const std::array right{-1e8};
    const std::vector<std::vector<int>> faces{{0, 1, 2}};
    const auto r = moving_transfer(faces, {p, f, left, x, t}, {q, f, right, x, t}, 1);
    EXPECT_NEAR(r.balance.thermal_dual, 0, 1e-12);
}

TEST(MovingTransfer, MovingTransferIntegratesBilinearWeightsAlongAnIsotherm)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // The temperature is 300 + 1500x - 300y on this square. Along y=5x the
    // temperature is constant while each corner weight is quadratic.
    const std::array<Vec3, 4> x{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}};
    const std::array p{Vec3{3. / 32, 15. / 32, 0}};
    const std::array q{Vec3{1. / 8, 5. / 8, 0}};
    const std::array f{Vec3::zeros()};
    const std::array t{300., 1800., 1500., 0.};
    const std::array left{1e8};
    const std::array right{-1e8};
    const std::vector<std::vector<int>> faces{{0, 1, 2, 3}};
    const auto r = moving_transfer(faces, {p, f, left, x, t}, {q, f, right, x, t}, 1);
    EXPECT_NEAR(r.balance.thermal_dual, 0, 1e-12);
}

TEST(MovingTransfer, MovingTransferRejectsInvalidDurationsAndOverflow)
{
    Crossing a(0);
    Crossing b(1);
    for (double dt : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)moving_transfer(mixed, a.view(), b.view(), dt), std::invalid_argument);
    a.rate = b.rate = std::numeric_limits<double>::max() / 2;
    EXPECT_THROW((void)moving_transfer(mixed, a.view(), b.view(), 1), std::invalid_argument);
    a.rate = b.rate = 0;
    a.force = b.force = Vec3{std::numeric_limits<double>::max(), 0, 0};
    EXPECT_THROW((void)moving_transfer(mixed, a.view(), b.view(), 8), std::invalid_argument);
}

const std::vector<std::vector<int>> curved_faces{{0, 1, 2, 3}, {2, 1, 4}};
const std::array<std::size_t, 1> quad{0}, tri{1};

Crossing prescribed_frame(double t, const Vec3& point, const Vec3& shift = Vec3::zeros())
{
    Crossing frame(t); // Same linear force, heat rate and nodal temperatures as the projected track.
    frame.point = point + shift;
    frame.nodes = {{{t, 0, 0}, {3 + t, 0, 0}, {2 + t, 2, 1 + t}, {t, 2, 0}, {4 + t, 1, 2}}};
    for (auto& node : frame.nodes)
        node = node + shift;
    return frame;
}

TEST(MovingTransfer, PrescribedTransferIntegratesCurvedTracksAcrossAMixedEdge)
{
    // Integrate Q1 at u=(1+t)/2, v=(1+t)/4, then P1 with local weights
    // ((3-t)/4,(3-t)/4,(t-1)/2). In the first interval p_z=(1+t)^3/8,
    // so both p cross f and the temperature-rate pairing have quartic terms.
    const std::array<Vec3, 5> quad_impulse{{{21, 27, 26}, {67, 65, 90}, {45, 39, 62}, {11, 13, 14}, {0, 0, 0}}};
    const std::array<Vec3, 5> tri_impulse{{{0, 0, 0}, {22, 5, 35}, {22, 5, 35}, {0, 0, 0}, {16, 2, 26}}};
    const std::array quad_weights{4, 11, 7, 2, 0};
    const std::array tri_weights{0, 3, 3, 0, 2};
    const std::array quad_heat{-3, 1, 3, -1, 0};
    const std::array tri_heat{0, 17, 17, 0, 14};
    const auto check = [&](double dt, const Vec3& shift, bool reverse) {
        SCOPED_TRACE(::testing::Message() << "dt=" << dt << ", reverse=" << reverse);
        const auto a = prescribed_frame(0, {11. / 8, 0.5, 1. / 8}, shift);
        const auto b = prescribed_frame(1, {3.5, 1, 1}, shift);
        const auto c = prescribed_frame(2, {5.25, 1, 1.75}, shift);
        const auto q = reverse ? prescribed_transfer(curved_faces, b.view(), a.view(), quad, dt, tri)
                               : prescribed_transfer(curved_faces, a.view(), b.view(), quad, dt);
        const auto t = reverse ? prescribed_transfer(curved_faces, c.view(), b.view(), tri, dt)
                               : prescribed_transfer(curved_faces, b.view(), c.view(), tri, dt, quad);
        for (const auto* r : {&q, &t})
        {
            ASSERT_EQ(r->impulse.size(), quad_impulse.size());
            ASSERT_EQ(r->heat.size(), quad_impulse.size());
            ASSERT_EQ(r->weights.size(), quad_impulse.size());
            EXPECT_EQ(r->events, 0U);
            EXPECT_EQ(r->loaded_events, 0U);
            EXPECT_DOUBLE_EQ(r->gap_work, 0);
            expect_vector(r->gap_moment, Vec3::zeros());
        }
        for (std::size_t i = 0; i < quad_impulse.size(); ++i)
        {
            expect_vector(q.impulse[i], quad_impulse[i] * (dt / 96));
            expect_vector(t.impulse[i], tri_impulse[i] * (dt / 24));
            EXPECT_NEAR(q.weights[i], quad_weights[i] / 24., 1e-13);
            EXPECT_NEAR(t.weights[i], tri_weights[i] / 8., 1e-13);
            EXPECT_NEAR(q.heat[i], dt * quad_heat[i] / 48, 1e-13);
            EXPECT_NEAR(t.heat[i], dt * tri_heat[i] / 24, 1e-13);
        }
        expect_vector(q.surface_moment, (Vec3{457, -2158, 1125} / 480 + shift.cross({1.5, 1.5, 2})) * dt);
        expect_vector(t.surface_moment, (Vec3{161, -681, -22} / 48 + shift.cross({2.5, 0.5, 4})) * dt);
        expect_vector(q.kick_correction, Vec3{83, -182, -225} * (dt / 480));
        expect_vector(t.kick_correction, Vec3{7, -27, -14} * (dt / 48));
        const double sign = reverse ? -1 : 1;
        EXPECT_NEAR(q.nodal_work, sign * 103 / 48, 1e-12);
        EXPECT_NEAR(q.slip_work, sign * 89 / 24, 1e-12);
        EXPECT_NEAR(q.work, sign * 281 / 48, 1e-12);
        EXPECT_NEAR(t.nodal_work, sign * 95 / 24, 1e-12);
        EXPECT_NEAR(t.slip_work, sign * 10 / 3, 1e-12);
        EXPECT_NEAR(t.work, sign * 175 / 24, 1e-12);
        EXPECT_NEAR(q.thermal_dual, dt * 27 / 80, 1e-12);
        EXPECT_NEAR(t.thermal_dual, dt * 14681 / 24, 1e-12);
    };
    check(1, Vec3::zeros(), false);
    check(2.5, {512, -128, 32}, false);
    check(1, Vec3::zeros(), true);
}

TEST(MovingTransfer, PrescribedTransferAveragesOnlyWeightsUnderOppositeLoads)
{
    // Two material points at 1/4 and 3/4 of a vertical square's diagonal.
    // Opposite loads leave a pure couple and a nonzero thermal pairing.
    const std::vector<std::vector<int>> faces{{0, 1, 2, 3}};
    const std::array<std::size_t, 2> owners{0, 0};
    const std::array<Vec3, 4> x{{{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}}};
    const std::array<Vec3, 2> p{{{0, 0.25, 0.25}, {0, 0.75, 0.75}}};
    const std::array<Vec3, 2> f{{{1e7, 0, 0}, {-1e7, 0, 0}}};
    const std::array rate{1e8, -1e8};
    const std::array temperature{300., 310., 320., 330.};
    const MovingFrame frame{p, f, rate, x, temperature};
    const auto r = prescribed_transfer(faces, frame, frame, owners, 1);
    const std::array weights{5, 3, 5, 3};
    const std::array difference{1, 0, -1, 0};
    ASSERT_EQ(r.weights.size(), x.size());
    ASSERT_EQ(r.heat.size(), x.size());
    ASSERT_EQ(r.impulse.size(), x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        EXPECT_NEAR(r.weights[i], weights[i] / 16., 1e-13);
        EXPECT_DOUBLE_EQ(r.heat[i], 5e7 * difference[i]);
        expect_vector(r.impulse[i], {5e6 * difference[i], 0, 0});
    }
    expect_vector(r.surface_moment, {0, -5e6, 5e6});
    EXPECT_DOUBLE_EQ(r.thermal_dual, -1e9);
    EXPECT_DOUBLE_EQ(r.work, 0);
}

TEST(MovingTransfer, PrescribedTransferCancelsReversingHeatOnACurvedIsotherm)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // The Q1 temperature 3000 + 1500u - 3000v is constant along u = 2v.
    auto a = prescribed_frame(0, {11. / 8, 0.5, 1. / 8});
    auto b = prescribed_frame(1, {3.5, 1, 1});
    a.temperatures = b.temperatures = {3000, 4500, 1500, 0, 300};
    a.rate = 1e8;
    b.rate = -1e8;
    const auto r = prescribed_transfer(curved_faces, a.view(), b.view(), quad, 1);
    ASSERT_EQ(r.heat.size(), a.nodes.size());
    EXPECT_DOUBLE_EQ(r.heat[0], 6250000.);
    EXPECT_DOUBLE_EQ(r.heat[2], -6250000.);
    EXPECT_NEAR(r.thermal_dual, 0, 1e-12);
}

TEST(MovingTransfer, PrescribedTransferRejectsInvalidStepsAndOverflow)
{
    auto a = prescribed_frame(0, {11. / 8, 0.5, 1. / 8});
    auto b = prescribed_frame(1, {3.5, 1, 1});
    for (double dt : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)prescribed_transfer(curved_faces, a.view(), b.view(), quad, dt), std::invalid_argument);
    EXPECT_THROW((void)prescribed_transfer(curved_faces, a.view(), b.view(), tri, 1), std::invalid_argument);
    EXPECT_THROW((void)prescribed_transfer(curved_faces, a.view(), b.view(), quad, 1, tri), std::invalid_argument);
    a.rate = b.rate = std::numeric_limits<double>::max() / 2;
    EXPECT_THROW((void)prescribed_transfer(curved_faces, a.view(), b.view(), quad, 1), std::invalid_argument);
    a.rate = b.rate = 0;
    a.force = b.force = Vec3{std::numeric_limits<double>::max(), 0, 0};
    EXPECT_THROW((void)prescribed_transfer(curved_faces, a.view(), b.view(), quad, 8), std::invalid_argument);
}
} // namespace
