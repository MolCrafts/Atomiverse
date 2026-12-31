/// @file tests/cpu/multiscale/internal/test_moving_moments.cpp
/// @brief Analytic vertical projections on moving P1 and Q1 faces.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/internal/moving_moments.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::moving_moments;
using ATV::cpu::multiscale::internal::polynomial_moments;
using Row = std::array<long double, 4>;

void expect_row(const Row& actual, const Row& expected)
{
    for (std::size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], expected[i], 1e-12);
}

TEST(MovingMoments, MovingMomentsIntegratesInFullStepTimeOnAnInteriorInterval)
{
    // On [1/4,3/4], u = 3/4 - s/2 and v = s u - (3/32 + s/4).
    // Integrate the four Q1 polynomials times 1, s, s² and the gap 2 - (1+s)uv.
    const std::array<Vec3, 4> a{{{0, 0, 0}, {1, 0, 0}, {1, -1, 1}, {0, -1, 0}}};
    const std::array<Vec3, 4> b{{{0, 0, 0}, {1, 1, 0}, {1, 0, 2}, {0, -1, 0}}};
    const auto m = moving_moments(a, b, {0.75, 3.0 / 32, 2}, {0.25, 11.0 / 32, 2}, 0.25, 0.75);
    expect_row(m.m0, {47.0 / 192, 47.0 / 192, 1.0 / 192, 1.0 / 192});
    expect_row(m.m1, {653.0 / 5120, 1801.0 / 15360, 13.0 / 5120, 41.0 / 15360});
    expect_row(m.m2, {183.0 / 2560, 47.0 / 768, 1.0 / 768, 11.0 / 7680});
    EXPECT_NEAR(m.gap, 15241.0 / 15360, 1e-10);
    EXPECT_EQ(m.begin, Row{});
    EXPECT_EQ(m.end, Row{});
}

TEST(MovingMoments, MovingMomentsRecoversThePositiveJacobianRootAndEndpointRows)
{
    // A translated bilinear diagonal satisfies s = u + u² with v = u.
    // Integrating u² = s + (1 - sqrt(1+4s))/2 gives (13 - 5 sqrt(5))/12.
    const std::array<Vec3, 4> q{{{4096, -512, 0}, {4097, -512, 0}, {4098, -510, 1}, {4096, -511, 0}}};
    const Vec3& p0 = q[0];
    const Vec3 p1{4097, -511, 0};
    const long double v = (std::sqrt(5.0L) - 1) / 2;
    const long double m = (13 - 5 * std::sqrt(5.0L)) / 12;
    const auto forward = moving_moments(q, q, p0, p1, 0, 1);
    expect_row(forward.begin, {1, 0, 0, 0});
    expect_row(forward.end, {(1 - v) * (1 - v), v * (1 - v), v * v, v * (1 - v)});
    expect_row(forward.m0, {3 * m, 0.5L - 2 * m, m, 0.5L - 2 * m});
    EXPECT_NEAR(forward.gap, -m, 1e-10);
    const std::array reversed{q[3], q[2], q[1], q[0]};
    const auto backward = moving_moments(reversed, reversed, p1, p0, 0, 1);
    expect_row(backward.m0, {0.5L - 2 * m, m, 0.5L - 2 * m, 3 * m});
    expect_row(backward.end, {0, 0, 0, 1});
    EXPECT_NEAR(backward.gap, -m, 1e-10);
}

TEST(MovingMoments, MovingMomentsResolvesThinFacesAcrossTwoOrientations)
{
    // Treat each binary64 input as a rational. For the triangle v=(y-ax)/(b-a).
    // For the quad solve (b-a+(c-a-b)(x-v))v = y-ax on [0,x] by 160 rational bisections.
    constexpr double a = 0x1.75c28f5c28f5cp-1;
    constexpr double b = 0x1.75c28f5de0c3cp-1;
    constexpr double c = 0x1.75c28f5d2059ap+0;
    const Vec3 p{0.7, 0x1.05a1cac107037p-1, 0};
    const std::array<Vec3, 3> tri{{{0, 0, 0}, {1, a, 0}, {1, b, 100}}};
    const auto t = moving_moments(tri, tri, p, p, 0, 1);
    expect_row(t.m0, {0.3, 0.3999997268851585, 0.30000027311484145, 0});
    EXPECT_NEAR(t.gap, -30.000027311484146, 1e-10);
    const std::array<Vec3, 4> quad{{tri[2], {2, c, 100}, tri[1], tri[0]}};
    const auto q = moving_moments(quad, quad, p, p, 0, 1);
    expect_row(q.m0, {0.16690987787204847, 0.11830257354914933, 0.2964849750296528, 0.4183025735491494});
    EXPECT_NEAR(q.gap, -28.521245142119778, 1e-10);
}

TEST(MovingMoments, MovingMomentsCapturesANarrowPeakBetweenQuadraturePoints)
{
    // For t = s - 1/2 and J = t²+e², v = 1/4 - k e²/J and u-1/4 is odd.
    constexpr double e = 0x1p-16;
    constexpr double k = 0x1p-23;
    const auto face = [](double t) { return std::array<Vec3, 3>{{{0, 0, 0}, {t, e, 0}, {-e, t, 100}}}; };
    const auto a = face(-0.5);
    const auto b = face(0.5);
    const Vec3 p0 = (a[1] + a[2]) / 4 + Vec3{k * e, 0, 0};
    const Vec3 p1 = (b[1] + b[2]) / 4 + Vec3{k * e, 0, 0};
    const long double v = 0.25L - 2 * k * e * std::atan(0.5L / e);
    const auto t = moving_moments(a, b, p0, p1, 0, 1);
    expect_row(t.m0, {0.75L - v, 0.25, v, 0});
    EXPECT_NEAR(t.gap, 25 - 100 * v, 1e-10);
    const std::array q0{a[0], a[1], a[1] + a[2], a[2]};
    const std::array q1{b[0], b[1], b[1] + b[2], b[2]};
    const auto q = moving_moments(q0, q1, p0, p1, 0, 1);
    expect_row(q.m0, {0.75L * (1 - v), 0.25L * (1 - v), 0.25L * v, 0.75L * v});
    EXPECT_NEAR(q.gap, 25 - 100 * v, 1e-10);
}

TEST(MovingMoments, MovingMomentsIntegratesAChangingWidthAndRejectsUnresolvedPanels)
{
    // u(s) = (a/4)/(a+(1-a)s). Polynomial division gives the next two moments.
    const auto integrate = [](double a) {
        const std::array<Vec3, 3> start{{{0, 0, 0}, {a, 0, 1}, {0, 1, 0}}};
        const std::array<Vec3, 3> end{{{0, 0, 0}, {1, 0, 1}, {0, 1, 0}}};
        const Vec3 p{a / 4, 0.25, 0};
        return moving_moments(start, end, p, p, 0, 1);
    };
    const double a = 0.01;
    const auto m = integrate(a);
    const double u = -a * std::log(a) / (4 * (1 - a));
    const double first = a * (0.25 - u) / (1 - a);
    expect_row(m.m0, {0.75 - u, u, 0.25, 0});
    EXPECT_NEAR(m.m1[1], first, 1e-12);
    EXPECT_NEAR(m.m2[1], a * (0.125 - first) / (1 - a), 1e-12);
    EXPECT_NEAR(m.gap, -u, 1e-10);
    EXPECT_THROW(integrate(1e-9), std::invalid_argument);
}

TEST(MovingMoments, MovingMomentsRejectsInvalidTimeDataAndUnlocatedProjections)
{
    const std::array<Vec3, 3> a{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    const Vec3 p{0.25, 0.25, 0};
    const std::array collapsed{a[0], a[1], a[1], a[2]};
    EXPECT_THROW((void)moving_moments(collapsed, collapsed, p, p, 0, 1), std::invalid_argument);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)moving_moments(a, {}, p, p, 0, 1), std::invalid_argument);
    EXPECT_THROW((void)moving_moments(a, a, p, p, 0.5, 0.5), std::invalid_argument);
    EXPECT_THROW((void)moving_moments(a, a, p, p, 0, nan), std::invalid_argument);
    EXPECT_THROW((void)moving_moments(a, a, p, {0, 0, nan}, 0, 1), std::invalid_argument);
    EXPECT_THROW((void)moving_moments(a, a, p, {1, 1, 0}, 0, 1), std::invalid_argument);
}

TEST(MovingMoments, PolynomialMomentsRetainsInteriorWeightsAndConstantRows)
{
    // On the diagonal u=v=s, the two off-diagonal weights vanish at both
    // endpoints but each carries a sixth of the integrated load.
    const Row a{1, 0, 0, 0};
    const Row b{0, 0, 1, 0};
    const auto m = polynomial_moments(a, b);
    EXPECT_TRUE(m.polynomial);
    EXPECT_EQ(m.begin, a);
    EXPECT_EQ(m.end, b);
    EXPECT_EQ(m.gap, 0);
    expect_row(m.quadratic, {1, -1, 1, -1});
    expect_row(m.m0, {1. / 3, 1. / 6, 1. / 3, 1. / 6});
    expect_row(m.m1, {1. / 12, 1. / 12, 1. / 4, 1. / 12});
    expect_row(m.m2, {1. / 30, 1. / 20, 1. / 5, 1. / 20});

    const std::array triangle{0.17L, 0.33L, 0.5L};
    const auto fixed = polynomial_moments(triangle, triangle);
    for (std::size_t j = 0; j < triangle.size(); ++j)
        EXPECT_EQ(fixed.m1[j], triangle[j] / 2);
}

TEST(MovingMoments, PolynomialMomentsRejectsInvalidRows)
{
    const Row a{1, 0, 0, 0};
    const std::array triangle{1.L, 0.L, 0.L};
    EXPECT_THROW((void)polynomial_moments({}, {}), std::invalid_argument);
    EXPECT_THROW((void)polynomial_moments(triangle, a), std::invalid_argument);
    for (const Row& bad : {Row{0.5, 0, 0.5, 0}, Row{0.5, 0, 0, 0}, Row{-1, 2, 0, 0},
                           Row{std::numeric_limits<long double>::quiet_NaN(), 0, 0, 0}})
        EXPECT_THROW((void)polynomial_moments(a, bad), std::invalid_argument);
}

} // namespace
