/// @file tests/cpu/multiscale/internal/test_whitney_lift.cpp
/// @brief Analytic Whitney minima on disks with zero, one and two interior vertices.
#include "atomiverse/cpu/multiscale/internal/whitney_lift.h"

#include <array>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "extended_precision.h"

namespace
{
using ATV::cpu::multiscale::internal::DefectMesh;
using ATV::cpu::multiscale::internal::WhitneyLift;
using Point = std::array<double, 2>;
using Face = std::array<int, 3>;
constexpr std::array points{Point{0, 0}, Point{1, 0}, Point{0, 1}, Point{1. / 3, 1. / 3}};
constexpr std::array faces{Face{0, 1, 3}, Face{1, 2, 3}, Face{2, 0, 3}};

TEST(WhitneyLift, SolveMinimizesTheWhitneyNormOnThreeTriangles)
{
    // Midpoint quadrature gives the inner (03,13,23) mass [20,5,5; 5,23,11; 5,11,23]/18.
    // The feasible family (-1/3,1/3,0) + t(1,1,1) costs 11/54 + t/3 + 6t².
    // Its minimizer is t=-1/36. An edge Euclidean projection would give t=0.
    WhitneyLift lift{DefectMesh(points, faces)};
    std::array<double, 6> x{};
    const auto cost = lift.solve(std::array{2. / 3, -1. / 3, -1. / 3}, x);
    EXPECT_NEAR(cost, 43. / 216, 1e-12);
    EXPECT_EQ(x[0], 0);
    EXPECT_EQ(x[1], 0);
    EXPECT_NEAR(x[2], -13. / 36, 1e-12);
    EXPECT_EQ(x[3], 0);
    EXPECT_NEAR(x[4], 11. / 36, 1e-12);
    EXPECT_NEAR(x[5], -1. / 36, 1e-12);
}

TEST(WhitneyLift, SolveIncludesTheCouplingBetweenInteriorVertices)
{
    constexpr std::array rectangle{Point{0, 0}, Point{3, 0}, Point{3, 2}, Point{0, 2}, Point{1, 1}, Point{2, 1}};
    constexpr std::array triangles{Face{0, 1, 5}, Face{0, 5, 4}, Face{0, 4, 3},
                                   Face{1, 2, 5}, Face{2, 3, 5}, Face{3, 4, 5}};
    // Write a=x35 and b=x45. Circulations fix (04,05,15,25,34)=(a-b,a,a+1,a,a-b).
    // Exact integration at edge midpoints gives 6a²-6ab+8a/3+6b²+8/9.
    WhitneyLift lift{DefectMesh(rectangle, triangles)};
    std::array<double, 11> x{};
    const auto cost = lift.solve(std::array{1., 0., 0., -1., 0., 0.}, x);
    constexpr std::array expected{0, 0, -4, -8, 0, 19, 0, -8, -4, -8, -4};
    for (std::size_t i = 0; i < x.size(); ++i)
        EXPECT_NEAR(x[i], expected[i] / 27., 1e-12);
    EXPECT_NEAR(cost, 40. / 81, 1e-12);
}

TEST(WhitneyLift, SolveKeepsAnUnwrappedDiagonalWithoutInteriorVertices)
{
    constexpr std::array square{Point{0, 0}, Point{1, 0}, Point{1, 1}, Point{0, 1}};
    constexpr std::array halves{Face{0, 1, 2}, Face{0, 2, 3}};
    WhitneyLift lift{DefectMesh(square, halves)};
    std::array<double, 5> x{};
    // The first face runs against 02. Each right triangle contributes M_02,02 = 1/6.
    EXPECT_NEAR(lift.solve(std::array{1., -1.}, x), 1. / 3, 1e-12);
    EXPECT_EQ(x, (std::array{0., -1., 0., 0., 0.}));
    EXPECT_EQ(lift.solve(std::array{0., 0.}, x), 0);
    EXPECT_EQ(x, (std::array<double, 5>{}));
}

TEST(WhitneyLift, SolveResolvesTheMetricOfNearlyParallelEdges)
{
    constexpr std::array thin{Point{0, 0}, Point{.7459446239762664, .7433153775484546},
                              Point{1.170318696605114, 1.16619365043872}, Point{.4243740726288475, .4228782728902657}};
    constexpr std::array halves{Face{0, 1, 2}, Face{0, 2, 3}};
    // Only x02=-1 contributes. Integrate its basis squared as A/6 times
    // |grad N0|² + |grad N2|² - grad N0 . grad N2 using exact binary input fractions.
    constexpr double expected = 578883542.0556662;
    for (double unit : {0x1p-800, 1., 0x1p800})
    {
        auto scaled = thin;
        for (auto& p : scaled)
        {
            for (double& coordinate : p)
                coordinate *= unit;
        }
        WhitneyLift lift{DefectMesh(scaled, halves)};
        std::array<double, 5> x{};
        EXPECT_NEAR(lift.solve(std::array{1., -1.}, x) / expected, 1., 1e-13);
    }
}

TEST(WhitneyLift, SolvePreservesTheMetricAcrossCyclicOrdersAfterTranslation)
{
    constexpr std::array thin{Point{-4.5223376742004784e-05, -9.839015148164722e-05},
                              Point{.7458994005995244, .743216987396973}, Point{1.170273473228372, 1.1660952602872383},
                              Point{.4243288492521055, .42277988273878403}};
    // Integrate the same 02 basis square as above using exact fractions of
    // the translated doubles. Translation rounded each vertex separately.
    constexpr double expected = 578883547.1475329;
    std::array halves{Face{0, 1, 2}, Face{0, 2, 3}};
    for (int order = 0; order < 3; ++order)
    {
        WhitneyLift lift{DefectMesh(thin, halves)};
        std::array<double, 5> x{};
        EXPECT_NEAR(lift.solve(std::array{1., -1.}, x) / expected, 1., 1e-13);
        for (auto& face : halves)
            face = {face[1], face[2], face[0]};
    }
}

TEST(WhitneyLift, SolveRejectsUnresolvedInteriorBalanceOnAThinDisk)
{
    constexpr std::array thin{Point{0, 0}, Point{1, 0}, Point{0, 1e-7}, Point{1. / 3, 1e-7 / 3}};
    WhitneyLift lift{DefectMesh(thin, faces)};
    // Integrating against the central hat with exact binary input fractions,
    // the nearest doubles to the optimal spokes have |G^T M x|/17 = 1.94e-10.
    // Rounding each determinant to double can falsely admit a nearby field.
    constexpr std::array untouched{2., 3., 4., 5., 6., 7.};
    auto x = untouched;
    for (double sign : {1., -1.})
    {
        EXPECT_THROW((void)lift.solve(std::array{-8 * sign, -9 * sign, 17 * sign}, x), std::invalid_argument);
        EXPECT_EQ(x, untouched);
    }
    EXPECT_EQ(lift.solve(std::array{0., 0., 0.}, x), 0);
    EXPECT_EQ(x, (std::array<double, 6>{}));
}

TEST(WhitneyLift, SolveScalesLinearlyInCurlAndIsIndependentOfLengthUnits)
{
    for (double length : {1e-240, 1e240})
    {
        auto scaled = points;
        for (auto& point : scaled)
        {
            for (double& coordinate : point)
                coordinate *= length;
        }
        WhitneyLift lift{DefectMesh(scaled, faces)};
        std::array<double, 6> x{};
        for (double a : {0x1p-480, -0x1p480, 1.})
        {
            const auto cost = lift.solve(std::array{2 * a, -a, -a}, x);
            EXPECT_NEAR(cost / a / a, 43. / 24, 1e-12);
            EXPECT_NEAR(x[2] / a, -13. / 12, 1e-12);
            EXPECT_NEAR(x[4] / a, 11. / 12, 1e-12);
            EXPECT_NEAR(x[5] / a, -1. / 12, 1e-12);
        }
    }
}

constexpr std::array square_with_center{Point{0, 0}, Point{1, 0}, Point{1, 1}, Point{0, 1}, Point{.5, .5}};
constexpr std::array fan{Face{0, 1, 4}, Face{1, 2, 4}, Face{2, 3, 4}, Face{3, 0, 4}};

TEST(WhitneyLift, SolveRejectsNetCirculationHiddenByCancellation)
{
    WhitneyLift lift{DefectMesh(square_with_center, fan)};
    std::array<double, 8> x{};
    x.fill(99);
    const auto before = x;
    // The physical boundary is zero, but the exact sum of these four doubles is one.
    for (double a : {0x1p40, 0x1p400})
    {
        EXPECT_THROW((void)lift.solve(std::array{a, 1., -a, 0.}, x), std::invalid_argument);
        EXPECT_EQ(x, before);
    }
}

TEST(WhitneyLift, SolveRejectsLostUnitCurlsAfterProjectionAndRemainsReusable)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    WhitneyLift lift{DefectMesh(square_with_center, fan)};
    std::array<double, 8> x{};
    x.fill(99);
    const auto before = x;
    // The optimal spokes are +/- (a+1)/2 and +/- (a-1)/2. Rounding each
    // double separately can halve or erase both unit circulations.
    for (double a : {0x1p53, 0x1p54, 0x1p400})
    {
        EXPECT_THROW((void)lift.solve(std::array{a, 1., -a, -1.}, x), std::invalid_argument);
        EXPECT_EQ(x, before);
    }
    // Equal magnitudes give exactly representable spokes. Each triangle
    // contributes a²/3 from its one nonzero spoke by midpoint quadrature.
    constexpr double a = 0x1p400;
    EXPECT_NEAR(lift.solve(std::array{a, a, -a, -a}, x) / a / a, 4. / 3, 1e-12);
    EXPECT_EQ(x, (std::array{0., 0., -a, 0., 0., 0., a, 0.}));
}

TEST(WhitneyLift, SolveRejectsLostUnitCurlsOnATreeWithoutInteriorVertices)
{
    constexpr std::array hexagon{Point{0, 0}, Point{2, 0}, Point{3, 1}, Point{2, 2}, Point{0, 2}, Point{-1, 1}};
    constexpr std::array chain{Face{0, 1, 2}, Face{0, 2, 3}, Face{0, 3, 4}, Face{0, 4, 5}};
    WhitneyLift lift{DefectMesh(hexagon, chain)};
    std::array<double, 9> x{};
    x.fill(42);
    const auto before = x;
    // The only feasible inner edges are (02,03,04)=(-a,-a-1,-a).
    constexpr double a = 0x1p53;
    EXPECT_THROW((void)lift.solve(std::array{a, 1., -1., -a}, x), std::invalid_argument);
    EXPECT_EQ(x, before);
    constexpr double b = 0x1p52;
    (void)lift.solve(std::array{b, 1., -1., -b}, x);
    EXPECT_EQ(x, (std::array{0., -b, -b - 1, -b, 0., 0., 0., 0., 0.}));
}

TEST(WhitneyLift, SolveRejectsInvalidInputAndUnresolvedEnergyBeforeWriting)
{
    WhitneyLift lift{DefectMesh(points, faces)};
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr std::array untouched{2., 3., 4., 5., 6., 7.};
    auto x = untouched;
    EXPECT_THROW((void)lift.solve(std::array{1., -1.}, x), std::invalid_argument);
    EXPECT_THROW((void)lift.solve(std::array{2., -1., -1.}, std::span(x).first(5)), std::invalid_argument);
    for (const auto& r : {std::array{1., 0., 0.}, std::array{1e-120, -9e-121, 0.}, std::array{1., -1., nan},
                          std::array{inf, -inf, 0.}, std::array{1e200, -1e200, 0.}, std::array{1e-200, -1e-200, 0.}})
    {
        EXPECT_THROW((void)lift.solve(r, x), std::invalid_argument);
        EXPECT_EQ(x, untouched);
    }
    EXPECT_NEAR(lift.solve(std::array{2., -1., -1.}, x), 43. / 24, 1e-12);
}
} // namespace
