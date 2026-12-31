/// @file tests/cpu/multiscale/internal/test_slab_elasticity.cpp
#include "atomiverse/cpu/multiscale/internal/slab_elasticity.h"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

using ATV::Vec3;
using ATV::cpu::multiscale::internal::SlabElasticity;

namespace
{

constexpr std::array beta{.1, .9, .4, 1.};
constexpr double blend = 33. / 32, longitudinal = 21. / 64, transverse = 3. / 32;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

} // namespace

TEST(SlabElasticity, ConstructorEnforcesLayerAndPeriodBounds)
{
    EXPECT_THROW(SlabElasticity({}, 2, 2, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(SlabElasticity(std::vector<double>(137, 1), 2, 2, 0, 0, 0), std::invalid_argument);
    for (int size : {1, 13})
    {
        EXPECT_THROW(SlabElasticity(beta, size, 2, 0, 0, 0), std::invalid_argument);
        EXPECT_THROW(SlabElasticity(beta, 2, size, 0, 0, 0), std::invalid_argument);
    }
    EXPECT_NO_THROW(SlabElasticity(std::vector<double>(136, 1e-5), 12, 12, 4, 1, .5));
}

TEST(SlabElasticity, ConstructorRejectsInvalidFractionsAndCoefficients)
{
    for (double bad : {nan_value, inf, -1., 0., 1e-6, 1.01})
        EXPECT_THROW(SlabElasticity(std::array{1., bad}, 2, 2, 0, 0, 0), std::invalid_argument);
    for (double bad : {nan_value, inf, -.01, 4.01})
    {
        EXPECT_THROW(SlabElasticity(beta, 2, 2, bad, 0, 0), std::invalid_argument);
        EXPECT_THROW(SlabElasticity(beta, 2, 2, 0, bad, 0), std::invalid_argument);
        EXPECT_THROW(SlabElasticity(beta, 2, 2, 0, 0, bad), std::invalid_argument);
    }
    EXPECT_THROW(SlabElasticity(beta, 2, 2, 0, 1.01, 0), std::invalid_argument);
    EXPECT_THROW(SlabElasticity(beta, 2, 2, 0, 0, .51), std::invalid_argument);
}

TEST(SlabElasticity, MassesLumpFourQuarterFacesPerAdjacentLayer)
{
    SlabElasticity slab(beta, 2, 3, 0, 0, 0);
    // Unit density, h³/8 = 1 per corner. No cells outside either free end.
    constexpr std::array expected{.4, 4., 5.2, 5.6, 4.};
    ASSERT_EQ(slab.masses().size(), 30u);
    for (int n = 0; n < 30; ++n)
        EXPECT_NEAR(slab.masses()[n], expected[n / 6], 1e-14);
}

TEST(SlabElasticity, EvaluateAnnihilatesThreeRigidTranslations)
{
    SlabElasticity slab(beta, 3, 4, blend, longitudinal, transverse);
    std::vector<Vec3> f(60, Vec3{1, 2, 3});
    for (const Vec3& shift : {Vec3::unit_x(), Vec3::unit_y(), Vec3::unit_z()})
    {
        EXPECT_EQ(slab.evaluate(std::vector<Vec3>(60, shift), f), 0.);
        for (const auto& v : f)
            EXPECT_EQ(v.norm_squared(), 0.);
    }
}

TEST(SlabElasticity, EvaluateReturnsAxialExtensionAndBothShearTractions)
{
    SlabElasticity slab(beta, 2, 3, blend, longitudinal, transverse);
    // u = x e_i. Hooke traction diag(λ + 2μ, μ, μ) e_i over area 4
    // times the jump in solid fraction, including zero outside the slab.
    constexpr std::array jump{.1, .8, -.5, .6, -1.};
    std::vector<Vec3> f(30);
    for (int i = 0; i < 3; ++i)
    {
        std::vector<Vec3> u(30, Vec3::zeros());
        for (int n = 0; n < 30; ++n)
        {
            const int layer = n / 6;
            u[n][i] = 2 * layer;
        }
        const double modulus = i == 0 ? 3 : 1;
        EXPECT_NEAR(slab.evaluate(u, f), .5 * 8 * 6 * 2.4 * modulus, 1e-11);
        for (int n = 0; n < 30; ++n)
        {
            for (int j = 0; j < 3; ++j)
                EXPECT_NEAR(f[n][j], i == j ? 4 * jump[n / 6] * modulus : 0., 1e-12);
        }
    }
}

TEST(SlabElasticity, EvaluateWeightsAxialCurvatureByTheSmallerAdjacentFraction)
{
    SlabElasticity slab(std::array{.25, .75}, 2, 2, 1, 1, 0);
    std::vector<Vec3> u(12, Vec3::zeros());
    std::vector<Vec3> f(12);
    for (int n = 4; n < 8; ++n)
        u[n].x() = 1;
    // Plane spring constants 6β. The only curvature row has Δ²u = −2
    // and h min(β) = 1/2, adding (1, −2, 1) to the three reactions.
    constexpr std::array expected{2.5, -8., 5.5};
    EXPECT_NEAR(slab.evaluate(u, f), 16., 1e-12);
    for (int n = 0; n < 12; ++n)
        EXPECT_NEAR(f[n].x(), expected[n / 4], 1e-12);
}

TEST(SlabElasticity, EvaluateCountsCoincidentPeriodicNeighboursInBothAlternatingModes)
{
    // K/m from the linear hat symbols (2+cos q)/3 and 2−2cos q,
    // the axial and face-diagonal springs, and 4c per alternating axis.
    const auto check = [](double a, double l, double s, const Vec3& single, const Vec3& both) {
        SlabElasticity slab(beta, 2, 2, a, l, s);
        std::vector<Vec3> u(20);
        std::vector<Vec3> f(20);
        for (int yz = 0; yz <= 1; ++yz)
        {
            const Vec3& symbol = yz ? both : single;
            for (int n = 0; n < 20; ++n)
            {
                const double sign = ((n / 2 + yz * n) % 2 == 0) ? 1 : -1;
                u[n] = {sign, sign, sign};
            }
            const double trace = symbol.x() + symbol.y() + symbol.z();
            EXPECT_NEAR(slab.evaluate(u, f), .5 * 8 * 4 * 2.4 * trace, 1e-11);
            for (int n = 0; n < 20; ++n)
            {
                for (int i = 0; i < 3; ++i)
                    EXPECT_NEAR(f[n][i], -slab.masses()[n] * symbol[i] * u[n][i], 1e-12);
            }
        }
    };
    check(0, 0, 0, {1, 3, 1}, {2. / 3, 4. / 3, 4. / 3});
    check(1, 0, 0, {1, 3, 1}, {2, 2, 2});
    check(blend, longitudinal, transverse, {11. / 8, 69. / 16, 11. / 8}, {67. / 24, 89. / 24, 89. / 24});
}

TEST(SlabElasticity, EvaluateCouplesThreePolarizationsOfAnObliqueWave)
{
    // Interior symbol at q = (π/2, 2π/3, −π/2). Hex diagonal (1,4/3,1),
    // lattice diagonal (3/2,7/4,3/2). For i ≠ j the lattice entry is
    // sin(q_i)sin(q_j)/2 and Hex multiplies that by (2+cos(q_k))/3.
    // Curvature adds (81/128,237/256,81/128) to the blended diagonal.
    SlabElasticity slab(std::array{1., 1., 1., 1.}, 3, 4, blend, longitudinal, transverse);
    std::vector<Vec3> u(60);
    std::vector<Vec3> f(60);
    const auto wave = [](int n) {
        const int layer = n / 12;
        return std::cos(std::numbers::pi * (.5 * (layer - 2) + (2. / 3) * (n / 4 % 3) - .5 * (n % 4)));
    };
    for (int n = 0; n < 60; ++n)
        u[n] = Vec3{1, 2, -3} * wave(n);
    slab.evaluate(u, f);
    const double a = 275. / 128;
    const double b = 2065. / 768;
    const double c = 97. * std::numbers::sqrt3 / 384;
    const double d = -65. / 128;
    const Vec3 symbol{a + 2 * c - 3 * d, 4 * c + 2 * b, d - 2 * c - 3 * a};
    for (int n = 24; n < 36; ++n)
    {
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(f[n][i], -8 * wave(n) * symbol[i], 1e-12);
    }
}

TEST(SlabElasticity, EvaluateRejectsWrongSizesAndOverlappingFieldsWithoutWriting)
{
    SlabElasticity slab(std::array{1.}, 2, 2, 0, 0, 0);
    std::vector<Vec3> u(9, Vec3{1, 2, 3});
    std::vector<Vec3> f(8, Vec3{4, 5, 6});
    const auto first = std::span(u).first(8);
    const auto last = std::span(u).last(8);
    EXPECT_THROW(slab.evaluate(u, f), std::invalid_argument);
    EXPECT_THROW(slab.evaluate(first, std::span(f).first(7)), std::invalid_argument);
    EXPECT_THROW(slab.evaluate(first, first), std::invalid_argument);
    EXPECT_THROW(slab.evaluate(first, last), std::invalid_argument);
    EXPECT_THROW(slab.evaluate(last, first), std::invalid_argument);
    for (const auto& v : u)
        EXPECT_EQ((v - Vec3{1, 2, 3}).norm_squared(), 0.);
    for (const auto& v : f)
        EXPECT_EQ((v - Vec3{4, 5, 6}).norm_squared(), 0.);
}

TEST(SlabElasticity, EvaluateRejectsNonfiniteInputsAndOverflowBeforePublishing)
{
    SlabElasticity slab(beta, 2, 2, blend, longitudinal, transverse);
    std::vector<Vec3> u(20, Vec3::zeros());
    std::vector<Vec3> f(20, Vec3{4, 5, 6});
    for (double bad : {nan_value, inf, -inf})
    {
        u.back().z() = bad;
        EXPECT_THROW(slab.evaluate(u, f), std::invalid_argument);
    }
    for (double bad : {1e200, std::numeric_limits<double>::max()})
    {
        u.back().z() = bad;
        EXPECT_THROW(slab.evaluate(u, f), std::overflow_error);
    }
    for (const auto& v : f)
        EXPECT_EQ((v - Vec3{4, 5, 6}).norm_squared(), 0.);
    u.back().z() = 0;
    EXPECT_EQ(slab.evaluate(u, f), 0.);
    for (const auto& v : f)
        EXPECT_EQ(v.norm_squared(), 0.);
}
