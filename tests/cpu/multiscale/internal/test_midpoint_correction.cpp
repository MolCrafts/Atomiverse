/// @file tests/cpu/multiscale/internal/test_midpoint_correction.cpp
#include "atomiverse/cpu/multiscale/internal/midpoint_correction.h"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

using ATV::Vec3;
using ATV::cpu::multiscale::internal::MidpointCorrection;
using ATV::cpu::multiscale::internal::MidpointRule;

namespace
{

constexpr std::array beta{.125, .5, 1., .25};
constexpr std::array weights{1.25, -.3125, .125, -.09375, .03125};
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

} // namespace

TEST(MidpointCorrection, ConstructorRejectsInvalidGridOrFractions)
{
    EXPECT_THROW(MidpointCorrection({}, 2, 2, weights), std::invalid_argument);
    EXPECT_THROW(MidpointCorrection(std::vector<double>(137, .5), 2, 2, weights), std::invalid_argument);
    for (int size : {1, 13})
    {
        EXPECT_THROW(MidpointCorrection(beta, size, 2, weights), std::invalid_argument);
        EXPECT_THROW(MidpointCorrection(beta, 2, size, weights), std::invalid_argument);
    }
    for (double value : {0., 9e-6, 1.01, infinity, nan_value})
        EXPECT_THROW(MidpointCorrection(std::array{1., value}, 2, 2, weights), std::invalid_argument);
    EXPECT_NO_THROW(MidpointCorrection(std::vector<double>(136, 1e-5), 12, 12, weights));
}

TEST(MidpointCorrection, ConstructorRejectsInvalidPairWeights)
{
    EXPECT_THROW(MidpointCorrection(beta, 2, 2, {}), std::invalid_argument);
    EXPECT_THROW(MidpointCorrection(beta, 2, 2, std::array<double, 6>{1}), std::invalid_argument);
    for (double value : {1. + 2e-12, 1. - 2e-12, infinity, nan_value})
        EXPECT_THROW(MidpointCorrection(beta, 2, 2, std::array{value}), std::invalid_argument);
    EXPECT_THROW(MidpointCorrection(beta, 2, 2, std::array{1.51, -.51}), std::invalid_argument);
    EXPECT_NO_THROW(MidpointCorrection(beta, 2, 2, std::array{1.5, -.5}));
}

TEST(MidpointCorrection, ConstructorRejectsUnknownRule)
{
    EXPECT_THROW(MidpointCorrection(beta, 2, 3, weights, static_cast<MidpointRule>(42)), std::invalid_argument);
}

TEST(MidpointCorrection, ConstructorDistinguishesExactWeightBoundsFromRoundedSums)
{
    const double outside = std::nextafter(.5, 1.);
    EXPECT_THROW(MidpointCorrection(beta, 2, 2, std::array{1.5, -outside}), std::invalid_argument);
    EXPECT_THROW(MidpointCorrection(beta, 2, 2, std::array{1.5, -.5, 0x1p-100}), std::invalid_argument);
    for (double sign : {-1., 1.})
    {
        EXPECT_NO_THROW(MidpointCorrection(beta, 2, 2, std::array{1., sign * 1e-12}));
        const double beyond = sign * std::nextafter(1e-12, 1.);
        EXPECT_THROW(MidpointCorrection(beta, 2, 2, std::array{1., beyond}), std::invalid_argument);
    }
}

TEST(MidpointCorrection, EvaluateAnnihilatesTranslationsExtensionAndBothShears)
{
    MidpointCorrection correction(beta, 2, 3, weights);
    std::array<Vec3, 30> u{};
    std::array<Vec3, 30> f{};
    // A centered pair, including a folded pair, exactly reproduces an affine field.
    for (int c = 0; c < 3; ++c)
    {
        for (int slope : {0, 1})
        {
            for (int n = 0; n < 30; ++n)
            {
                u[n] = Vec3::zeros();
                const int layer = n / 6;
                u[n][c] = 1 + slope * layer;
                f[n] = Vec3::unit_z();
            }
            EXPECT_EQ(correction.evaluate(u, f), 0);
            for (const auto& v : f)
                EXPECT_EQ(v.norm_squared(), 0);
        }
    }
}

TEST(MidpointCorrection, EvaluateIsInvariantToLargeRigidOffsetsWithNonbinaryWeights)
{
    MidpointCorrection correction(beta, 3, 4, std::array{1.23, -.36, .15, -.04, .02});
    const Vec3 shift{0x1p50, -0x1p49, 0x1p48};
    std::array<Vec3, 60> u{};
    std::array<Vec3, 60> translated{};
    std::array<Vec3, 60> f{};
    std::array<Vec3, 60> shifted_force{};
    translated.fill(shift);
    EXPECT_EQ(correction.evaluate(translated, shifted_force), 0);
    for (const auto& v : shifted_force)
        EXPECT_EQ(v.norm_squared(), 0);

    // Every quarter-unit increment remains exactly representable after translation.
    for (int n = 0; n < 60; ++n)
    {
        u[n] = Vec3{.25 * (n % 7), -.5 * (n % 5), .75 * (n % 11)};
        translated[n] = u[n] + shift;
    }
    const double energy = correction.evaluate(u, f);
    EXPECT_GT(energy, 0);
    EXPECT_EQ(correction.evaluate(translated, shifted_force), energy);
    for (int n = 0; n < 60; ++n)
    {
        for (int c = 0; c < 3; ++c)
            EXPECT_EQ(shifted_force[n][c], f[n][c]);
    }
}

TEST(MidpointCorrection, EvaluateFoldsBothMembersOfMissingPairsAndCorrectsTheFirstWeight)
{
    MidpointCorrection correction(beta, 2, 3, std::array{1.25 + 0x1p-41, -.25, .0625, 0., -.0625});
    std::array<Vec3, 30> u{};
    std::array<Vec3, 30> f{};
    for (int n = 12; n < 18; ++n)
        u[n].x() = 1;
    // Only two inner slabs have a nonlocal pair. Each has defect 1/4
    // with gradient (-1,1,1,-1)/4 and energy 3 beta (1/4)^2 per site.
    EXPECT_EQ(correction.evaluate(u, f), 27. / 16);
    constexpr std::array expected{.1875, .1875, -.5625, -.1875, .375};
    for (int n = 0; n < 30; ++n)
    {
        EXPECT_EQ(f[n].x(), expected[n / 6]);
        EXPECT_EQ(f[n].y(), 0);
        EXPECT_EQ(f[n].z(), 0);
    }
}

TEST(MidpointCorrection, EvaluateFoldsAnUnavailablePairToTheTwoEndpoints)
{
    // Only the third pair has nonlocal weight. It never fits on four
    // layers, even where the second pair would fit. Every row therefore
    // reduces to the two endpoints on an axially varying field.
    MidpointCorrection correction(beta, 2, 3, std::array{.875, 0., .125});
    std::array<Vec3, 30> u{};
    std::array<Vec3, 30> f{};
    for (int n = 12; n < 18; ++n)
        u[n].x() = 1;
    EXPECT_EQ(correction.evaluate(u, f), 0);
    for (const auto& v : f)
        EXPECT_EQ(v.norm_squared(), 0);
}

TEST(MidpointCorrection, EvaluatePreservesSingleAlternationAndPenalizesBothPeriodicDiagonals)
{
    MidpointCorrection correction(beta, 2, 2, std::array{1.});
    std::array<Vec3, 20> u{};
    std::array<Vec3, 20> f{};
    for (int n = 0; n < 20; ++n)
        u[n] = Vec3{1, 2, -1} * (n % 4 < 2 ? 1 : -1);
    EXPECT_EQ(correction.evaluate(u, f), 0);
    for (const auto& v : f)
        EXPECT_EQ(v.norm_squared(), 0);

    // (-1)^(y+z) has zero face mean but equal diagonal endpoints.
    // Summing both yz projections gives 4 (beta_left + beta_right) diag(0,1,1).
    constexpr std::array scale{.5, 2.5, 6., 5., 1.};
    for (int n = 1; n < 20; n += 2)
        u[n] = u[n] * -1;
    EXPECT_EQ(correction.evaluate(u, f), 150);
    for (int n = 0; n < 20; ++n)
    {
        EXPECT_EQ(f[n].x(), 0);
        EXPECT_EQ(f[n].y(), -scale[n / 4] * u[n].y());
        EXPECT_EQ(f[n].z(), -scale[n / 4] * u[n].z());
    }
}

TEST(MidpointCorrection, EvaluateDistinguishesCrossAndProductOnAPeriodicFace)
{
    // u_y = cos(pi (y+z)/2). With H = 3 sqrt(2)/4 and L = sqrt(2)/2,
    // the yz midpoint M is H² = 9/8 or 2HL − L² = 1. The y and xy
    // contributions total 8, and the yz pair adds 16 (M² + (M−1)²).
    constexpr std::array mode{1., 0., -1., 0.};
    std::array<Vec3, 32> u{};
    std::array<Vec3, 32> f{};
    for (int n = 0; n < 32; ++n)
        u[n].y() = mode[(n / 4 + n) % 4];
    const auto check = [&](MidpointCorrection correction, double energy, double fy, double fz) {
        EXPECT_EQ(correction.evaluate(u, f), energy);
        for (int n = 0; n < 32; ++n)
        {
            // Opposite free faces carry ±(u_y(y+1) − u_y(y−1))/2 from the xy endpoints.
            EXPECT_EQ(f[n].x(), (n < 16 ? 1 : -1) * mode[(n / 4 + n + 1) % 4]);
            EXPECT_EQ(f[n].y(), fy * u[n].y());
            EXPECT_EQ(f[n].z(), fz * u[n].y());
        }
    };
    constexpr std::array pairs{1.25, -.25};
    check(MidpointCorrection(std::array{1.}, 4, 4, pairs), 28.5, -3.5625, -2.5);
    check(MidpointCorrection(std::array{1.}, 4, 4, pairs, MidpointRule::Cross), 24, -3, -2);
}

TEST(MidpointCorrection, EvaluateMatchesInteriorThreeDimensionalFourierSymbol)
{
    MidpointCorrection correction(std::vector<double>(20, 1.), 3, 4, weights);
    std::array<Vec3, std::size_t{21} * 12> u{};
    std::array<Vec3, std::size_t{21} * 12> f{};
    for (int n = 0; n < 21 * 12; ++n)
    {
        const int layer = n / 12;
        const double phase = (layer - 10) / 3. + 2. * (n / 4 % 3) / 3. - .5 * (n % 4);
        u[n] = Vec3{1, -.5, .75} * std::cos(std::numbers::pi * phase);
    }
    EXPECT_GT(correction.evaluate(u, f), 0);
    // At q = pi (1/3, 2/3, -1/2), the pair symbols sum p_k cos((k+1/2)q)
    // to (39 sqrt(3)/64, 59/64, 11 sqrt(2)/16). Each of nine directions b
    // contributes -8 (product of active symbols - cos(b.q/2))² bbᵀ/|b|².
    const auto& center = f[std::size_t{10} * 12];
    const double root = std::numbers::sqrt3;
    EXPECT_NEAR(center.x(), -9687419. / 2097152 + 519 * root / 512, 1e-12);
    EXPECT_NEAR(center.y(), 6565947. / 4194304 + 1179 * root / 512, 1e-12);
    EXPECT_NEAR(center.z(), -407433. / 65536 - 47 * root / 256, 1e-12);

    // For a face replace H_i H_j by H_i L_j + L_i H_j − L_i L_j, L_i = cos(q_i/2).
    MidpointCorrection cross(std::vector<double>(20, 1.), 3, 4, weights, MidpointRule::Cross);
    EXPECT_GT(cross.evaluate(u, f), 0);
    EXPECT_NEAR(center.x(), -4039. / 1024 + 57 * root / 64, 1e-12);
    EXPECT_NEAR(center.y(), 2793. / 2048 + 117 * root / 64, 1e-12);
    EXPECT_NEAR(center.z(), -5457. / 1024 - root / 32, 1e-12);
}

TEST(MidpointCorrection, EvaluateRejectsInvalidFieldsWithoutPublishingForces)
{
    MidpointCorrection correction(beta, 2, 2, weights);
    std::array<Vec3, 21> u{};
    std::array<Vec3, 20> f{};
    f.fill(Vec3{1, 2, 3});
    const auto input = std::span(u).first(20);
    EXPECT_THROW((void)correction.evaluate(u, f), std::invalid_argument);
    EXPECT_THROW((void)correction.evaluate(input, std::span(f).first(19)), std::invalid_argument);
    EXPECT_THROW((void)correction.evaluate(input, input), std::invalid_argument);
    EXPECT_THROW((void)correction.evaluate(input, std::span(u).last(20)), std::invalid_argument);
    EXPECT_THROW((void)correction.evaluate(std::span(u).last(20), input), std::invalid_argument);
    for (double invalid : {nan_value, infinity, 1e200})
    {
        input.back().z() = invalid;
        EXPECT_THROW((void)correction.evaluate(input, f), std::invalid_argument);
    }
    for (const auto& v : f)
    {
        EXPECT_EQ(v.x(), 1);
        EXPECT_EQ(v.y(), 2);
        EXPECT_EQ(v.z(), 3);
    }
    input.back().z() = 0;
    EXPECT_EQ(correction.evaluate(input, f), 0);
    for (const auto& v : f)
        EXPECT_EQ(v.norm_squared(), 0);
}
