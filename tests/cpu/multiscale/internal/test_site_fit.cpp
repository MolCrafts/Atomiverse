/// @file tests/cpu/multiscale/internal/test_site_fit.cpp
#include "atomiverse/cpu/multiscale/internal/site_fit.h"

#include <array>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

#include "extended_precision.h"

using ATV::Vec3;
using ATV::cpu::multiscale::internal::fit_site_rates;
using ATV::cpu::multiscale::internal::SiteFit;

namespace
{

constexpr std::array identity{1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.};
constexpr std::array unit_mass{1., 1., 1., 1.};
const std::array<Vec3, 4> square{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}};
const std::array<Vec3, 4> rest{Vec3::zeros(), Vec3::zeros(), Vec3::zeros(), Vec3::zeros()};

} // namespace

TEST(SiteFit, ConstructorChecksSingularValuesOfFreeMap)
{
    auto h = identity;
    for (double r : {0., 9.99e-7, 1e-6})
    {
        h.back() = r;
        EXPECT_THROW(SiteFit(h, square, square, unit_mass, 1), std::invalid_argument);
    }
    h.back() = 1.001e-6;
    EXPECT_NO_THROW(SiteFit(h, square, square, unit_mass, 1));

    // The diagonal ratio is 1.5e−6, but the largest singular value of the
    // triangular block exceeds √2, so the singular ratio is below 0.75e−6.
    h = identity;
    h[1] = 1;
    h[5] = 1.5e-6;
    EXPECT_THROW(SiteFit(h, square, square, unit_mass, 1), std::invalid_argument);
}

TEST(SiteFit, ConstructorRejectsInvalidGeometryAndMass)
{
    const auto short_row = std::span(identity).first(15);
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(SiteFit(short_row, square, square, unit_mass, 1), std::invalid_argument);
    EXPECT_THROW(SiteFit(identity, square, square, std::span(unit_mass).first(3), 1), std::invalid_argument);
    EXPECT_THROW(SiteFit(identity, square, square, unit_mass, 0), std::invalid_argument);
    EXPECT_THROW(SiteFit(identity, square, square, unit_mass, inf), std::invalid_argument);
    auto mass = unit_mass;
    mass[1] = -1;
    EXPECT_THROW(SiteFit(identity, square, square, mass, 1), std::invalid_argument);
    auto x = square;
    x[1][2] = inf;
    EXPECT_THROW(SiteFit(identity, x, square, unit_mass, 1), std::invalid_argument);
    EXPECT_THROW(SiteFit(identity, square, x, unit_mass, 1), std::invalid_argument);
    auto h = identity;
    h.back() = inf;
    EXPECT_THROW(SiteFit(h, square, square, unit_mass, 1), std::invalid_argument);
}

TEST(SiteFit, FitMatchesRationalConstrainedLeastSquaresWithAliasedInputs)
{
    std::array h{1., 0., 0., 0., 1., 0., 0., 0., 1., .5, .5, 0., 0., 0., 0.};
    std::array<Vec3, 5> r{{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {1, 0, 0}, {0, 0, -1}}};
    std::array<Vec3, 5> v{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, -2, 3}, {0, 0, 0}}};
    auto x = r;
    x[3][2] = 3;
    SiteFit fit(h, r, std::span(r).first(3), std::array{2., 1., 3.}, 1);
    h.fill(0);
    r.fill(Vec3::zeros());
    fit.fit(x, v, std::span(x).first(3), std::span(v).first(3));

    // HᵀH u = Hᵀ(x−r). Rational elimination of [HᵀH ⊗ I, Cᵀ; C, 0] with
    // C stacking the deformed nodal momenta gives these three velocity rows.
    const std::array<Vec3, 3> expected{{{2836. / 3075, -1119. / 1025, 47. / 1025},
                                        {262. / 3075, 72. / 1025, 989. / 1025},
                                        {24. / 1025, 1141. / 3075, 3017. / 3075}}};
    for (std::size_t i = 0; i < 3; ++i)
    {
        EXPECT_LT((x[i] - (i < 2 ? Vec3::unit_z() : Vec3::zeros())).norm(), 1e-12);
        EXPECT_LT((v[i] - expected[i]).norm(), 1e-12);
    }
}

TEST(SiteFit, FitChecksRankOfDeformedMomentConstraintsBeforeWriting)
{
    SiteFit fit(identity, square, square, unit_mass, 1);
    auto u = square;
    auto w = square;
    auto x = square;
    // The centered rectangle has half-widths 1/2 and r, so the weakest
    // rotational row has norm 2r against a translation norm of two.
    for (double r : {0., 9.99e-7, 1e-6})
    {
        x[2][1] = x[3][1] = 2 * r;
        EXPECT_THROW(fit.fit(x, rest, u, w), std::invalid_argument);
        for (std::size_t i = 0; i < 4; ++i)
        {
            EXPECT_EQ((u[i] - square[i]).norm(), 0);
            EXPECT_EQ((w[i] - square[i]).norm(), 0);
        }
    }
    x[2][1] = x[3][1] = 2 * 1.001e-6;
    fit.fit(x, rest, u, w);
    EXPECT_NEAR(u[2][1], x[2][1] - 1, 1e-15);
    EXPECT_EQ(w[2].norm(), 0);
}

TEST(SiteFit, FitValidatesClampsAndOutputSpans)
{
    constexpr std::array h{1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0.};
    SiteFit fit(h, square, std::span(square).first(3), std::array{1., 1., 1.}, 1);
    auto x = square;
    auto v = rest;
    std::array<Vec3, 3> u;
    std::array<Vec3, 3> w;
    EXPECT_THROW(fit.fit(x, v, std::span(x).first(3), std::span(x).last(3)), std::invalid_argument);
    EXPECT_THROW(fit.fit(std::span(x).first(3), v, u, w), std::invalid_argument);
    EXPECT_THROW(fit.fit(x, v, u, std::span(w).first(2)), std::invalid_argument);
    x[3][1] = 0;
    EXPECT_THROW(fit.fit(x, v, u, w), std::invalid_argument);
    x = square;
    v[3][2] = 1;
    EXPECT_THROW(fit.fit(x, v, u, w), std::invalid_argument);
    v[3][2] = 0;
    v[0][0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(fit.fit(x, v, u, w), std::invalid_argument);
    fit.fit(x, rest, u, w);
    EXPECT_EQ(u[0].norm() + w[0].norm(), 0);
}

TEST(SiteFit, FitRejectsMomentaHiddenByRoundingProductsAndArms)
{
    auto x = square;
    auto v = rest;
    auto r = square;
    for (std::size_t i = 0; i < 4; ++i)
    {
        x[i] = (x[i] + Vec3::unit_x()) * 0x1p30;
        v[i] = {1, 1, 0};
        r[i] = x[i] - Vec3::unit_x() * 0x1p-22;
    }
    auto u = square;
    auto w = square;
    // 3 times the rounded 1/3 looks exact. Its true error produces a
    // moment defect of 4 × 2³⁰ × 2⁻⁵⁴ about z.
    SiteFit products(identity, x, x, std::array{3., 3., 3., 3.}, 1);
    EXPECT_THROW(products.fit(x, v, u, w), std::invalid_argument);
    // Each fitted x displacement is 2⁻²⁵. Rounding the arm first hides
    // all four contributions to the angular momentum defect.
    auto h = identity;
    for (auto& a : h)
        a *= 8;
    SiteFit arms(h, r, x, std::array{8., 8., 8., 8.}, 1);
    EXPECT_THROW(arms.fit(x, v, u, w), std::invalid_argument);
    for (std::size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ((u[i] - square[i]).norm(), 0);
        EXPECT_EQ((w[i] - square[i]).norm(), 0);
    }
}

TEST(SiteFit, ConstructorResolvesLongColumnsInEitherSiteOrder)
{
    // At y*z = 512²/7 the free trilinear weights on this edge are
    // (1−x/64, x/64)/7. With 80 sites on each line and two corner
    // rows, the singular values are √80/7, √80/8, 1 and 1.
    const std::array nodes{Vec3{0, 512, 512}, Vec3{64, 512, 512}, Vec3{0, 1024, 512}, Vec3{64, 1024, 512}};
    for (bool interleaved : {false, true})
    {
        std::array<Vec3, 162> sites;
        std::array<double, sites.size() * nodes.size()> h{};
        for (int i = 0; i < 160; ++i)
        {
            const double x = (interleaved ? i % 2 : i / 80) ? 60. : 4.;
            const double y = 256. + (interleaved ? i / 2 : i % 80) * 256. / 80;
            const double z = 512. * 512. / (7 * y);
            sites[i] = {x, y, z};
            h[nodes.size() * i] = static_cast<double>((1 - x / 64.L) * (y / 512.L) * (z / 512.L));
            h[nodes.size() * i + 1] = static_cast<double>((x / 64.L) * (y / 512.L) * (z / 512.L));
        }
        sites[160] = nodes[2];
        sites[161] = nodes[3];
        h[4 * 160 + 2] = h.back() = 1.;
        EXPECT_NO_THROW(SiteFit(h, sites, nodes, unit_mass, 1));
    }
}

TEST(SiteFit, FitSiteRatesUsesRestoredSiteArmsAndEqualMasses)
{
    // The first pair moves with (w₀ + w₁)/2. Lumping HᵀH at the nodes
    // would change its contribution to the angular momentum about y.
    constexpr std::array h{.5, .5, 0., .5, .5, 0., 0., 1., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1.};
    const std::array<Vec3, 6> restored{{{0, 1, 0}, {0, -1, 0}, {2, 2, 0}, {2, -2, 0}, {0, 6, 0}, {0, 0, 0}}};
    auto reference = restored;
    auto x = restored;
    auto v = restored;
    reference[0][1] = 2;
    x[0][1] = 4;
    v.fill(Vec3::zeros());
    v[0] = Vec3::unit_z();
    std::array<double, 18> modes{};
    for (std::size_t j = 0; j < 3; ++j)
    {
        modes[6 * j + 2 * j] = 1 / std::numbers::sqrt2;
        modes[6 * j + 2 * j + 1] = -1 / std::numbers::sqrt2;
    }

    // Write the pair velocities along z as mean ± dⱼ. The three nontrivial
    // momenta give means (1/2−t, 0, t) and 3t + Σ(j+1)dⱼ = 2. Minimizing
    // 4t² + 2Σ(dⱼ−δⱼ₀/2)² gives dⱼ = δⱼ₀/2 + 2(j+1)t/3 for each active mode.
    constexpr std::array third{2. / 3, 4.5 / 11, 4.5 / 19, 4.5 / 37};
    for (std::size_t rank = 0; rank <= 3; ++rank)
    {
        SCOPED_TRACE(rank);
        const auto rates = fit_site_rates(h, std::span(modes).first(6 * rank), reference, restored, x, v, 17);
        ASSERT_EQ(rates.size(), 3 + rank);
        const double t = third[rank];
        EXPECT_LT((rates[0] - Vec3::unit_z() * (1 - 2 * t)).norm(), 1e-11);
        EXPECT_LT(rates[1].norm(), 1e-11);
        EXPECT_LT((rates[2] - Vec3::unit_z() * t).norm(), 1e-11);
        for (std::size_t j = 0; j < rank; ++j)
        {
            const double d = (j == 0 ? .5 : 0) + 2 * (j + 1) * t / 3;
            EXPECT_LT((rates[3 + j] - Vec3::unit_z() * (std::numbers::sqrt2 * d)).norm(), 1e-11);
        }
    }
}

TEST(SiteFit, FitSiteRatesChecksShapesAndClampedSites)
{
    constexpr std::array h{1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0.};
    const auto short_field = std::span(square).first(3);
    EXPECT_THROW((void)fit_site_rates({}, {}, {}, {}, {}, {}, 1), std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(std::span(h).first(11), {}, square, square, square, rest, 1),
                 std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(h, std::span(h).first(3), square, square, square, rest, 1),
                 std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(h, {}, square, short_field, square, rest, 1), std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(h, {}, square, square, short_field, rest, 1), std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(h, {}, square, square, square, short_field, 1), std::invalid_argument);
    const double inf = std::numeric_limits<double>::infinity();
    for (double mass : {0., -1., inf})
        EXPECT_THROW((void)fit_site_rates(h, {}, square, square, square, rest, mass), std::invalid_argument);

    EXPECT_NO_THROW((void)fit_site_rates(h, {}, square, square, square, rest, 1));
    auto x = square;
    auto v = rest;
    x.back()[2] = 1;
    v.back()[2] = 1;
    EXPECT_THROW((void)fit_site_rates(h, {}, square, x, square, rest, 1), std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(h, {}, square, square, x, rest, 1), std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(h, {}, square, square, square, v, 1), std::invalid_argument);
    constexpr std::array fixed_mode{0., 0., 0., 1.};
    EXPECT_THROW((void)fit_site_rates(h, fixed_mode, square, square, square, rest, 1), std::invalid_argument);
    x = square;
    x[0][1] = inf;
    EXPECT_THROW((void)fit_site_rates(h, {}, x, square, square, rest, 1), std::invalid_argument);
    EXPECT_THROW((void)fit_site_rates(h, {}, square, x, square, rest, 1), std::invalid_argument);
}

TEST(SiteFit, FitSiteRatesChecksModesAndBothSingularRatios)
{
    std::array h{1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 0., 0., 0., 1., 0., 0., 0., 1.};
    constexpr std::array mode{.5, -.5, 0., -.5, .5, 0.};
    const std::array<Vec3, 6> x{{{0, 1, 0}, {1, 1, 0}, {2, 1, 0}, {0, -1, 0}, {1, -1, 0}, {2, -1, 0}}};
    auto v = x;
    v.fill(Vec3::zeros());
    // The pair centers are collinear. No nodal velocity can supply x angular momentum.
    EXPECT_THROW((void)fit_site_rates(h, {}, x, x, x, v, 1), std::invalid_argument);
    auto y = x;
    y[2][1] += 2;
    EXPECT_NO_THROW((void)fit_site_rates(h, mode, y, y, y, v, 1));
    auto bad = mode;
    bad[0] = -.5; // unit norm but not orthogonal to H
    EXPECT_THROW((void)fit_site_rates(h, bad, y, y, y, v, 1), std::invalid_argument);
    bad = mode;
    bad[0] = .25;
    bad[3] = -.25;
    EXPECT_THROW((void)fit_site_rates(h, bad, y, y, y, v, 1), std::invalid_argument);
    // H alone has condition number one. Appending B lowers the ratio to √2 × 2⁻²⁴.
    for (auto& a : h)
        a *= 0x1p-24;
    EXPECT_THROW((void)fit_site_rates(h, mode, y, y, y, v, 1), std::invalid_argument);
}

TEST(SiteFit, FitSiteRatesRejectsAngularDefectHiddenByOriginRounding)
{
    std::array<double, 27> h{};
    std::array<Vec3, 9> x;
    std::array<Vec3, 9> v;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        h[3 * i + i / 3] = 1;
        x[i] = {static_cast<double>(i % 3) - 1 + (i / 3 == 1 ? 4 : 0), 0x1p30 + (i / 3 == 2 ? 4 : 0), 0};
    }
    v.fill(Vec3::zeros());
    v[1] = Vec3::unit_x();
    // The first triple moves at the nearest double to 1/3. Ordinary totals
    // agree, but the exact z defect is mass × 2³⁰ × (1−3·fl(1/3)) = mass × 2⁻²⁴.
    const auto rates = fit_site_rates(h, {}, x, x, x, v, 0x1p-9);
    ASSERT_EQ(rates.size(), 3u);
    EXPECT_NEAR(rates[0][0], 1. / 3, 1e-11);
    EXPECT_THROW((void)fit_site_rates(h, {}, x, x, x, v, 1), std::invalid_argument);
}

TEST(SiteFit, FitSiteRatesRejectsIdenticallyZeroMomentumMap)
{
    // Each column sums to zero on three coincident sites. All six
    // constraints vanish identically, even though H has full column rank.
    constexpr std::array weights{17., 22., -39., 97., 31., -128., 52., 97., -149.};
    std::array<double, 27> h{};
    std::array<Vec3, 9> x;
    std::array<Vec3, 9> v;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        h[3 * i + i / 3] = weights[i];
        x[i] = square[i / 3];
    }
    v.fill(Vec3::zeros());
    EXPECT_THROW((void)fit_site_rates(h, {}, x, x, x, v, 1), std::invalid_argument);
}

TEST(SiteFit, FitSiteRatesRecoversSignedColumnsWithSmallNonzeroResultant)
{
    // Each column acts at one vertex and has a small but nonzero sum.
    // All six constraint rows have the same small scale. The identity
    // rates already reproduce the entire field exactly.
    for (const auto weights : {std::array{1., 1., -2. + 0x1p-52}, std::array{1., 0x1p-90, -1.}})
    {
        std::array<double, 27> h{};
        std::array<Vec3, 9> x;
        std::array<Vec3, 9> v;
        v.fill(Vec3::zeros());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            h[3 * i + i / 3] = weights[i % 3];
            x[i] = square[i / 3];
            v[i][static_cast<int>(i / 3)] = weights[i % 3];
        }
        const auto rates = fit_site_rates(h, {}, x, x, x, v, 1);
        ASSERT_EQ(rates.size(), 3u);
        for (int i = 0; i < 3; ++i)
        {
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(rates[i][d], i == d ? 1. : 0., 1e-11);
        }
    }
}

TEST(SiteFit, FitSiteRatesResolvesSmallProjectionBeforeBackTransform)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // The three velocities at each vertex have mean s/3. With map s I,
    // the exact least-squares rates are I/3 and already meet all moments.
    for (double s : {0x1p-36, 0x1p-70, 0x1p-512})
    {
        std::array<double, 27> h{};
        std::array<Vec3, 9> x;
        std::array<Vec3, 9> v;
        x.fill(Vec3::zeros());
        v.fill(Vec3::zeros());
        const std::array speeds{1., s, -1.};
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            h[3 * i + i / 3] = s;
            x[i][static_cast<int>(i / 3)] = 1;
            v[i][static_cast<int>(i / 3)] = speeds[i % 3];
        }
        const auto rates = fit_site_rates(h, {}, x, x, x, v, 1);
        ASSERT_EQ(rates.size(), 3u);
        for (int i = 0; i < 3; ++i)
        {
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(rates[i][d], i == d ? 1. / 3 : 0., 1e-11);
        }
    }
}

TEST(SiteFit, FitSiteRatesRemovesRigidRotationOnSmallMaps)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // Original arms parallel to velocity give zero target torque. At the
    // restored vertices this field is a rigid rotation, entirely removed
    // by the angular momentum constraint regardless of map scale.
    const std::array<Vec3, 3> x{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    const std::array<Vec3, 3> v{{{0, 1, -1}, {-1, 0, 1}, {1, -1, 0}}};
    for (double s : {0x1p-36, 0x1p-70, 0x1p-512})
    {
        const std::array h{s, 0., 0., 0., s, 0., 0., 0., s};
        const auto rates = fit_site_rates(h, {}, x, x, v, v, 1);
        ASSERT_EQ(rates.size(), 3u);
        for (const auto& rate : rates)
            EXPECT_LT(rate.norm(), 1e-11);
    }
}

TEST(SiteFit, FitSiteRatesRecoversNearbyInterpolationRows)
{
    // The two nearly coincident rows are still independent. With v = H
    // the identity rates give an exact fit, including the weak direction.
    const std::array<Vec3, 3> x{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    for (double e : {0x1p-17, 0x1p-19})
    {
        const std::array h{.5, .5, 0., .5 - e, .5 + e, 0., 0., 0., 1.};
        const std::array<Vec3, 3> v{{{.5, .5, 0}, {.5 - e, .5 + e, 0}, {0, 0, 1}}};
        const auto rates = fit_site_rates(h, {}, x, x, x, v, 1);
        ASSERT_EQ(rates.size(), x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            EXPECT_LT((rates[i] - x[i]).norm(), 1e-11);
    }
}

TEST(SiteFit, FitSiteRatesChecksTheKineticSplitOfTheReturnedField)
{
    // Both perturbations are below the input orthogonality tolerance.
    // With unit rates, overlap with H or a norm error still changes the
    // sum of squared velocities by more than 1e−12.
    std::array<double, 36> h{};
    std::array<Vec3, 12> x;
    x.fill(Vec3::zeros());
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        h[3 * i + i / 4] = 1;
        x[i][static_cast<int>(i / 4)] = 1;
    }
    for (const bool overlap : {false, true})
    {
        for (double delta : {0x1p-44, 0x1p-39})
        {
            std::array<double, 12> b{};
            std::array<Vec3, 12> v;
            v.fill(Vec3::zeros());
            for (int i = 0; i < 4; ++i)
            {
                const double sign = i < 2 ? 1 : -1;
                b[i] = sign * .5 + (overlap ? delta : sign * delta);
                v[i] = {1 + b[i], 0, 0};
            }
            if (delta == 0x1p-39)
            {
                EXPECT_THROW((void)fit_site_rates(h, b, x, x, x, v, 1), std::invalid_argument);
            }
            else
            {
                EXPECT_EQ(fit_site_rates(h, b, x, x, x, v, 1).size(), 4u);
            }
        }
    }
}
