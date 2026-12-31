/// @file tests/cpu/multiscale/internal/test_eam_difference.cpp
#include "atomiverse/cpu/multiscale/internal/eam_difference.h"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

#include "extended_precision.h"

using ATV::Vec3;
using ATV::cpu::EAMPotential;
using ATV::cpu::multiscale::internal::EAMDifference;
using ATV::cpu::multiscale::internal::Preload;

namespace
{

// Sutton & Chen, Philos. Mag. Lett. 61, 139 (1990), Cu (n = 9, m = 6).
const EAMPotential copper(molrs::Element::Cu, "sutton-chen");
constexpr double a = 3.61, eps = .012382, c = 39.432;
const std::array zero{Vec3::zeros(), Vec3::zeros()};

void expect_vector(const Vec3& actual, const Vec3& expected)
{
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(actual[d], expected[d], 1e-13);
}

} // namespace

TEST(EAMDifference, ConstructorRejectsInvalidClustersAndCapacity)
{
    const std::array lower{Vec3::zeros(), Vec3{a, 0, 0}};
    const std::array triangle{lower[0], lower[1], Vec3{0, a, 0}};
    EXPECT_THROW(EAMDifference(copper, std::span(lower).first(1), 1, 6.5, 0, 1), std::invalid_argument);
    for (int count : {-1, 0, 4095, std::numeric_limits<int>::max()})
        EXPECT_THROW(EAMDifference(copper, lower, count, 6.5, 0, 1), std::invalid_argument);
    EXPECT_THROW(EAMDifference(copper, zero, 1, 6.5, 0, 1), std::invalid_argument);
    EXPECT_THROW(EAMDifference(copper, lower, 1, 6.5, 1e-5, 1), std::invalid_argument);
    EXPECT_THROW(EAMDifference(copper, lower, 1, 6.5, 0, 0), std::invalid_argument);
    EXPECT_THROW(EAMDifference(copper, triangle, 1, 6.5, 0, 2), std::invalid_argument);
    EXPECT_NO_THROW(EAMDifference(copper, lower, 4094, 6.5, 0, 1));
    EXPECT_NO_THROW(EAMDifference(copper, lower, 1, 6.5, 0, std::numeric_limits<int>::max()));
}

TEST(EAMDifference, EvaluateRecomputesLowerDensityAndAppliesSignedPreloadInPlace)
{
    // Rotate the lower arm from x to y. A new upper arm along z changes the center density from 1 to 2.
    // The isolated arm has slope p, each arm of the full cluster q. The reference force does +pa work.
    std::array reference{Vec3::zeros(), Vec3{a, 0, 0}};
    EAMDifference kernel(copper, reference, 1, 1.25 * a, 0, 2);
    reference[1] = Vec3::zeros();
    std::array buffer{Vec3{0, 0, a}, Vec3::zeros(), Vec3{-a, a, 0}};
    const double energy = kernel.evaluate(std::span(buffer).last(2), std::span(buffer).first(1), buffer);
    const double p = eps / a * (-9 + 6 * c);
    const double q = eps / a * (-9 + 3 * c * (1 + 1 / std::numbers::sqrt2));
    EXPECT_NEAR(energy, eps * (1 - std::pow(.8, 9) - c * std::numbers::sqrt2) - p * a, 1e-13);
    expect_vector(buffer[0], {p, q - p, q});
    expect_vector(buffer[1], {-p, p - q, 0});
    expect_vector(buffer[2], {0, 0, -q});
}

TEST(EAMDifference, EvaluateSwitchesPairAndEmbeddingBeforeSubtraction)
{
    // Isolated lower sites. One cross bond of length a has w = 1/2 and a w' = -15/16.
    const std::array lower{Vec3::zeros(), Vec3{3 * a, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 2 * a, 2 * a, 1);
    std::array<Vec3, 3> force{};
    const double energy = kernel.evaluate(zero, std::array{Vec3{0, a, 0}}, force);
    const double pair = 1 - std::pow(.5, 9);
    const double slope = eps / a * (-4.5 - 15. / 16 * pair + c * (3 + 15. / 16) / std::sqrt(.5));
    EXPECT_NEAR(energy, eps * (.5 * pair - 2 * c * std::sqrt(.5)), 1e-13);
    expect_vector(force[0], {0, slope, 0});
    expect_vector(force[1], Vec3::zeros());
    expect_vector(force[2], {0, -slope, 0});
}

TEST(EAMDifference, EvaluateRebuildsOnlyStrictlyActiveBonds)
{
    // A lower bond exactly at cutoff never occupies the single slot. At a hard cutoff only phi is shifted.
    const std::array lower{Vec3::zeros(), Vec3{4, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 4, 0, 1);
    std::array<Vec3, 3> force{};
    const double r = std::nextafter(4., 0.);
    const double energy = kernel.evaluate(zero, std::array{Vec3{0, r, 0}}, force);
    const double ratio = a / r;
    const double slope = eps / r * (-9 * std::pow(ratio, 9) + 6 * c * std::pow(ratio, 3));
    EXPECT_NEAR(energy, eps * (std::pow(ratio, 9) - std::pow(a / 4, 9) - 2 * c * std::pow(ratio, 3)), 1e-13);
    expect_vector(force[0], {0, slope, 0});
    expect_vector(force[2], {0, -slope, 0});
    for (double outside : {4., std::nextafter(4., 5.)})
    {
        EXPECT_EQ(kernel.evaluate(zero, std::array{Vec3{0, outside, 0}}, force), 0);
        for (const auto& f : force)
            expect_vector(f, Vec3::zeros());
    }
}

TEST(EAMDifference, EvaluatePreservesIsolatedUpperDimerBesideLargeCommonEnergy)
{
    // The common lower pair exceeds 1e20 eV. Its rounded cluster total cannot resolve the upper dimer.
    const std::array lower{Vec3::zeros(), Vec3{.01, 0, 0}};
    const std::array upper{Vec3{0, 10, 0}, Vec3{a, 10, 0}};
    EAMDifference kernel(copper, lower, 2, 6.5, .65, 2);
    std::array<Vec3, 4> force{};
    EXPECT_NEAR(kernel.evaluate(zero, upper, force), eps * (1 - std::pow(a / 6.5, 9) - 2 * c), 1e-13);
    const double p = eps / a * (-9 + 6 * c);
    expect_vector(force[2], {p, 0, 0});
    expect_vector(force[3], {-p, 0, 0});
}

TEST(EAMDifference, EvaluateRejectsInvalidTrialsWithoutPublishingAndCanRetry)
{
    const std::array lower{Vec3::zeros(), Vec3{a, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, .65, 1);
    const Vec3 sentinel{11, -22, 33};
    std::array force{sentinel, sentinel, sentinel};
    const std::array far{Vec3{10 + a, 0, 0}};
    EXPECT_THROW((void)kernel.evaluate({}, far, force), std::invalid_argument);
    EXPECT_THROW((void)kernel.evaluate(zero, {}, force), std::invalid_argument);
    EXPECT_THROW((void)kernel.evaluate(zero, far, std::span(force).first(2)), std::invalid_argument);
    for (double x : {0., 1., 1e-50, 1e200, std::numeric_limits<double>::infinity()})
        EXPECT_THROW((void)kernel.evaluate(zero, std::array{Vec3{x, 0, 0}}, force), std::invalid_argument);
    const std::array invalid{Vec3::zeros(), Vec3{0, 0, std::numeric_limits<double>::quiet_NaN()}};
    EXPECT_THROW((void)kernel.evaluate(invalid, far, force), std::invalid_argument);
    for (const auto& f : force)
        expect_vector(f, sentinel);
    EXPECT_EQ(kernel.evaluate(zero, far, force), 0);
    const double p = eps / a * (-9 + 6 * c);
    expect_vector(force[0], {p, 0, 0});
    expect_vector(force[1], {-p, 0, 0});
    expect_vector(force[2], Vec3::zeros());
}

TEST(EAMDifference, EvaluateRejectsUnrepresentablePreloadWorkBeforeWritingForces)
{
    // A finite reference force of order 1e304 eV/Angstrom times 1e9 Angstrom overflows the returned energy.
    const std::array lower{Vec3::zeros(), Vec3{1e-30, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, 0, 1);
    const std::array upper{Vec3{10, 0, 0}};
    const std::array displacement{Vec3::zeros(), Vec3{1e9, 0, 0}};
    const Vec3 sentinel{9, 8, 7};
    std::array force{sentinel, sentinel, sentinel};
    EXPECT_THROW((void)kernel.evaluate(displacement, upper, force), std::invalid_argument);
    for (const auto& f : force)
        expect_vector(f, sentinel);
    EXPECT_EQ(kernel.evaluate(zero, upper, force), 0);
}

TEST(EAMDifference, EvaluateCancelsCommonRepulsionBeforeAddingCrossForces)
{
    // Collinear Cu sites at 0, h and a. The separated reference has no preload.
    // Sutton-Chen, n=9, m=6. With P=(a/h)^6 and Q=(a/(a-h))^6 the embedding
    // term is -eps*c*(sqrt(P+1)+sqrt(P+Q)-2*sqrt(P)+sqrt(1+Q)).
    // Differentiate the two cluster energies before rounding (110 decimal digits).
    const std::array lower{Vec3::zeros(), Vec3{8, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, .65, 3);
    const std::array upper{Vec3{a, 0, 0}};
    std::array<Vec3, 3> force{};
    for (const auto& [h, energy, left, right] :
         {std::array{.0625, -.6825552468501053, .2482997683142398, .27898547262468815},
          std::array{.25, -.7421861724618626, .2214745172406933, .36031034529057426},
          std::array{1. / 1024, -.6660962649908522, .25591961879161956, .256379702470915}})
    {
        const std::array u{Vec3::zeros(), Vec3{h - 8, 0, 0}};
        EXPECT_NEAR(kernel.evaluate(u, upper, force), energy, 1e-13);
        expect_vector(force[0], {left, 0, 0});
        expect_vector(force[1], {right, 0, 0});
        expect_vector(force[2], {-left - right, 0, 0});
    }
}

TEST(EAMDifference, RemapKeepsFourAbsoluteEnergiesAndSignedReferenceWork)
{
    // The original cluster has one bond of length 0.9a. After mapping,
    // the center sees an upper bond of length a and a lower bond of length 1.1a.
    const std::array reference{Vec3::zeros(), Vec3{a, 0, 0}};
    EAMDifference kernel(copper, reference, 1, 1.25 * a, 0, 2);
    const std::array upper{Vec3{0, 0, a}};
    const std::array original{Vec3{0, 0, .1 * a}, Vec3{3 * a, 0, 0}};
    const std::array displacement{Vec3::zeros(), Vec3{.1 * a, 0, 0}};
    const auto terms = kernel.remap(original, displacement, upper);
    const double shift = std::pow(.8, 9);
    const double root = std::pow(1. / 1.1, 3);
    const double pair = root * root * root - shift;
    EXPECT_NEAR(terms.original, eps * (std::pow(1. / .9, 9) - shift - 2 * c * std::pow(1. / .9, 3)), 1e-13);
    EXPECT_NEAR(terms.mapped, eps * (1 - shift + pair - c * (1 + root + std::hypot(1., root))), 1e-13);
    EXPECT_NEAR(terms.lower, eps * (pair - 2 * c * root), 1e-13);
    EXPECT_NEAR(terms.reference, eps * (1 - shift - 2 * c), 1e-13);
    EXPECT_NEAR(terms.preload_work, -.1 * eps * (6 * c - 9), 1e-13);
    EXPECT_EQ(terms.geometric, 0.);
    EXPECT_EQ(terms.rule, Preload::Linear);
}

TEST(EAMDifference, RemapRejectsEitherInvalidClusterAndSupportsRetry)
{
    const std::array reference{Vec3::zeros(), Vec3{a, 0, 0}};
    EAMDifference kernel(copper, reference, 1, 6.5, 0, 1);
    const std::array upper{Vec3{12, 0, 0}};
    const std::array overlap{Vec3::zeros(), Vec3{-a, 0, 0}};
    EXPECT_THROW((void)kernel.remap({}, zero, upper), std::invalid_argument);
    EXPECT_THROW((void)kernel.remap(reference, {}, upper), std::invalid_argument);
    EXPECT_THROW((void)kernel.remap(reference, zero, {}), std::invalid_argument);
    EXPECT_THROW((void)kernel.remap(zero, zero, upper), std::invalid_argument);
    EXPECT_THROW((void)kernel.remap(reference, overlap, upper), std::invalid_argument);
    EXPECT_THROW((void)kernel.remap(reference, zero, std::array{Vec3{a, a, 0}}), std::invalid_argument);
    const auto result = kernel.remap(reference, zero, upper);
    EXPECT_NEAR(result.original, eps * (1 - std::pow(a / 6.5, 9) - 2 * c), 1e-13);
    EXPECT_EQ(result.original, result.lower);
    EXPECT_EQ(result.original, result.mapped);
    EXPECT_EQ(result.original, result.reference);
    EXPECT_EQ(result.preload_work, 0.);
}

TEST(EAMDifference, ConstructorRejectsUnknownPreloadAndUnrepresentableGeometricStiffness)
{
    const std::array lower{Vec3::zeros(), Vec3{a, 0, 0}};
    EXPECT_THROW(EAMDifference(copper, lower, 1, 6.5, 0, 1, static_cast<Preload>(-1)), std::invalid_argument);
    // The force is finite but dividing it by the reference distance overflows.
    const std::array close{Vec3::zeros(), Vec3{1e-30, 0, 0}};
    EXPECT_THROW(EAMDifference(copper, close, 1, 6.5, 0, 1, Preload::Objective), std::invalid_argument);
}

TEST(EAMDifference, EvaluateRotatesUnequallyCoordinatedBondsWithTheClusterInPlace)
{
    // Two orthogonal arms in isolation, three in the full cluster. After a quarter turn
    // and translation the preload restores both isolated arms along their new directions.
    // The center density is three and all tips have unit density.
    const std::array lower{Vec3::zeros(), Vec3{a, 0, 0}, Vec3{0, a, 0}};
    EAMDifference kernel(copper, lower, 1, 1.25 * a, 0, 3, Preload::Objective);
    const Vec3 t{.125, -.25, .5};
    std::array buffer{t + Vec3{0, 0, a}, t, t + Vec3{-a, a, 0}, t + Vec3{-a, -a, 0}};
    const double energy = kernel.evaluate(std::span(buffer).last(3), std::span(buffer).first(1), buffer);
    const double q = eps / a * (-9 + 3 * c * (1 + 1 / std::numbers::sqrt3));
    EXPECT_NEAR(energy, eps * (1 - std::pow(.8, 9) - c * (1 + std::numbers::sqrt3 - std::numbers::sqrt2)), 1e-13);
    expect_vector(buffer[0], {-q, q, q});
    expect_vector(buffer[1], {0, -q, 0});
    expect_vector(buffer[2], {q, 0, 0});
    expect_vector(buffer[3], {0, 0, -q});
}

TEST(EAMDifference, EvaluateRetainsTheSwitchedReferenceSlopeAfterAStretchBeyondCutoff)
{
    // At r=a the switch has w=1/2, a w'=-15/16. Differentiate both the shifted
    // pair and -2 eps c sqrt(w) (a/r)^3. At r'=3a the preload energy is
    // (p/2a)(9a²-a²) and the current bond no longer contributes to either cluster.
    const std::array lower{Vec3::zeros(), Vec3{a, 0, 0}};
    const std::array u{Vec3::zeros(), Vec3{-a, 3 * a, 0}};
    const std::array upper{Vec3{0, 0, 20}};
    EAMDifference kernel(copper, lower, 1, 2 * a, 2 * a, 1, Preload::Objective);
    const double p = eps / a * (-4.5 - 15. / 16 * (1 - std::pow(.5, 9)) + c * (3 + 15. / 16) / std::sqrt(.5));
    std::array<Vec3, 3> force{};
    EXPECT_NEAR(kernel.evaluate(u, upper, force), 4 * a * p, 1e-13);
    expect_vector(force[0], {0, 3 * p, 0});
    expect_vector(force[1], {0, -3 * p, 0});
    expect_vector(force[2], Vec3::zeros());
    EXPECT_EQ(kernel.evaluate(zero, upper, force), 0.);
    expect_vector(force[0], {p, 0, 0});
}

TEST(EAMDifference, EvaluateExcludesAReferenceAtCutoffEvenWhenTheCurrentBondIsInside)
{
    const std::array lower{Vec3::zeros(), Vec3{4, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 4, 0, 1, Preload::Objective);
    const std::array u{Vec3::zeros(), Vec3{-1, 0, 0}};
    std::array<Vec3, 3> force{};
    EXPECT_EQ(kernel.evaluate(u, std::array{Vec3{10, 0, 0}}, force), 0.);
    for (const auto& f : force)
        expect_vector(f, Vec3::zeros());
}

TEST(EAMDifference, EvaluateKeepsSmallCrossForcesBesideALargeRotatedPreload)
{
    // Turn a strongly repulsive bond from x to y. Its preload has zero x component
    // and zero energy change. The upper atom at (a,0,0) has density 1+Q. The
    // lower atoms have densities P+1 and P+Q instead of P in isolation.
    constexpr double h = 1. / 1024;
    const std::array lower{Vec3::zeros(), Vec3{h, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, .65, 3, Preload::Objective);
    const std::array u{Vec3::zeros(), Vec3{-h, h, 0}};
    const double ratio = a / std::hypot(a, h);
    const double p = std::pow(a / h, 6);
    const double q = std::pow(ratio, 6);
    const double density_change = 1 / (std::sqrt(p + 1) + std::sqrt(p)) + q / (std::sqrt(p + q) + std::sqrt(p));
    const double energy =
        eps * (1 + std::pow(ratio, 9) - 2 * std::pow(a / 6.5, 9) - c * (density_change + std::sqrt(1 + q)));
    std::array<Vec3, 3> force{};
    EXPECT_NEAR(kernel.evaluate(u, std::array{Vec3{a, 0, 0}}, force), energy, 1e-13);
    EXPECT_NEAR(force[0].x(), eps / a * (-9 + 3 * c * (1 / std::sqrt(p + 1) + 1 / std::sqrt(1 + q))), 1e-13);
}

TEST(EAMDifference, RemapSeparatesSignedGeometricEnergyFromLinearWork)
{
    // At r=a/2 the isolated dimer's p*r is negative. With delta=(r/2,r,0)
    // the reference force does -p*r/2 work and the quadratic term is 5*p*r/8.
    const double r = a / 2;
    const double pr = eps * (-9 * 512 + 6 * c * 8);
    const std::array lower{Vec3::zeros(), Vec3{r, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, .65, 1, Preload::Objective);
    const std::array u{Vec3::zeros(), Vec3{r / 2, r, 0}};
    const auto terms = kernel.remap(lower, u, std::array{Vec3{20, 0, 0}});
    EXPECT_EQ(terms.rule, Preload::Objective);
    EXPECT_NEAR(terms.preload_work, -.5 * pr, 1e-13);
    EXPECT_NEAR(terms.geometric, .625 * pr, 1e-13);
    EXPECT_EQ(terms.original, terms.reference);
    EXPECT_EQ(terms.mapped, terms.lower);
}

TEST(EAMDifference, EvaluateRejectsQuadraticOverflowBeforePublishingAndCanRetry)
{
    // The linear work is finite. Only the quadratic term overflows the returned energy.
    const std::array lower{Vec3::zeros(), Vec3{1e-25, 0, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, 0, 1, Preload::Objective);
    const std::array u{Vec3::zeros(), Vec3{1e20, 0, 0}};
    const std::array upper{Vec3{10, 0, 0}};
    const Vec3 sentinel{9, 8, 7};
    std::array force{sentinel, sentinel, sentinel};
    EXPECT_THROW((void)kernel.evaluate(u, upper, force), std::invalid_argument);
    for (const auto& f : force)
        expect_vector(f, sentinel);
    EXPECT_EQ(kernel.evaluate(zero, upper, force), 0.);
}

TEST(EAMDifference, EvaluateResolvesAWeakReferenceBondBetweenOpposingRepulsions)
{
    // The two near sites are mirror images about the arm (a,-a,0). Their
    // forces on the center cancel exactly. Only the arm of length sqrt(2)*a
    // remains, with the site densities below and direction (1,-1,0)/sqrt(2).
    constexpr double h = 1. / 1024;
    const std::array lower{Vec3::zeros(), Vec3{h, h, 0}, Vec3{a, -a, 0}, Vec3{-h, -h, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, .65, 6, Preload::Objective);
    const double center = (2 * std::pow(a / h, 6) + 1) / 8;
    const double tip = (2 * std::pow(a / std::hypot(a, h), 6) + 1) / 8;
    const double x =
        eps / (2 * a) * (-9 / std::pow(2., 4.5) + 3 * c / 8 * (1 / std::sqrt(center) + 1 / std::sqrt(tip)));
    std::array<Vec3, 4> u{};
    u.fill(Vec3::zeros());
    std::array<Vec3, 5> force{};
    EXPECT_EQ(kernel.evaluate(u, std::array{Vec3{0, 0, 20}}, force), 0.);
    expect_vector(force[0], {x, -x, 0});
}

TEST(EAMDifference, EvaluateRetainsProductTailsForARotatedRepulsiveDimer)
{
    // A quarter turn sends (x,y) to (-y,x). Both displacement components
    // are exact binary fractions. The large linear work and quadratic
    // energy must cancel even though their individual products round.
    constexpr double x = 0x1.27425aeb3a9p-11;
    constexpr double y = 0x1.7f3ac2bf454p-12;
    const std::array lower{Vec3::zeros(), Vec3{x, y, 0}};
    EAMDifference kernel(copper, lower, 1, 6.5, .65, 1, Preload::Objective);
    const std::array u{Vec3::zeros(), Vec3{-x - y, x - y, 0}};
    std::array<Vec3, 3> force{};
    EXPECT_EQ(kernel.evaluate(u, std::array{Vec3{0, 0, 20}}, force), 0.);
}

TEST(EAMDifference, SlowStiffnessSplitsAnObliqueDimerUnderEitherSignOfPreload)
{
    // For V = eps*(q^3 - 2*c*q) up to a constant, q=(a/r)^3, the Hessian is
    // alpha I + (beta-alpha) n n^T, alpha=V'/r, beta=V''. Only alpha I is fast.
    const Vec3 n{2. / 3, -1. / 3, 2. / 3};
    constexpr std::array weights{-.25, .75, .5, -.5};
    constexpr std::array jump{.75, -1.25};
    for (double r : {a, a / 2})
    {
        const std::array sites{Vec3::zeros(), n * r};
        const EAMDifference linear(copper, sites, 1, 6.5, .65, 1);
        const EAMDifference objective(copper, sites, 1, 6.5, .65, 1, Preload::Objective);
        const auto full = linear.slow_stiffness(weights, 2);
        const auto slow = objective.slow_stiffness(weights, 2);
        ASSERT_EQ(full.size(), 36U);
        ASSERT_EQ(slow.size(), 36U);
        EXPECT_EQ(full, ATV::cpu::multiscale::internal::projected_stiffness(copper, sites, weights, 2, 6.5, .65));
        const double q = std::pow(a / r, 3);
        const double alpha = eps * q / (r * r) * (-9 * q * q + 6 * c);
        const double beta = eps * q / (r * r) * (90 * q * q - 24 * c);
        for (int i = 0; i < 6; ++i)
        {
            for (int j = 0; j < 6; ++j)
            {
                const double scale = jump[i / 3] * jump[j / 3];
                const double axial = scale * (beta - alpha) * n[i % 3] * n[j % 3];
                const double fast = i % 3 == j % 3 ? scale * alpha : 0.;
                EXPECT_NEAR(full[6 * i + j], axial + fast, 1e-12);
                EXPECT_NEAR(slow[6 * i + j], axial, 1e-12);
                EXPECT_EQ(slow[6 * i + j], slow[6 * j + i]);
            }
        }
    }
}

TEST(EAMDifference, SlowStiffnessKeepsTheReferenceBondAndLeavesTheFastForceUnchanged)
{
    const std::array sites{Vec3::zeros(), Vec3{a, 0, 0}};
    EAMDifference kernel(copper, sites, 1, 6.5, .65, 1, Preload::Objective);
    std::array weights{0., 1.};
    const auto reference = kernel.slow_stiffness(weights, 1);
    // Remove the current bond. The reference preload remains along the rotated arm.
    const std::array u{Vec3::zeros(), Vec3{-a, 3 * a, 0}};
    const std::array upper{Vec3{0, 0, 20}};
    std::array<Vec3, 3> before{};
    std::array<Vec3, 3> after{};
    const double energy = kernel.evaluate(u, upper, before);
    expect_vector(before[0], {0, 3 * eps / a * (6 * c - 9), 0});
    EXPECT_THROW((void)kernel.slow_stiffness(weights, 2), std::invalid_argument);
    EXPECT_EQ(kernel.slow_stiffness(weights, 1), reference);
    EXPECT_EQ(weights, (std::array{0., 1.}));
    EXPECT_EQ(kernel.evaluate(u, upper, after), energy);
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ((after[i] - before[i]).norm(), 0.);
}

TEST(EAMDifference, SlowStiffnessRejectsInvalidMapsHardCutoffsAndIsolatedSites)
{
    const std::array sites{Vec3::zeros(), Vec3{a, 0, 0}};
    const std::array isolated{sites[0], sites[1], Vec3{0, 0, 10}};
    for (auto rule : {Preload::Linear, Preload::Objective})
    {
        const EAMDifference kernel(copper, sites, 1, 6.5, .65, 1, rule);
        EXPECT_THROW((void)kernel.slow_stiffness({}, 0), std::invalid_argument);
        EXPECT_THROW((void)kernel.slow_stiffness(std::array{1.}, 1), std::invalid_argument);
        EXPECT_THROW((void)kernel.slow_stiffness(std::array<double, 514>{}, 257), std::invalid_argument);
        for (double w : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(), 1e200})
            EXPECT_THROW((void)kernel.slow_stiffness(std::array{0., w}, 1), std::invalid_argument);
        const EAMDifference hard(copper, sites, 1, 6.5, 0, 1, rule);
        const EAMDifference empty(copper, isolated, 1, 6.5, .65, 1, rule);
        EXPECT_THROW((void)hard.slow_stiffness(std::array{0., 1.}, 1), std::invalid_argument);
        EXPECT_THROW((void)empty.slow_stiffness(std::array{0., 1., 0.}, 1), std::invalid_argument);
    }
}

TEST(EAMDifference, SlowStiffnessRejectsOverflowInTheSubtractionAlone)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    // At r=a, V''=-0.81365 and V'/r=0.21624 eV/Angstrom^2. With this
    // jump the axial K is -1.595e308, while the slow entry is -2.019e308.
    const std::array sites{Vec3::zeros(), Vec3{a, 0, 0}};
    constexpr std::array weights{0., 1.4e154};
    const EAMDifference linear(copper, sites, 1, 6.5, .65, 1);
    const EAMDifference objective(copper, sites, 1, 6.5, .65, 1, Preload::Objective);
    EXPECT_TRUE(std::isfinite(linear.slow_stiffness(weights, 1).at(0)));
    EXPECT_THROW((void)objective.slow_stiffness(weights, 1), std::invalid_argument);
}
