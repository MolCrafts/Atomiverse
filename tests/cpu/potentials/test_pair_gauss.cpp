#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>

#include "atomiverse/cpu/potentials/pair_gauss.h"
#include "cpu/potentials/pair_virial_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairGauss;
namespace pt = atv_test::potentials;

TEST(PairGauss, LaunchRetainsDistinctOverlappingSites)
{
    cpu::Frame f(2);
    PairGauss pair(2, 1, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    // U(0) = -A, with zero gradient and virial by symmetry.
    EXPECT_EQ(energy, -2);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.trace(), 0);
}

TEST(PairGauss, ConstructorPreservesTypedInputsBeforeMixing)
{
    const PairGauss::Coeffs rows{{{0, 0}, {1, 0.5, 1}}, {{1, 1}, {-4, 2, 4}}};
    const std::array<double, 3> weights{0, 0.5, 1};
    const PairGauss pair(rows, 3, "sixthpower", true, weights);
    EXPECT_EQ(pair.coeffs(), rows);
    EXPECT_EQ(pair.default_cutoff(), 3);
    EXPECT_EQ(pair.mix(), "sixthpower");
    EXPECT_TRUE(pair.shift());
    EXPECT_EQ(pair.special(), weights);
    EXPECT_FALSE(pair.amplitude().has_value());
    EXPECT_FALSE(pair.B().has_value());
}

TEST(PairGauss, ConstructorRejectsInvalidWells)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairGauss(inf, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss(1, 0, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss(1, -1, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss(1, inf, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss(1, 1, 0), std::invalid_argument);
    EXPECT_THROW(PairGauss(1, 1, 1e200), std::invalid_argument);
    EXPECT_THROW(PairGauss(1e200, 1e200, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss(1, 1, 3, false, {0, 1.1, 1}), std::invalid_argument);
    EXPECT_THROW(PairGauss(1, 1, 3, false, {0, 1, -1}), std::invalid_argument);
}

TEST(PairGauss, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(PairGauss({}, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss({{{0, 0}, {1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss({{{0, 0}, {1, 2, -1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss({{{1, 1}, {1, 2}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss({{{-1, 0}, {1, 2}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairGauss({{{0, 0}, {1, 2}}}, 3, "linear"), std::invalid_argument);
    EXPECT_THROW(PairGauss({{{0, 0}, {1, 2}}, {{1, 1}, {1, 2}}, {{0, 1}, {1, 1}}, {{1, 0}, {1, 2}}}, 3),
                 std::invalid_argument);
}

TEST(PairGauss, DeclareGhostsReadsTypesOnlyForTables)
{
    PairGauss scalar(1, 1, 3);
    PairGauss typed({{{0, 0}, {1, 1}}, {{1, 1}, {1, 2}}, {{1, 0}, {1, 2, 4}}}, 3);
    EXPECT_TRUE(scalar.declare_ghosts().empty());
    EXPECT_EQ(typed.declare_ghosts().size(), 1u);
    EXPECT_EQ(typed.pair_cutoff(), 4);
}

TEST(PairGauss, LaunchMixesSignedDepthAndWidthBeforeShifting)
{
    // Geometric mixing gives A=-2, B=1 and rc=2. At r=1, U=2/e
    // and the force on the left site is -4/e, independent of shifting.
    for (bool shift : {false, true})
    {
        cpu::Frame f(2);
        f.span(kAtom_type)[1] = 1;
        f.span(kAtom_x)[1] = 1;
        PairGauss pair({{{0, 0}, {1, 0.5, 1}}, {{1, 1}, {-4, 2, 4}}}, 3, "geometric", shift);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_NEAR(energy, 2 / std::numbers::e - (shift ? 2 * std::exp(-4.) : 0), 1e-14);
        EXPECT_NEAR(f.span(kAtom_fx)[0], -4 / std::numbers::e, 1e-14);
        EXPECT_NEAR(f.span(kAtom_fx)[1], 4 / std::numbers::e, 1e-14);
        EXPECT_NEAR(stress.v[0], 4 / std::numbers::e, 1e-14);
    }
}

TEST(PairGauss, LaunchPreservesScaledSubnormalExponential)
{
    // At r = 1 the analytic energy is -A exp(-B) and the force on the
    // left site is -2 B times that energy. Only exp(-710) is subnormal.
    cpu::Frame f(2);
    f.span(kAtom_x)[1] = 1;
    PairGauss pair(1e300, 710, 2);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    const auto expected = static_cast<double>(-1e300L * std::exp(-710.L));
    EXPECT_NEAR(energy, expected, 1e-12 * std::abs(expected));
    EXPECT_NEAR(f.span(kAtom_fx)[0], -1420 * expected, 1e-12 * std::abs(1420 * expected));
}

TEST(PairGauss, LaunchExcludesCutoffAndZeroDepth)
{
    for (double amplitude : {0., 2.})
    {
        cpu::Frame f(2);
        f.span(kAtom_x)[1] = amplitude == 0 ? 1 : 2;
        PairGauss pair(amplitude, 1, 2);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_EQ(energy, 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_EQ(stress.trace(), 0);
    }
}
} // namespace
