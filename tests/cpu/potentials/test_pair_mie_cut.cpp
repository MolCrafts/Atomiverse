#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/cpu/potentials/pair_mie_cut.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace {
using namespace ATV;
using cpu::PairMieCut;
namespace pt = atv_test::potentials;

TEST(PairMieCut, ConstructorRejectsInvalidCoefficients) {
    EXPECT_THROW(PairMieCut(1, 1, 6, 6, 3), std::invalid_argument);
    EXPECT_THROW(PairMieCut(1, 1, 12, 0, 3), std::invalid_argument);
    EXPECT_THROW(PairMieCut(-1, 1, 12, 6, 3), std::invalid_argument);
    EXPECT_THROW(PairMieCut(1, 0, 12, 6, 3), std::invalid_argument);
    EXPECT_THROW(
        PairMieCut(1, 1, 12, 6, std::numeric_limits<double>::infinity()),
        std::invalid_argument);
    // A requested shift must be representable even on the radial path.
    EXPECT_THROW(PairMieCut(1, 10, 500, 6, 2, true), std::invalid_argument);
    EXPECT_THROW(PairMieCut({{{1, 1}, {1, 1, 12, 6}}}, 3),
                 std::invalid_argument);
    EXPECT_THROW(PairMieCut({{{-1, 0}, {1, 1, 12, 6}}}, 3),
                 std::invalid_argument);
}

TEST(PairMieCut, CoefficientsPreserveOverrideShiftAndShellWeights) {
    constexpr std::array weights{0.25, 0.5, 0.75};
    const PairMieCut pair({{{0, 0}, {1, 1, 13.5, 5.25}},
                           {{1, 1}, {2, 1, 10, 6}},
                           {{1, 0}, {1, 1, 12, 6, 2}}},
                          3, "geometric", true, weights);
    const auto& table = pair.coefficients();
    ASSERT_EQ(table.width, 2u);
    ASSERT_EQ(table.entries.size(), 4u);
    EXPECT_EQ(table.weights, weights);
    EXPECT_EQ(table.max_cutoff, pair.pair_cutoff());
    EXPECT_FALSE(table.lj);
    for (int index : {1, 2}) {
        const auto& cross = table.entries[index];
        EXPECT_EQ(cross.rc2, 4);
        // At sigma the unshifted 12-6 energy vanishes and r F = 24.
        const auto value = cross.radial(1, table.weights[0]);
        EXPECT_NEAR(value.energy, 1.0 / 64 - 1.0 / 4096, 1e-15);
        EXPECT_NEAR(value.fpair, 6, 1e-14);
    }
}

TEST(PairMieCut, DeclareGhostsRequiresTypeOnlyForTable) {
    PairMieCut scalar(1, 1, 12, 6, 3);
    PairMieCut typed({{{0, 0}, {1, 1, 12, 6}}}, 3);
    EXPECT_TRUE(scalar.declare_ghosts().empty());
    EXPECT_EQ(typed.declare_ghosts().size(), 1u);
}

TEST(PairMieCut, LaunchNormalizesFractionalWellAndShiftsOnlyEnergy) {
    constexpr double n = 13.5, m = 5.25;
    for (bool shift : {false, true}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_x)[1] = std::pow(n / m, 1 / (n - m));
        PairMieCut pair(2, 1, n, m, 2, shift);
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        double offset = 2 * n / (n - m) * std::pow(n / m, m / (n - m))
                        * (std::pow(0.5, n) - std::pow(0.5, m));
        EXPECT_NEAR(energy, -2 - (shift ? offset : 0), 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0], 0, 1e-12);
    }
}

TEST(PairMieCut, LaunchPreservesWellForAdjacentExponents) {
    const double n = std::nextafter(6., 7.);
    for (bool shift : {false, true}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_x)[1] = std::exp(1. / 6);
        PairMieCut pair(1, 1, n, 6, 3, shift);
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        // As n approaches m, U(r) tends to -m e log(r) / r^m.
        const double offset = -6 * std::exp(1.) * std::log(3.) / 729;
        EXPECT_NEAR(energy, -1 - (shift ? offset : 0), 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0], 0, 1e-12);
    }
}

TEST(PairMieCut, LaunchKeepsSteepZeroCrossingFinite) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 0.125;
    PairMieCut pair(1, 0.125, 360, 6, 3);
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, 0);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -2880 * std::pow(60., 1. / 59), 1e-11);
}

TEST(PairMieCut, LaunchUsesRatiosWhenCachedPowersOverflow) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 4;
    PairMieCut pair(1, 4, 520, 6, 5);
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, 0);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -130 * std::pow(520. / 6, 6. / 514),
                1e-12);

    PairMieCut steep(1, 10, 500, 6, 3);
    f.span(kAtom_x)[1] = 2.5;
    pt::run_style(steep, f, energy, stress);
    const double scale = 500. / 494 * std::pow(500. / 6, 6. / 494);
    EXPECT_NEAR(energy / std::pow(4., 500), scale, 1e-14);
}

TEST(PairMieCut, LaunchScalesOverflowingRatioPowerByWellDepth) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 0.5;
    PairMieCut pair(0x1p-1000, 1, 1100, 6, 3);
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    // epsilon * 2^1100 = 2^100. The 2^-994 attraction is below one ulp.
    const double u = 0x1p100 * (1100. / 1094) * std::pow(1100. / 6, 6. / 1094);
    EXPECT_NEAR(energy / u, 1, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0] / (-2200 * u), 1, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1] / (2200 * u), 1, 1e-12);
    EXPECT_NEAR(stress.v[0] / (1100 * u), 1, 1e-12);
}

TEST(PairMieCut, LaunchRetainsAttractionForLargeExponentRatios) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 2;
    PairMieCut pair(1, 1, 1e18, 6, 3);
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, -1. / 64);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 3. / 64);
}

TEST(PairMieCut, LaunchPreservesTinyMixedWellDepth) {
    // Both equal and unequal well depths underflow if multiplied first.
    for (double ratio : {1., 4.}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_type)[1] = 1;
        f.span(kAtom_x)[1] = 0.5;
        PairMieCut pair({{{0, 0}, {1e-170 / ratio, 1, 570, 6}},
                         {{1, 1}, {1e-170 * ratio, 1, 570, 6}}},
                        3);
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        const double expected =
            std::ldexp(1e-170, 570) * 570 / 564 * std::pow(95., 1. / 94);
        EXPECT_NEAR(energy, expected, 1e-11);
        EXPECT_NEAR(f.span(kAtom_fx)[0], -1140 * expected, 1e-8);
    }
}

TEST(PairMieCut, LaunchRetainsDepthWhenCubedSizeRatioUnderflows) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_x)[1] = 0.5;
    PairMieCut pair(
        {{{0, 0}, {1e300, 1e-110, 120, 6}}, {{1, 1}, {1e300, 1, 120, 6}}}, 3,
        "sixthpower");
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    // Mixed epsilon is 2e-30 and (sigma/r)^6 is 32 to double precision.
    const double scale = 2e-30 * 120 / 114 * std::pow(20., 1. / 19);
    const double repulsion = std::ldexp(1., 100);
    EXPECT_NEAR(energy, scale * (repulsion - 32), 1e-11);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -2 * scale * (120 * repulsion - 6 * 32),
                1e-8);
}

TEST(PairMieCut, LaunchPreservesMixedExponentGap) {
    // Unequal diagonals whose independently rounded sixth-power means coincide.
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_type)[1] = 1;
        const double m =
            std::pow((std::pow(5., 6) + std::pow(9., 6)) / 2, 1. / 6);
        f.span(kAtom_x)[1] = std::exp(1. / m);
        PairMieCut pair({{{0, 0}, {1, 1, std::nextafter(5., 6.), 5}},
                         {{1, 1}, {1, 1, std::nextafter(9., 10.), 9}}},
                        3, "sixthpower");
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_NEAR(energy, -1, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0], 0, 1e-12);
    }
    for (const char* mix : {"arithmetic", "geometric", "sixthpower"}) {
        for (double x : {5., 6., 9., 10.}) {
            cpu::Frame f(2);
            f.box = cpu::Box::cubic(12);
            f.span(kAtom_type)[1] = 1;
            f.span(kAtom_x)[1] = std::exp(1. / x);
            PairMieCut pair({{{0, 0}, {1, 1, x, std::nextafter(x, 0.)}},
                             {{1, 1}, {1, 1, std::nextafter(x, x + 1), x}}},
                            3, mix);
            double energy;
            pt::Voigt stress;
            pt::run_style(pair, f, energy, stress);
            EXPECT_NEAR(energy, -1, 1e-13);
            EXPECT_NEAR(f.span(kAtom_fx)[0], 0, 1e-12);
        }
    }
}

TEST(PairMieCut, LaunchResolvesTinyPowers) {
    for (double m : {1e-17, 1e-12}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_x)[1] = 2;
        PairMieCut pair(1 / m, 1, 2 * m, m, 3);
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        // For n = 2m the normalization is exactly four.
        const double z = -m * std::log(2.);
        EXPECT_NEAR(energy, 4 * std::exp(z) * std::expm1(z) / m, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0],
                    -2 * (2 * std::exp(2 * z) - std::exp(z)), 1e-13);
    }
}

TEST(PairMieCut, LaunchRejectsOnlyInteractingCoincidentSites) {
    for (bool direct : {false, true}) {
        auto f = pt::four_atom_chain();
        f.span(kAtom_x)[3] = 0;
        f.span(kAtom_type)[3] = 1;
        auto pairs = pt::all_pairs_half(4);
        // Extra unused storage exceeds the cached special-row budget.
        if (direct)
            pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &pairs;
        // The last positive depth times n underflows to zero.
        for (auto [depth, n, m] :
             {std::array{0., 13.5, 5.25}, std::array{1., 13.5, 5.25},
              std::array{1e-200, 2e-200, 1e-200}}) {
            for (double weight : {0., 0.5, 1.}) {
                PairMieCut pair({{{0, 0}, {1, 1, 12, 6}},
                                 {{1, 1}, {1, 1, 12, 6}},
                                 {{0, 1}, {depth, 1, n, m}}},
                                5, "geometric", false, {0, 0, weight});
                pair.build({ctx, f});
                if (depth && weight) {
                    EXPECT_THROW(pair.launch({ctx, f, 0, 0}),
                                 std::runtime_error);
                } else {
                    pair.launch({ctx, f, 0, 0});
                    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
                    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
                }
            }
        }
    }
}

TEST(PairMieCut, LaunchMatchesLennardJonesForceAndVirial) {
    auto f = pt::cluster(1);
    PairMieCut pair(1, 1, 12, 6, pt::kVirialCutoff);
    const auto ref =
        pt::reference_virial(f, pt::kVirialCutoff, [](int, int, double r2) {
            const double s = std::pow(r2, -3);
            return 24 * s * (2 * s - 1) / r2;
        });
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(stress.v[k], ref.v[k],
                    1e-11 * std::max(1., std::abs(ref.v[k])));
}

TEST(PairMieCut, LaunchExcludesMixedPairAtCommonCutoff) {
    for (const char* mix : {"arithmetic", "geometric", "sixthpower"}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_type)[1] = 1;
        f.span(kAtom_x)[1] = 0.125;
        PairMieCut pair({{{0, 0}, {1, 0.1, 12, 6}}, {{1, 1}, {1, 0.1, 12, 6}}},
                        0.125, mix);
        EXPECT_EQ(pair.pair_cutoff(), 0.125);
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_EQ(energy, 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
    }
}

TEST(PairMieCut, LaunchUsesCrossOverrideAndStrictPairCutoff) {
    for (bool cross : {false, true}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_type)[0] = 1;
        f.span(kAtom_type)[1] = 0;
        f.span(kAtom_x)[1] = 1;
        std::map<std::pair<int, int>, std::vector<double>> coeffs = {
            {{0, 0}, {1, 0.5, 9, 4, 2}}, {{1, 1}, {4, 2, 16, 9, 4}}};
        if (cross)
            coeffs[{0, 1}] = {1, 2, 10, 5, 1};
        PairMieCut pair(coeffs, 3);
        EXPECT_DOUBLE_EQ(pair.pair_cutoff(), 4);
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_DOUBLE_EQ(energy, 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], cross ? 0 : -48);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], cross ? 0 : 48);
    }
}

TEST(PairMieCut, LaunchScalesOnlyTheOneFourSurvivor) {
    auto f = pt::four_atom_chain();
    PairMieCut pair(1, 1, 12, 6, 5, false, {0, 0, 0.5});
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    const double s = std::pow(4.5, -6);
    EXPECT_NEAR(energy, 2 * s * (s - 1), 1e-16);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 12 * s * (1 - 2 * s) / 4.5, 1e-16);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
}

TEST(PairMieCut, LaunchRejectsUnresolvedFrameType) {
    auto f = pt::four_atom_chain();
    f.span(kAtom_type)[3] = 1;
    PairMieCut pair({{{0, 0}, {1, 1, 12, 6}}}, 5);
    double energy;
    pt::Voigt stress;
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
}

TEST(PairMieCut, LaunchMatchesScalarPowersForCloseExponents) {
    constexpr double n = 6.01, m = 6;
    const double scale = n / (n - m) * std::pow(n / m, m / (n - m));
    auto f = pt::cluster(1);
    PairMieCut pair(1, 1, n, m, pt::kVirialCutoff);
    const auto ref =
        pt::reference_virial(f, pt::kVirialCutoff, [&](int, int, double r2) {
            return scale
                   * (n * std::pow(1 / r2, n / 2) - m * std::pow(1 / r2, m / 2))
                   / r2;
        });
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(stress.v[k], ref.v[k], 1e-9 * std::abs(ref.v[k]));
}
} // namespace
