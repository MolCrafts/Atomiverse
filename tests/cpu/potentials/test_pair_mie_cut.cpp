#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/cpu/potentials/pair_mie_cut.h"
#include "cpu/potentials/pair_virial_helpers.h"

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
    EXPECT_THROW(PairMieCut(1, 10, 500, 6, 3), std::invalid_argument);
    EXPECT_THROW(PairMieCut({{{1, 1}, {1, 1, 12, 6}}}, 3),
                 std::invalid_argument);
    EXPECT_THROW(PairMieCut({{{-1, 0}, {1, 1, 12, 6}}}, 3),
                 std::invalid_argument);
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
} // namespace
