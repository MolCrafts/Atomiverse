#include "atomiverse/cpu/potentials/pair_sdk.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::PairSDK;
namespace pt = atv_test::potentials;

TEST(PairSDK, ConstructorRejectsInvalidCoefficients)
{
    EXPECT_THROW(PairSDK(1, 1, 3, false, {0, 0, 1.1}), std::invalid_argument);
    EXPECT_THROW(PairSDK(-1, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK(1, 0, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK(1, 1, 0), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {1, 1}}, {{1, 1}, {2, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {1, 1}}, {{1, 0}, {2, 1}}, {{0, 1}, {2, 1}}}, 3), std::invalid_argument);
}

TEST(PairSDK, LaunchSelectsCrossWellAndTruncatesAtPairRadius)
{
    for (bool shift : {false, true})
    {
        for (double r : {1., std::cbrt(1.5), 2.})
        {
            cpu::Frame f(2);
            f.box = cpu::Box::cubic(12);
            f.span(kAtom_x)[1] = r;
            f.span(kAtom_type)[0] = 1;
            f.span(kAtom_type)[1] = 0;
            PairSDK pair({{{0, 0}, {1, 1}}, {{1, 1}, {1, 1, 4}}, {{0, 1}, {2, 1, 2}}}, 3, shift);
            EXPECT_EQ(pair.pair_cutoff(), 4);
            double energy = 0.0;
            pt::Voigt stress;
            pt::run_style(pair, f, energy, stress);
            double offset = shift ? 13.5 * (1. / 512 - 1. / 64) : 0;
            EXPECT_NEAR(energy, r == 2 ? 0 : (r == 1 ? 0 : -2) - offset, 1e-13);
            EXPECT_NEAR(f.span(kAtom_fx)[0], r == 1 ? -40.5 : 0, 1e-12);
        }
    }
}

TEST(PairSDK, LaunchScalesOneFour)
{
    auto f = pt::four_atom_chain();
    PairSDK pair(1, 1, 5, false, {0, 0, 0.5});
    double energy = 0.0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_NEAR(energy, 3.375 * (std::pow(4.5, -9) - std::pow(4.5, -6)), 1e-16);
    EXPECT_EQ(f.span(kAtom_fx)[1], 0);
}

TEST(PairSDK, LaunchRejectsUnknownType)
{
    auto f = pt::four_atom_chain();
    f.span(kAtom_type)[3] = 1;
    PairSDK pair({{{0, 0}, {1, 1}}}, 5);
    double energy = 0.0;
    pt::Voigt stress;
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
}

TEST(PairSDK, LaunchVirialMatchesEnergyDerivative)
{
    pt::expect_virial_trace_is_minus_three_v_dedv([] { return PairSDK{1, 1, pt::kVirialCutoff, true}; },
                                                  [](double scale) { return pt::cluster(scale); }, 0.01);
}

TEST(PairSDK, LaunchGathersPermutedNeighborsAcrossCutoff)
{
    cpu::Frame f(10);
    f.box = cpu::Box::cubic(20);
    auto pairs = atv_test::all_pairs_half(f.nlocal());
    pairs.inum = 1;
    // The first row has nine neighbors, including a scalar tail.
    for (int j = 1; j <= 9; ++j)
    {
        pairs.neighbors[j - 1] = (j * 2) % 9 + 1;
        f.span(kAtom_x)[j] = j % 2 ? 1 : 3;
        f.span(kAtom_y)[j] = j % 2 ? 2 : 0;
        f.span(kAtom_z)[j] = 2;
    }
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    PairSDK pair(1, 3, 3.5, true);
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, true, false});
    // At r = sigma, the 9-6 force multiplier is 3 * 6.75 / sigma^2.
    for (int j = 1; j <= 9; ++j)
    {
        EXPECT_NEAR(f.span(kAtom_fx)[j], j % 2 ? 2.25 : 0, 1e-12);
        EXPECT_NEAR(f.span(kAtom_fy)[j], j % 2 ? 4.5 : 0, 1e-12);
        EXPECT_NEAR(f.span(kAtom_fz)[j], j % 2 ? 4.5 : 0, 1e-12);
    }
    EXPECT_NEAR(f.span(kAtom_fx)[0], -11.25, 1e-12);
    // Only the five active lanes contribute the shift at r = sigma.
    const double t = std::pow(3. / 3.5, 3);
    EXPECT_NEAR(f.meta.get(kEnergyPair), 5 * 6.75 * t * t * (1 - t), 1e-12);
}

TEST(PairSDK, LaunchRejectsCoincidenceInsideForceBatch)
{
    auto f = pt::cluster(1.);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        f.span(key)[1] = f.span(key)[0];
    auto pairs = atv_test::all_pairs_half(f.nlocal());
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    PairSDK pair(1, 1, pt::kVirialCutoff);
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f, 0, 0, true, false}), std::runtime_error);
}

TEST(PairSDK, LaunchHonorsIndependentForceAndStressRequests)
{
    pt::expect_force_and_stress_requests_independent(PairSDK{1, 1, pt::kVirialCutoff});
}
} // namespace
