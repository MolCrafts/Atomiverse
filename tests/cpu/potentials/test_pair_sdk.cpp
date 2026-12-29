#include "atomiverse/cpu/potentials/pair_sdk.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <tuple>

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

TEST(PairSDK, ConstructorRejectsMalformedAndUnrepresentableRows)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairSDK({{{0, 0}, {"lj12_7", 1, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {"lj12_4", inf, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {"lj12_5", 1, inf}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {"lj12_6", 1, 1, 0}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {"lj12_4", 1, 1, inf}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {"lj12_5", 1, 1e30}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairSDK({{{0, 0}, {"lj12_6", 1, 1, 1e-30}}}, 3, true), std::invalid_argument);
}

TEST(PairSDK, LaunchNormalizesEachWellAndExcludesTheCutoff)
{
    // Setting U'(r) = 0 gives r_min/sigma = (n/m)^(1/(n-m)) and U_min = -epsilon.
    for (const auto& [label, n, m] :
         {std::tuple{"lj9_6", 9, 6}, {"lj12_4", 12, 4}, {"lj12_5", 12, 5}, {"lj12_6", 12, 6}})
    {
        SCOPED_TRACE(label);
        const double ratio = static_cast<double>(n) / m;
        const double minimum = 1.1 * std::pow(ratio, 1. / (n - m));
        const double c = static_cast<double>(n) / (n - m) * std::pow(ratio, static_cast<double>(m) / (n - m));
        const double offset = c * 1.7 * (std::pow(0.55, n) - std::pow(0.55, m));
        for (double r : {minimum, 2.0})
        {
            cpu::Frame f(2);
            f.box = cpu::Box::cubic(12);
            f.span(kAtom_x)[1] = r;
            PairSDK pair({{{0, 0}, {label, 1.7, 1.1, 2.0}}}, 3, true);
            double energy = 0;
            pt::Voigt stress;
            pt::run_style(pair, f, energy, stress);
            EXPECT_NEAR(energy, r == 2 ? 0 : -1.7 - offset, 1e-12);
            EXPECT_NEAR(f.span(kAtom_fx)[0], 0, 1e-12);
            EXPECT_NEAR(stress.trace(), 0, 1e-12);
        }
    }
}

TEST(PairSDK, LaunchWeightsReversedCrossRowWithCachedAndDirectSpecials)
{
    // At sigma, U = 0 and r F = C epsilon (n-m). The shift scales with the force weight.
    for (bool direct : {false, true})
    {
        auto f = pt::four_atom_chain();
        f.span(kAtom_type)[3] = 1;
        auto rows = pt::only_14();
        if (direct)
        {
            // An oversized neighbor buffer selects direct lookup. Only the first slot is live.
            rows.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        }
        cpu::Context ctx;
        ctx.md.pair_list = &rows;
        PairSDK pair({{{0, 0}, {0, 1, 3}}, {{1, 0}, {"lj12_5", 2, 4.5}}, {{1, 1}, {"lj12_4", 1, 1}}}, 9, true,
                     {0, 0, 0.5});
        pair.build({ctx, f});
        pair.launch({ctx, f, 0, 0});
        const double c = 12. / 7 * std::pow(12. / 5, 5. / 7);
        EXPECT_NEAR(f.meta.get(kEnergyPair), c * (1. / 32 - 1. / 4096), 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[0], -7 * c / 4.5, 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[3], 7 * c / 4.5, 1e-12);
        EXPECT_NEAR(f.meta.get(kStress)[0], 7 * c, 1e-12);
    }
}

TEST(PairSDK, LaunchRejectsOnlyActiveTypedCoincidences)
{
    for (bool stress : {false, true})
    {
        auto f = pt::four_atom_chain();
        f.span(kAtom_x)[3] = 0;
        auto rows = pt::only_14();
        cpu::Context ctx;
        ctx.md.pair_list = &rows;
        PairSDK excluded({{{0, 0}, {"lj12_4", 1, 1}}}, 5, false, {1, 1, 0});
        excluded.build({ctx, f});
        excluded.launch({ctx, f, 0, 0, true, stress});
        PairSDK zero({{{0, 0}, {"lj12_5", 0, 1}}}, 5, true);
        zero.build({ctx, f});
        zero.launch({ctx, f, 0, 0, true, stress});
        EXPECT_EQ(f.meta.get(kEnergyPair), 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        PairSDK active({{{0, 0}, {"lj12_6", 1, 1}}}, 5);
        active.build({ctx, f});
        EXPECT_THROW(active.launch({ctx, f, 0, 0, true, stress}), std::runtime_error);
    }
}

TEST(PairSDK, LaunchKeepsSingleTypedRowInForceOnlyWalk)
{
    auto f = pt::four_atom_chain();
    auto rows = pt::only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &rows;
    PairSDK pair({{{0, 0}, {"lj12_6", 1, 4.5}}}, 5);
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, true, false});
    // At sigma the 12–6 force is 24 epsilon / sigma.
    EXPECT_NEAR(f.span(kAtom_fx)[0], -24 / 4.5, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[3], 24 / 4.5, 1e-12);
}

TEST(PairSDK, LaunchUsesTypedPowersWithIndependentForceAndStressRequests)
{
    pt::expect_force_and_stress_requests_independent(
        PairSDK{{{{0, 0}, {"lj12_4", 1, 0.7}}, {{0, 1}, {"lj12_5", 1, 0.8}}, {{1, 1}, {"lj12_6", 1, 0.9}}},
                pt::kVirialCutoff,
                true});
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
