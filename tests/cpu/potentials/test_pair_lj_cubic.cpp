#include "atomiverse/cpu/potentials/pair_lj_cubic.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::PairLJCubic;
namespace pt = atv_test::potentials;

TEST(PairLJCubic, ConstructorRejectsInvalidRows)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairLJCubic(-1, 1), std::invalid_argument);
    EXPECT_THROW(PairLJCubic(inf, 1), std::invalid_argument);
    EXPECT_THROW(PairLJCubic(1, 0), std::invalid_argument);
    EXPECT_THROW(PairLJCubic(1, inf), std::invalid_argument);
    EXPECT_THROW(PairLJCubic(1, 1e200), std::invalid_argument);
    EXPECT_THROW(PairLJCubic(1, 1e-200), std::invalid_argument);
    EXPECT_THROW(PairLJCubic(1, 1, {1, -0.1, 0}), std::invalid_argument);
    EXPECT_THROW(PairLJCubic(std::vector<LJTypeCoeff>{}), std::invalid_argument);
    EXPECT_THROW(PairLJCubic({{-1, 0, 1, 1}}), std::invalid_argument);
    EXPECT_THROW(PairLJCubic({{0, 0, 1, 1, 3}}), std::invalid_argument);
    EXPECT_THROW(PairLJCubic({{0, 0, 1, 1}, {1, 0, 1, 1}}), std::invalid_argument);
    EXPECT_THROW(PairLJCubic({{2, 2, 1, 1}, {2, 2, 2, 1}}), std::invalid_argument);
    EXPECT_THROW(PairLJCubic({{1, 1, 1, 1}, {0, 1, 2, 1}}), std::invalid_argument);
}

TEST(PairLJCubic, ConstructorDistinguishesUniformAndSingleTypedWell)
{
    constexpr std::array weights{0., 0.5, 1.};
    const PairLJCubic uniform(0.8, 1.25, weights);
    EXPECT_EQ(uniform.epsilon(), 0.8);
    EXPECT_EQ(uniform.sigma(), 1.25);
    EXPECT_EQ(uniform.special(), weights);

    const PairLJCubic typed(uniform.coeffs(), weights);
    EXPECT_FALSE(typed.epsilon());
    EXPECT_FALSE(typed.sigma());
    EXPECT_EQ(typed.special(), weights);
    ASSERT_EQ(typed.coeffs().size(), 1U);
    EXPECT_FALSE(typed.coeffs().front().cutoff);
}

TEST(PairLJCubic, PairCutoffUsesFinalSymmetricOverrides)
{
    PairLJCubic one_based({{1, 1, 1, 5}, {1, 1, 1, 2}});
    EXPECT_NEAR(one_based.pair_cutoff(), 2 * std::pow(26. / 7, 1. / 6) * 67 / 48, 1e-14);
    PairLJCubic pair({{0, 0, 1, 1}, {1, 1, 1, 2}, {0, 1, 1, 5}, {1, 0, 1, 3}});
    EXPECT_NEAR(pair.pair_cutoff(), 3 * std::pow(26. / 7, 1. / 6) * 67 / 48, 1e-14);
}

TEST(PairLJCubic, LaunchMatchesMixedTail)
{
    // LAMMPS 2025.7.22.4.0, units lj, periodic 12 x 13 x 14, run 0.
    // lj/cubic, geometric diagonals (0.8,0.8),(1.2,1.25), types 2,1,
    // x=0,r and equal y,z, norm no. pe=epair, fx by tag, vol*pxx.
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = 1.490753457602895;
    PairLJCubic pair({{0, 0, 0.8, 0.8}, {1, 1, 1.2, 1.25}});
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_NEAR(energy, -0.24096311818798982, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 1.761008668416965, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -1.761008668416965, 1e-12);
    EXPECT_NEAR(stress.v[0], -2.6252297613112603, 1e-12);
}

TEST(PairLJCubic, LaunchMatchesInflectionOnBothSides)
{
    // U'' = 24(26/r^14 - 7/r^8) vanishes at rs. One-sided changes
    // in U' are quadratic, bounded by max |U'''| h²/2 (< 100 h² here).
    const double rs = std::pow(26. / 7, 1. / 6);
    const double slope = 504 / (169 * rs);
    constexpr double h = 1e-6;
    for (double dr : {-h, 0., h})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_x)[1] = rs + dr;
        PairLJCubic pair(1, 1);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_NEAR(energy, -133. / 169 + slope * dr, 1e-12);
        EXPECT_NEAR(f.span(kAtom_fx)[0], slope, 100 * h * h);
    }
}

TEST(PairLJCubic, LaunchRequiresCoveringList)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    PairLJCubic pair(1, 1);
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
    auto rows = atv_test::all_pairs_half(2);
    rows.cutoff = 1;
    ctx.md.pair_list = &rows;
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(PairLJCubic, LaunchRejectsUnknownGhostType)
{
    cpu::Frame f(2);
    f.set_nlocal(1);
    f.set_nghost(1);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    cpu::Context ctx;
    PairLJCubic pair({{0, 0, 1, 1}});
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::invalid_argument);
    PairLJCubic one_based({{1, 1, 1, 1}});
    one_based.build({ctx, f});
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 0;
    EXPECT_THROW(one_based.launch({ctx, f, 0, 0}), std::invalid_argument);
}

TEST(PairLJCubic, LaunchWeightsSpecialPairsAndRejectsOnlyActiveCoincidences)
{
    for (bool direct : {false, true})
    {
        auto f = pt::four_atom_chain();
        auto rows = pt::only_14();
        if (direct)
            rows.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &rows;
        PairLJCubic weighted(2, 4.5, {1, 1, 0.5});
        weighted.build({ctx, f});
        weighted.launch({ctx, f, 0, 0});
        // At sigma the weighted force magnitude is 24 w epsilon / sigma.
        EXPECT_NEAR(f.span(kAtom_fx)[0], -24 / 4.5, 1e-12);
        EXPECT_NEAR(f.meta.get(kStress)[0], 24, 1e-12);
        pt::zero_forces_energy(f);
        f.span(kAtom_x)[3] = 0;
        PairLJCubic excluded(1, 1, {1, 1, 0});
        excluded.build({ctx, f});
        excluded.launch({ctx, f, 0, 0});
        PairLJCubic disabled(0, 1);
        disabled.build({ctx, f});
        disabled.launch({ctx, f, 0, 0});
        EXPECT_EQ(f.meta.get(kEnergy), 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_THROW(weighted.launch({ctx, f, 0, 0}), std::runtime_error);
    }
}

TEST(PairLJCubic, LaunchHonorsIndependentForceAndStressRequests)
{
    pt::expect_force_and_stress_requests_independent(PairLJCubic({{0, 0, 1, 0.7}, {1, 1, 0.8, 0.9}}));
}
} // namespace
