#include "atomiverse/cpu/potentials/pair_colloid.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::PairColloid;
namespace pt = atv_test::potentials;
using Rows = std::map<std::pair<int, int>, PairColloid::Coefficient>;
const Rows kRows{{{0, 0}, {144, 1, 0, 0, 3}}, {{1, 0}, {71, .94, 1.2, 0, 3.2}}, {{1, 1}, {38, .95, 1.2, 1.2}}};

TEST(PairColloid, LaunchScalesShiftedPointSpherePair)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style colloid 4,
    // pair_coeff 1 2 71 .94 0 1.2 3.2, shift yes, dx=-1.75. run 0:
    // pe (norm no), fx and volume times compute pressure NULL pair [1].
    for (double w : {0., 0.25, 1.})
    {
        auto f = pt::four_atom_chain();
        f.span(kAtom_x)[3] = 1.75;
        f.span(kAtom_type)[3] = 1;
        PairColloid pair(kRows, 4, true, {0, 0, w});
        EXPECT_DOUBLE_EQ(pair.pair_cutoff(), 4);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_NEAR(energy, w * -0.12927781721942405, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0], w * 0.46021513636851274, 1e-13);
        EXPECT_NEAR(stress.v[0], w * -0.8053764886448974, 1e-13);
    }
}

TEST(PairColloid, ConstructorRejectsIncompleteOrAmbiguousTables)
{
    const PairColloid::Coefficient point{144, 1, 0, 0};
    EXPECT_THROW(PairColloid({}, 3), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{-1, 0}, point}}, 3), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{0, 0}, point}, {{1, 1}, point}}, 3), std::invalid_argument);
    auto duplicate = kRows;
    duplicate.emplace(std::pair{0, 1}, point);
    EXPECT_THROW(PairColloid(duplicate, 3), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{0, 0}, {1, 1, 1, 2}}}, 3), std::invalid_argument);
}

TEST(PairColloid, ConstructorRejectsInvalidParameters)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairColloid(kRows, 0), std::invalid_argument);
    EXPECT_THROW(PairColloid(kRows, inf), std::invalid_argument);
    EXPECT_THROW(PairColloid(kRows, 3, false, {-1, 1, 1}), std::invalid_argument);
    EXPECT_THROW(PairColloid(kRows, 3, false, {0, 0, 1.1}), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{0, 0}, {inf, 1, 0, 0}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{0, 0}, {1, 0, 0, 0}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{0, 0}, {1, 1, -1, -1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{0, 0}, {1, 1, 1, 1, 1}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairColloid({{{0, 0}, {1, 1, 0, 0, 1e-30}}}, 3, true), std::invalid_argument);
}

TEST(PairColloid, LaunchRejectsMissingOrShortList)
{
    PairColloid pair(kRows, 4);
    cpu::Frame f(2);
    cpu::Context ctx;
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
    auto list = atv_test::all_pairs_half(2);
    list.cutoff = 3.1;
    ctx.md.pair_list = &list;
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(PairColloid, LaunchRequiresCoveredTypes)
{
    PairColloid pair(kRows, 4);
    cpu::Frame f(2);
    double energy = 0;
    pt::Voigt stress;
    f.span(kAtom_type)[1] = 2;
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
    f.block("atoms").erase(kAtom_type.key);
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
}

TEST(PairColloid, LaunchRejectsContactAndOverlap)
{
    PairColloid pair({{{0, 0}, {40, 1, 2, 2}}}, 4);
    for (double distance : {0., 1.75, 2.})
    {
        cpu::Frame f(2);
        f.span(kAtom_x)[1] = distance;
        double energy = 0;
        pt::Voigt stress;
        EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::runtime_error);
    }
}

TEST(PairColloid, LaunchExcludesExactPairCutoff)
{
    PairColloid pair(kRows, 4);
    cpu::Frame f(2);
    f.span(kAtom_x)[1] = 3;
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.v[0], 0);
}

TEST(PairColloid, LaunchResolvesNearAndFarSpherePairs)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style colloid 4, shift no,
    // rows below for types 2 and 3. run 0, pe (norm no), first fx and
    // volume times compute pressure NULL pair [1] at dx = -2 and -3.5.
    PairColloid pair({{{0, 0}, {38, .95, 1.2, 1.2}}, {{1, 0}, {42, .91, 2, 1.2}}, {{1, 1}, {45, 1.02, 2, 2}}}, 4);
    for (int type : {0, 1})
    {
        cpu::Frame f(2);
        f.span(kAtom_type)[1] = type;
        f.span(kAtom_x)[1] = type == 1 ? 2. : 3.5;
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        const double pe = type == 1 ? 1.7258281883771371 : -0.0020643553617353356;
        const double fx = type == 1 ? -46.90928011823012 : 0.003768316890050189;
        const double xx = type == 1 ? 93.81856023646023 : -0.013189109115175662;
        EXPECT_NEAR(energy, pe, 1e-8 * std::abs(pe));
        EXPECT_NEAR(f.span(kAtom_fx)[0], fx, 1e-8 * std::abs(fx));
        EXPECT_NEAR(stress.v[0], xx, 1e-8 * std::abs(xx));
        for (int k = 1; k < 6; ++k)
            EXPECT_EQ(stress.v[k], 0);
    }
}
} // namespace
