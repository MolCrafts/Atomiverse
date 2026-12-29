#include <gtest/gtest.h>

#include <limits>
#include <numbers>

#include "atomiverse/cpu/potentials/pair_lj_pirani.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairLJPirani;
namespace pt = atv_test::potentials;

TEST(PairLJPirani, LaunchHasStationaryWellAndStrictCutoff)
{
    for (double r : {1., 9., 9.125})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(24);
        f.span(kAtom_x)[1] = r;
        PairLJPirani pair(4, 8, 6, 1, 1.25, 9);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_EQ(energy, r == 1 ? -1.25 : 0.);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0.);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0.);
        EXPECT_EQ(stress.trace(), 0.);
    }
}

TEST(PairLJPirani, CoeffsRetainsUniformWellInRunUnits)
{
    const PairLJPirani pair(4, 8, 6, 3.8, 0.0104, 8.5);
    ASSERT_EQ(pair.coeffs().size(), 1u);
    EXPECT_EQ(pair.coeffs().at({0, 0}), (std::vector<double>{4, 8, 6, 3.8, 0.0104, 8.5}));
}

TEST(PairLJPirani, CoeffsResolvesTypedCutoffs)
{
    const std::vector<double> diagonal{4, 8, 6, 1, 1};
    const std::vector<double> cross{3.5, 7.25, 4.5, 1.1, 0.85, 4.2};
    const PairLJPirani pair({{{0, 0}, diagonal}, {{1, 0}, cross}, {{1, 1}, diagonal}}, 3);
    EXPECT_EQ(pair.coeffs().at({0, 0}).at(5), 3);
    EXPECT_EQ(pair.coeffs().at({1, 0}), cross);
    EXPECT_EQ(pair.pair_cutoff(), 4.2);
}

TEST(PairLJPirani, ShiftRetainsRequestForZeroDepth)
{
    const PairLJPirani pair(4, 8, 6, 1, 0, 3, true);
    EXPECT_TRUE(pair.shift());
}

TEST(PairLJPirani, SpecialPreservesShellOrder)
{
    const std::array<double, 3> weights{0, 0.25, 0.5};
    const PairLJPirani pair(4, 8, 6, 1, 1, 3, false, weights);
    EXPECT_EQ(pair.special(), weights);
}

TEST(PairLJPirani, ConstructorRejectsInvalidParameters)
{
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairLJPirani(inf, 8, 6, 1, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, -inf, 6, 1, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, 8, 0, 1, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, 8, 6, 0, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, 8, 6, 1, -1, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, 8, 6, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, 8, 6, 1, 1, 3, false, {0, 1.1, 0}), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, 8, 6, 1e-200, 1, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani(4, 600, 6, 10, 1, 2, true), std::invalid_argument);
}

TEST(PairLJPirani, ConstructorRejectsIncompleteOrAmbiguousTable)
{
    const std::vector<double> v{4, 8, 6, 1, 1};
    EXPECT_THROW(PairLJPirani({}, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani({{{-1, 0}, v}}, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani({{{0, 0}, v}, {{1, 1}, v}}, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani({{{0, 0}, v}, {{0, 1}, v}, {{1, 0}, v}}, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani({{{0, 0}, {1, 2}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairLJPirani({{{0, 0}, {4, 8, 6, 1, 1, -1}}}, 3), std::invalid_argument);
}

TEST(PairLJPirani, DeclareGhostsRequiresTypesOnlyForTable)
{
    PairLJPirani scalar(4, 8, 6, 1, 1, 3);
    PairLJPirani typed({{{0, 0}, {4, 8, 6, 1, 1, 2}}}, 3);
    EXPECT_TRUE(scalar.declare_ghosts().empty());
    EXPECT_EQ(typed.declare_ghosts().size(), 1u);
    EXPECT_EQ(typed.pair_cutoff(), 2);
}

TEST(PairLJPirani, LaunchRejectsInvalidLocalAndGhostTypes)
{
    for (int bad : {0, 1})
    {
        cpu::Frame f(2);
        f.set_nlocal(1);
        f.set_nghost(1);
        f.span(kAtom_type)[bad] = bad == 0 ? -1 : 1;
        PairLJPirani pair({{{0, 0}, {4, 8, 6, 1, 1}}}, 3);
        double energy = 0;
        pt::Voigt stress;
        EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
    }
}

TEST(PairLJPirani, LaunchRequiresCoveringNeighborList)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    PairLJPirani pair(4, 8, 6, 1, 1, 3);
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
    auto list = atv_test::all_pairs_half(2);
    list.cutoff = 2.99;
    ctx.md.pair_list = &list;
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(PairLJPirani, LaunchTreatsExponentCrossingAsDividedDifference)
{
    // At r = 2 rm, n = g = 6, dn/dlog r = 8.
    // H = -log(2)/64 and -dH/dn = -log²(2)/128.
    cpu::Frame f(2);
    f.span(kAtom_x)[1] = 2;
    PairLJPirani pair(1, 2, 6, 1, 1, 3);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    constexpr double l = std::numbers::ln2;
    EXPECT_NEAR(energy, -(1 + 6 * l) / 64, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 3 * (6 * l + 4 * l * l) / 64, 1e-14);
}

TEST(PairLJPirani, LaunchScalesLennardJonesLimitForCachedAndDirectRows)
{
    // At alpha=0, beta=12, gamma=6 the 12-6 potential is epsilon*(t²-2t),
    // t=(rm/r)^6. Only the 1-4 pair remains with r=2 rm.
    for (bool direct : {false, true})
    {
        auto f = pt::four_atom_chain();
        auto list = atv_test::all_pairs_half(4);
        if (direct)
            list.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &list;
        PairLJPirani pair(0, 12, 6, 2.25, 2, 9, true, {0, 0, 0.25});
        pair.build({ctx, f});
        pair.launch({ctx, f, 0, 0});
        constexpr double t = 1. / 64;
        constexpr double tc = 1. / 4096;
        EXPECT_NEAR(f.meta.get(kEnergy), 0.5 * (t * t - 2 * t - tc * tc + 2 * tc), 1e-15);
        EXPECT_NEAR(f.span(kAtom_fx)[0], 6 * t * (1 - t) / 4.5, 1e-15);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
        EXPECT_EQ(f.span(kAtom_fx)[2], 0);
    }
}

TEST(PairLJPirani, LaunchRejectsOnlyActiveOverlaps)
{
    for (bool direct : {false, true})
    {
        auto f = pt::four_atom_chain();
        f.span(kAtom_x)[3] = 0;
        auto list = pt::only_14();
        if (direct)
            list.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &list;
        for (double depth : {0., 1.})
        {
            for (double weight : {0., 0.5})
            {
                PairLJPirani pair(4, 8, 6, 1, depth, 5, false, {0, 0, weight});
                pair.build({ctx, f});
                if (depth * weight > 0)
                {
                    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
                }
                else
                {
                    pair.launch({ctx, f, 0, 0});
                    EXPECT_EQ(f.meta.get(kEnergy), 0.);
                    EXPECT_EQ(f.span(kAtom_fx)[0], 0.);
                }
            }
        }
    }
}
} // namespace
