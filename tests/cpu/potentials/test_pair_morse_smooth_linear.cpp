#include <gtest/gtest.h>

#include <limits>
#include <numbers>

#include "atomiverse/cpu/potentials/pair_morse_smooth_linear.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairMorseSmoothLinear;
namespace pt = atv_test::potentials;

TEST(PairMorseSmoothLinear, ConstructorRejectsInvalidWells)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairMorseSmoothLinear(-1, 1, 1, 2), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(inf, 1, 1, 2), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(1, 0, 1, 2), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(1, 1, 0, 2), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(1, 1, 1, inf), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(1, 1, 1, 2, {0, 1.01, 1}), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(1, 1000, 3, 2), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear(1e308, 1, 1, 2), std::invalid_argument);
}

TEST(PairMorseSmoothLinear, ConstructorRejectsMalformedTables)
{
    const std::vector<double> v{1, 1, 1};
    EXPECT_THROW(PairMorseSmoothLinear({}, 3), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear({{{-1, 0}, v}}, 3), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear({{{0, std::numeric_limits<int>::max()}, v}}, 3), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear({{{0, 0}, v}, {{1, 1}, v}}, 3), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear({{{0, 0}, v}, {{0, 1}, v}, {{1, 0}, v}}, 3), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear({{{0, 0}, {1, 2}}}, 3), std::invalid_argument);
    EXPECT_THROW(PairMorseSmoothLinear({{{0, 0}, {1, 1, 1, -1}}}, 3), std::invalid_argument);
}

TEST(PairMorseSmoothLinear, CoeffsResolvesCutoffsAndPublishesActualReach)
{
    const PairMorseSmoothLinear pair({{{0, 0}, {1, 1, 1}}, {{1, 0}, {1, 2, 1, 4}}, {{1, 1}, {1, 2, 1}}}, 3);
    EXPECT_EQ(pair.coeffs().at({0, 0}).at(3), 3);
    EXPECT_EQ(pair.coeffs().at({1, 0}).at(3), 4);
    EXPECT_EQ(pair.pair_cutoff(), 4);
    const PairMorseSmoothLinear single({{{0, 0}, {1, 1, 1, 2}}}, 3);
    EXPECT_EQ(single.pair_cutoff(), 2);
}

TEST(PairMorseSmoothLinear, DeclareGhostsNeedsTypesOnlyForTables)
{
    const PairMorseSmoothLinear uniform(1, 1, 1, 3);
    const PairMorseSmoothLinear typed({{{0, 0}, {1, 1, 1}}}, 3);
    EXPECT_TRUE(uniform.declare_ghosts().empty());
    EXPECT_EQ(typed.declare_ghosts().size(), 1u);
}

TEST(PairMorseSmoothLinear, LaunchRejectsUnknownLocalAndGhostTypes)
{
    for (int bad : {0, 1})
    {
        cpu::Frame f(2);
        f.set_nlocal(1);
        f.set_nghost(1);
        f.span(kAtom_type)[bad] = bad == 0 ? -1 : 1;
        PairMorseSmoothLinear pair({{{0, 0}, {1, 1, 1}}}, 3);
        double energy = 0;
        pt::Voigt stress;
        EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
    }
}

TEST(PairMorseSmoothLinear, LaunchRequiresCoveringNeighborList)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    PairMorseSmoothLinear pair(1, 1, 1, 3);
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
    auto list = atv_test::all_pairs_half(2);
    list.cutoff = 2.99;
    ctx.md.pair_list = &list;
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(PairMorseSmoothLinear, LaunchScalesCutoffTangentOnCachedAndDirectRows)
{
    // At r = r0, q = 1/4, U(c) = -7/8 and U'(c) = 3 ln(2)/4.
    constexpr double slope = 0.75 * std::numbers::ln2;
    for (bool direct : {false, true})
    {
        auto f = pt::four_atom_chain();
        auto list = atv_test::all_pairs_half(4);
        if (direct)
            list.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &list;
        PairMorseSmoothLinear pair(2, std::numbers::ln2, 4.5, 6.5, {0, 0, 0.25});
        pair.build({ctx, f});
        pair.launch({ctx, f, 0, 0});
        EXPECT_NEAR(f.meta.get(kEnergy), 0.25 * (-2 + 0.875 + 2 * slope), 1e-15);
        EXPECT_NEAR(f.span(kAtom_fx)[0], -0.25 * slope, 1e-15);
        EXPECT_NEAR(f.span(kAtom_fx)[3], 0.25 * slope, 1e-15);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
        EXPECT_EQ(f.span(kAtom_fx)[2], 0);
    }
}

TEST(PairMorseSmoothLinear, LaunchRejectsOnlyActiveCoincidences)
{
    for (double depth : {0., 1.})
    {
        for (double weight : {0., 0.5})
        {
            auto f = pt::four_atom_chain();
            f.span(kAtom_x)[3] = 0;
            auto list = pt::only_14();
            cpu::Context ctx;
            ctx.md.pair_list = &list;
            PairMorseSmoothLinear pair(depth, 1, 1, 5, {0, 0, weight});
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
} // namespace
