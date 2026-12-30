#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/angle_cosine_buck6d.h"
#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "core/typed_lj_cases.h"
#endif
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>

namespace
{
using Bend = ATV::cpu::AngleCosineBuck6D;

using namespace ATV;

struct AngleCosineBuck6D : testing::Test
{
    cpu::Frame frame{3};
    cpu::PairList list;
    cpu::Context context;

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_x)[i] = i;
            frame.span(kAtom_y)[i] = 0;
            frame.span(kAtom_z)[i] = 0;
            frame.span(kAtom_fx)[i] = 0;
            frame.span(kAtom_fy)[i] = 0;
            frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 3);
        frame.add_angle(0, 1, 2, 0);
        frame.meta.get(kStress).fill(0);
        list.cutoff = 4;
        list.inum = 3;
        list.ilist = {0, 1, 2};
        list.firstneigh = {0, 0, 0};
        list.numneigh = {0, 0, 1};
        list.neighbors = {0};
        list.total_pairs = 1;
        context.md.pair_list = &list;
    }
};

TEST_F(AngleCosineBuck6D, ConstructorRejectsInvalidTables)
{
    const Bend::TypePairs rows{{{0, 0}, {1, 2, 3, 4, 5}}};
    EXPECT_THROW(Bend({}, {}, {}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {0}, {0}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, rows, -0.1), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, {{{1, 0}, {1, 2, 3, 4, 5}}}), std::invalid_argument);
}

TEST_F(AngleCosineBuck6D, NeighborCutoffIncludesEveryType)
{
    const Bend angle({1}, {1}, {0}, {{{0, 0}, {1, 2, 3, 4, 5}}, {{1, 0}, {1, 2, 3, 4, 7}}, {{1, 1}, {1, 2, 3, 4, 6}}});
    EXPECT_EQ(angle.neighbor_cutoff(), 7);
}

// LAMMPS 22 Jul 2025 Update 4, units lj, periodic cube 10, full, zero charges,
// zero bonds 1-2-3, special_bonds lj 0 0 1 coul 0 0 1. cosine/buck6d K 3 37,
// buck6d/coul/gauss/dsf smooth 3.2, widths .608. run 0, thermo_modify norm no,
// pe, eangle, epair, gathered f, volume times compute pressure NULL angle pair.
struct Deck
{
    double k, a, c, smooth;
    bool shift;
    double energy, bend, pair;
    std::array<double, 9> force;
    std::array<double, 6> stress;
};
constexpr Deck kCombined{2.75,
                         1030,
                         457.179,
                         1,
                         false,
                         4.164595265965403,
                         4.901345052417739,
                         -0.7367497864523355,
                         {-0.0045043909371276225, -3.394709040161823, -0.30118014659121783, 0.5950127259149114,
                          6.62890143317565, 0.2206399120989202, -0.5905083349777838, -3.234192393013827,
                          0.08054023449229764},
                         {-0.7330679789179615, -2.9101766674610965, -0.2862902858126366, -0.22369282108523295,
                          0.43950295803049233, -0.1203874853609973}};

TEST_F(AngleCosineBuck6D, LaunchMatchesPeriodicBendAndEndpointTerms)
{
    const Deck decks[] = {
        kCombined,
        {2.75,
         0,
         0,
         1,
         false,
         4.901345052417739,
         4.901345052417739,
         0,
         {-1.1849180464571618, -3.3325820056607687, 0.4443442674214353, 0.5950127259149114, 6.62890143317565,
          0.2206399120989202, 0.5899053205422504, -3.2963194275148813, -0.6649841795203555},
         {2.0704144529421202, -2.9024107881484653, 0.8319963352063432, -0.3712445280252372, -1.331117525249559,
          -0.027196933609415663}},
        {0,
         1030,
         457.179,
         1,
         false,
         -0.7367497864523355,
         0,
         -0.7367497864523355,
         {1.1804136555200342, -0.06212703450105443, -0.7455244140126531, 0, 0, 0, -1.1804136555200342,
          0.06212703450105443, 0.7455244140126531},
         {-2.8034824318600813, -0.007765879312631804, -1.1182866210189797, 0.14755170694000427, 1.7706204832800514,
          -0.09319055175158164}},
        {0,
         1030,
         457.179,
         0.75,
         false,
         -0.34800154659334204,
         0,
         -0.34800154659334204,
         {0.039758392757685175, -0.002092546987246588, -0.025110563846959057, 0, 0, 0, -0.039758392757685175,
          0.002092546987246588, 0.025110563846959057},
         {-0.0944261827995023, -0.0002615683734058235, -0.03766584577043859, 0.004969799094710647, 0.05963758913652776,
          -0.003138820480869882}},
        {2.75,
         1030,
         457.179,
         1,
         true,
         4.532986267112197,
         4.901345052417739,
         -0.3683587853055416,
         {-0.0045043909371276225, -3.394709040161823, -0.30118014659121783, 0.5950127259149114, 6.62890143317565,
          0.2206399120989202, -0.5905083349777838, -3.234192393013827, 0.08054023449229764},
         {-0.7330679789179615, -2.9101766674610965, -0.2862902858126366, -0.22369282108523295, 0.43950295803049233,
          -0.1203874853609973}},
    };
    const double xyz[3][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {1.5, 0.125, 9.75}};
    const std::array coordinates{kAtom_x, kAtom_y, kAtom_z};
    const std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};
    frame.span(kAtom_type)[2] = 1;
    for (const auto& deck : decks)
    {
        SCOPED_TRACE(deck.energy);
        for (int i = 0; i < 3; ++i)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                frame.span(coordinates[axis])[i] = xyz[i][axis];
                frame.span(forces[axis])[i] = 0;
            }
        }
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyAngle) = frame.meta.get(kEnergyPair) = 0;
        frame.meta.get(kStress).fill(0);
        Bend angle({deck.k}, {3}, {37 * std::numbers::pi / 180},
                   {{{0, 0}, {71, 2.1, 5, 2, 3.2}},
                    {{1, 0}, {deck.a, 3.061, deck.c, 4.521, 3.2}},
                    {{1, 1}, {71, 2.1, 5, 2, 3.2}}},
                   deck.smooth, deck.shift);
        angle.build({context, frame});
        angle.launch({context, frame});
        const auto check = [](double value, double ref) { EXPECT_NEAR(value, ref, 1e-8 * std::abs(ref)); };
        check(frame.meta.get(kEnergy), deck.energy);
        check(frame.meta.get(kEnergyAngle), deck.bend);
        check(frame.meta.get(kEnergyPair), deck.pair);
        for (int i = 0; i < 9; ++i)
            check(frame.span(forces[i % 3])[i / 3], deck.force[i]);
        for (int i = 0; i < 6; ++i)
            check(frame.meta.get(kStress)[i], deck.stress[i]);

        // Check the two isolated contributions in the smooth interior.
        if (deck.smooth == 1 && (deck.k == 0 || deck.a == 0))
        {
            const double direction[]{0.25, -0.5, 0.125, 0.0, 0.25, -0.5, 0.125, 0.5, -0.25};
            const auto energy = [&](double h) {
                for (int i = 0; i < 9; ++i)
                    frame.span(coordinates[i % 3])[i / 3] = xyz[i / 3][i % 3] + h * direction[i];
                frame.meta.get(kEnergy) = 0;
                angle.launch({context, frame, 0, 0, false, false});
                return frame.meta.get(kEnergy);
            };
            constexpr double step = 1e-4;
            const double plus = energy(step);
            const double minus = energy(-step);
            const double plus2 = energy(2 * step);
            const double minus2 = energy(-2 * step);
            const double slope = (minus2 - 8 * minus + 8 * plus - plus2) / (12 * step);
            check(-slope, std::inner_product(deck.force.begin(), deck.force.end(), direction, 0.));
        }
    }
}

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
TEST_F(AngleCosineBuck6D, RunPreservesEndpointsAcrossSpecialBondWeightsAndSkewCells)
{
    // The same pinned legs across cube faces or translated into a skew cell.
    constexpr double periodic[][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {1.5, 0.125, 9.75}};
    constexpr double interior[][3] = {{3.875, 5.5, 5.75}, {5, 5, 5}, {6.25, 5.375, 4.25}};
    constexpr double d[] = {-2.375, 0.125, 1.5};
    const double r = std::hypot(d[0], d[1], d[2]);
    for (bool skew : {false, true})
    {
        for (double weight : {0., 1.})
        {
            SCOPED_TRACE(skew);
            SCOPED_TRACE(weight);
            auto f = frame;
            auto cell = Mat3::cubic(10);
            if (skew)
                cell(0, 1) = cell(1, 2) = 1;
            f.box = cpu::Box(cell);
            const auto* xyz = skew ? interior : periodic;
            for (int i = 0; i < 3; ++i)
            {
                f.span(kAtom_mass)[i] = 1;
                f.span(kAtom_x)[i] = xyz[i][0];
                f.span(kAtom_y)[i] = xyz[i][1];
                f.span(kAtom_z)[i] = xyz[i][2];
            }
            f.span(kAtom_type)[2] = 1;
            f.add_bond(0, 1, 0);
            f.add_bond(1, 2, 0);
            f.build_special_list();
            cpu::Evaluate eval;
            eval.set_units("lj");
            eval.set_neighbor(cpu::NeighborList<>{3.2, 0.3});
            cpu::PairLJCut pair(1, 1, 3.2);
            pair.set_special_bonds(0, weight, 1);
            pair.set_energy_shift(false);
            eval.set_evaluator(std::move(pair));
            eval.set_evaluator(Bend({kCombined.k}, {3}, {37 * std::numbers::pi / 180},
                                    {{{0, 0}, {71, 2.1, 5, 2, 3.2}},
                                     {{1, 0}, {kCombined.a, 3.061, kCombined.c, 4.521, 3.2}},
                                     {{1, 1}, {71, 2.1, 5, 2, 3.2}}}));
            eval.build();
            eval.run(f);

            // Only the ordinary 12-6 term is scaled by the 1-3 weight.
            const double u = weight * typed_lj_cases::lj(1, 1, r);
            const double scale = weight * typed_lj_cases::lj_force(1, 1, 3.2, r) / r;
            const auto check = [](double value, double ref) { EXPECT_NEAR(value, ref, 1e-8 * std::abs(ref)); };
            check(f.meta.get(kEnergy), kCombined.energy + u);
            check(f.meta.get(kEnergyAngle), kCombined.bend);
            check(f.meta.get(kEnergyPair), kCombined.pair + u);
            const std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};
            for (int i = 0; i < 3; ++i)
            {
                const auto tag = f.span(kAtom_tag)[i];
                ASSERT_GE(tag, 0);
                ASSERT_LT(tag, 3);
                for (int axis = 0; axis < 3; ++axis)
                {
                    check(f.span(forces[axis])[i],
                          kCombined.force[3 * tag + axis] + static_cast<double>(1 - tag) * scale * d[axis]);
                }
            }
            constexpr int axes[][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
            for (int i = 0; i < 6; ++i)
                check(f.meta.get(kStress)[i], kCombined.stress[i] + scale * d[axes[i][0]] * d[axes[i][1]]);
        }
    }
}
#endif

TEST_F(AngleCosineBuck6D, LaunchRegularizesOnlyTheForceDenominator)
{
    // For n=1, phase pi/2 the energy is 1 + sin(theta), g = -cos(theta) / h.
    constexpr double dy = 0.0005;
    frame.span(kAtom_y)[2] = dy;
    Bend angle({1}, {1}, {std::numbers::pi / 2}, {{{0, 0}, {0, 1, 0, 0, 3.2}}});
    angle.build({context, frame});
    angle.launch({context, frame});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 1 + dy / std::hypot(1., dy), 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], -dy / (0.001 * (1 + dy * dy)), 1e-12 * dy / (0.001 * (1 + dy * dy)));
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(frame.span(kAtom_fz)[i], 0);
}

TEST_F(AngleCosineBuck6D, LaunchRejectsUnsupportedTypeAfterNeighborRebuild)
{
    Bend angle({1}, {1}, {0}, {{{0, 0}, {1, 1, 0, 0, 4}}});
    angle.build({context, frame});
    angle.launch({context, frame});
    frame.span(kAtom_type)[2] = 1;
    ++list.version;
    EXPECT_THROW(angle.launch({context, frame}), std::runtime_error);
}

TEST_F(AngleCosineBuck6D, LaunchCountsRepeatedStraightAnglesAndReverseNeighbors)
{
    // At theta=pi, n=1 gives zero, n=10 gives 2K. Each endpoint term is exp(-2).
    frame.add_angle(0, 1, 2, 1);
    Bend angle({1, 3}, {1, 10}, {0, 0}, {{{0, 0}, {1, 1, 0, 0, 4}}});
    angle.build({context, frame});
    angle.launch({context, frame});
    const double twice = 2 * std::exp(-2.);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), 6);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyPair), twice);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -twice);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], twice);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 2 * twice);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[2], 0);
}

TEST_F(AngleCosineBuck6D, LaunchRefreshesCandidatesAndRetestsCutoff)
{
    Bend angle({0}, {1}, {0}, {{{0, 0}, {1, 1, 0, 0, 2}}});
    angle.build({context, frame});
    auto energy = [&](const cpu::PairList& source) {
        context.md.pair_list = &source;
        frame.meta.get(kEnergy) = 0;
        angle.launch({context, frame, 0, 0, false, false});
        return frame.meta.get(kEnergy);
    };
    EXPECT_EQ(energy(list), 0);
    frame.span(kAtom_x)[2] = 2.125;
    EXPECT_EQ(energy(list), 0);
    frame.span(kAtom_x)[2] = 1.875;
    EXPECT_DOUBLE_EQ(energy(list), std::exp(-1.875));
    auto empty = list;
    empty.numneigh[2] = 0;
    empty.total_pairs = 0;
    EXPECT_EQ(energy(empty), 0);
    empty.numneigh[2] = 1;
    empty.total_pairs = 1;
    ++empty.version;
    EXPECT_DOUBLE_EQ(energy(empty), std::exp(-1.875));
}

TEST_F(AngleCosineBuck6D, LaunchKeepsTheMolecularEndpointImage)
{
    // Minimum-image legs -4,+4 imply r=8, though the closest pair image is at 2.
    frame.span(kAtom_x)[0] = 7;
    frame.span(kAtom_x)[2] = 5;
    Bend angle({0}, {1}, {0}, {{{0, 0}, {1, 1, 0, 0, 4}}});
    angle.build({context, frame});
    angle.launch({context, frame});
    EXPECT_EQ(frame.meta.get(kEnergyPair), 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0);
}

TEST_F(AngleCosineBuck6D, LaunchRejectsMissingPartner)
{
    frame.span(kAtom_angle_atom)(1, 0) = 42;
    Bend angle({1}, {1}, {0}, {{{0, 0}, {1, 1, 0, 0, 4}}});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame}), std::runtime_error);
}
} // namespace
