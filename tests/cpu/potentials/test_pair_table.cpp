#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/cpu/potentials/pair_table.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace {
using namespace ATV;
using cpu::PairTable;
namespace pt = atv_test::potentials;

TEST(PairTable, ConstructorRejectsMalformedSamplesAndGrids) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairTable({1}, {1}, {1}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 1), std::invalid_argument);
    EXPECT_THROW(PairTable({0, 2}, {1, 2}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 1}, {1, 2}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, inf}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, 1),
                 std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, 3),
                 std::invalid_argument);
    EXPECT_THROW(PairTable({1, 1e200}, {1, 2}, {1, 2}, 2),
                 std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, {}, std::array{inf, 0.}),
                 std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, {}, {}, true, {0, 0, -1}),
                 std::invalid_argument);
    const PairTable::Samples s{{1, 2}, {1, 2}, {1, 2}, {}, {}, true};
    EXPECT_THROW(PairTable({{{1, 0}, s}, {{0, 1}, s}}, 2),
                 std::invalid_argument);
    EXPECT_THROW(PairTable({{{1, 1}, s}, {{0, 0}, s}}, 2),
                 std::invalid_argument);
    EXPECT_THROW(PairTable({{{-1, 0}, s}}, 2), std::invalid_argument);
}

TEST(PairTable, LaunchInterpolatesIndependentEnergyAndForceOverRadius) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 2;
    PairTable pair({1, 3}, {1, 9}, {2, 12}, 2);
    EXPECT_TRUE(pair.declare_ghosts().empty());
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    // t = 3/8, G = 2 + 2t.
    EXPECT_DOUBLE_EQ(energy, 4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -5.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 5.5);
    EXPECT_DOUBLE_EQ(stress.v[0], 11);
}

TEST(PairTable, LaunchResamplesClampedCubicsAtInternalNodes) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 2;
    // E = r³, F = -3r². The fourth squared-distance node is 4.
    PairTable pair({1, 3}, {1, 27}, {-3, -27}, 9, {}, std::array{-6., -18.});
    double energy;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, 8);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 12);
}

TEST(PairTable, LaunchIncludesLastRepresentableDistanceBelowCutoff) {
    PairTable pair({0.5, 3}, {1, 1}, {0, 0}, 10);
    for (double r : {std::nextafter(3., 0.), 3.}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_x)[1] = r;
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_EQ(energy, r < 3 ? 1 : 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
    }
}

TEST(PairTable, LaunchSelectsReversedTypeAndExcludesAtPairCutoff) {
    const PairTable::Samples diag{{1, 3}, {1, 2}, {2, 3}, {}, {}, true};
    const PairTable::Samples cross{{1, 2}, {6, 7}, {4, 5}, {}, {}, true};
    for (double r : {1., 2.}) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_type)[0] = 1;
        f.span(kAtom_type)[1] = 0;
        f.span(kAtom_x)[1] = r;
        PairTable pair({{{0, 0}, diag}, {{0, 1}, cross}, {{1, 1}, diag}}, 2);
        EXPECT_EQ(pair.declare_ghosts().size(), 1u);
        EXPECT_EQ(pair.pair_cutoff(), 3);
        double energy;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_EQ(energy, r == 1 ? 6 : 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], r == 1 ? -4 : 0);
    }
}

TEST(PairTable, LaunchRejectsInnerDistanceAndUnresolvedType) {
    auto f = pt::four_atom_chain();
    PairTable pair({{{0, 0}, {{2, 5}, {1, 1}, {2, 5}, {}, {}, true}}}, 2);
    double energy;
    pt::Voigt stress;
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::runtime_error);
    f.span(kAtom_type)[0] = 1;
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
}

TEST(PairTable, LaunchFiltersBeforeDomainCheckInCachedAndDirectRows) {
    for (bool direct : {false, true}) {
        auto f = pt::four_atom_chain();
        auto pairs = pt::all_pairs_half(4);
        // Pad storage beyond the cache budget without changing active rows.
        if (direct)
            pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &pairs;
        PairTable pair({4, 5}, {2, 2}, {4, 5}, 2, {}, {}, true, {0, 0, 0.5});
        pair.build({ctx, f});
        pair.launch({ctx, f, 0, 0});
        EXPECT_EQ(f.meta.get(kEnergy), 1);
        EXPECT_EQ(f.span(kAtom_fx)[0], -2.25);
        EXPECT_EQ(f.span(kAtom_fx)[3], 2.25);
    }
}
} // namespace
