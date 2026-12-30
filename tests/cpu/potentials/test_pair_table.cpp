#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/cpu/potentials/pair_table.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

namespace
{
using namespace ATV;
using cpu::PairTable;
namespace pt = atv_test::potentials;

TEST(PairTable, ConstructorRejectsMalformedSamplesAndGrids)
{
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairTable({1}, {1}, {1}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 1), std::invalid_argument);
    EXPECT_THROW(PairTable({0, 2}, {1, 2}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 1}, {1, 2}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, inf}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, 1), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, 3), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 1e200}, {1, 2}, {1, 2}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, {}, std::array{inf, 0.}), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, {}, {}, true, {0, 0, -1}), std::invalid_argument);
    EXPECT_THROW(PairTable({1, 2}, {1, 2}, {1, 2}, 2, {}, {}, false, {1, 1, 1}, "cubic"), std::invalid_argument);
    EXPECT_THROW(PairTable({1, std::nextafter(1., 2.)}, {1, 2}, {1, 2}, 2, {}, {}, true, {1, 1, 1}, "spline"),
                 std::invalid_argument);
    const PairTable::Samples s{{1, 2}, {1, 2}, {1, 2}, {}, {}, true};
    EXPECT_THROW(PairTable({{{1, 0}, s}, {{0, 1}, s}}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({{{1, 1}, s}, {{0, 0}, s}}, 2), std::invalid_argument);
    EXPECT_THROW(PairTable({{{-1, 0}, s}}, 2), std::invalid_argument);
}

TEST(PairTable, InterpolationReportsSelectedLookupMode)
{
    const PairTable::Samples samples{{1, 2}, {1, 2}, {3, 4}, {}, {}, false};
    EXPECT_EQ(PairTable({1, 2}, {1, 2}, {3, 4}, 5).interpolation(), "linear");
    EXPECT_EQ(PairTable({{{0, 0}, samples}}, 5).interpolation(), "linear");
    EXPECT_EQ(PairTable({1, 2}, {1, 2}, {3, 4}, 5, {}, {}, false, {1, 1, 1}, "spline").interpolation(), "spline");
    EXPECT_EQ(PairTable({{{0, 0}, samples}}, 5, {1, 1, 1}, "spline").interpolation(), "spline");
}

TEST(PairTable, LaunchInterpolatesIndependentEnergyAndForceOverRadius)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 2;
    PairTable pair({1, 3}, {1, 9}, {2, 12}, 2);
    EXPECT_TRUE(pair.declare_ghosts().empty());
    double energy = 0.0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    // t = 3/8, G = 2 + 2t.
    EXPECT_DOUBLE_EQ(energy, 4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -5.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 5.5);
    EXPECT_DOUBLE_EQ(stress.v[0], 11);
}

TEST(PairTable, LaunchResamplesClampedCubicsAtInternalNodes)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 2;
    // E = r³, F = -3r². The fourth squared-distance node is 4.
    PairTable pair({1, 3}, {1, 27}, {-3, -27}, 9, {}, std::array{-6., -18.});
    double energy = 0.0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, 8);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 12);
}

TEST(PairTable, LaunchSplineMatchesShortenedCrossTable)
{
    // LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, table spline 5.
    // N 5 FPRIME -1.8 0.6, pair_coeff 1 2 cutoff 2.5. Unnormalized
    // pe, gather_atoms f and compute pressure NULL pair times the volume.
    const PairTable::Samples cross{{.75, 1.12, 1.74, 2.34, 3},
                                   {2.59, 1.12, .56, -.217, .119},
                                   {2.94, 1.82, -.308, .651, -.154},
                                   2.5,
                                   std::array{-1.8, .6},
                                   false};
    const PairTable::Samples diag{{1, 3}, {0, 0}, {0, 0}, {}, {}, false};
    PairTable pair({{{0, 0}, diag}, {{0, 1}, cross}, {{1, 1}, diag}}, 5, {1, 1, 1}, "spline");
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[0] = 4;
    f.span(kAtom_y)[0] = 1.1;
    f.span(kAtom_z)[0] = 6.4;
    f.span(kAtom_x)[1] = 4.8;
    f.span(kAtom_y)[1] = 3.39;
    f.span(kAtom_z)[1] = 6.8;
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    auto check = [](double actual, double expected) { EXPECT_NEAR(actual, expected, 1e-8 * std::abs(expected)); };
    check(energy, -0.20050467246294937);
    check(f.span(kAtom_fx)[0], -0.1940237920292254);
    check(f.span(kAtom_fy)[0], -0.5553931046836579);
    check(f.span(kAtom_fz)[0], -0.09701189601461259);
    constexpr std::array virial{0.1552190336233803,  1.2718502097255764,  0.03880475840584496,
                                0.44431448374692634, 0.07760951681169004, 0.22215724187346286};
    for (std::size_t k = 0; k < virial.size(); ++k)
        check(stress.v[k], virial[k]);
}

TEST(PairTable, LaunchIncludesLastRepresentableDistanceBelowCutoff)
{
    for (const auto* mode : {"linear", "spline"})
    {
        PairTable pair({0.5, 3}, {1, 1}, {0, 0}, 10, {}, {}, false, {1, 1, 1}, mode);
        for (double r : {std::nextafter(3., 0.), 3.})
        {
            cpu::Frame f(2);
            f.box = cpu::Box::cubic(12);
            f.span(kAtom_x)[1] = r;
            double energy = 0.0;
            pt::Voigt stress;
            pt::run_style(pair, f, energy, stress);
            EXPECT_EQ(energy, r < 3 ? 1 : 0);
            EXPECT_EQ(f.span(kAtom_fx)[0], 0);
            EXPECT_EQ(f.span(kAtom_fx)[1], 0);
        }
    }
}

TEST(PairTable, LaunchSelectsReversedTypeAndExcludesAtPairCutoff)
{
    const PairTable::Samples diag{{1, 3}, {1, 2}, {2, 3}, {}, {}, true};
    const PairTable::Samples cross{{1, 2}, {6, 7}, {4, 5}, {}, {}, true};
    for (double r : {1., 2.})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(12);
        f.span(kAtom_type)[0] = 1;
        f.span(kAtom_type)[1] = 0;
        f.span(kAtom_x)[1] = r;
        PairTable pair({{{0, 0}, diag}, {{0, 1}, cross}, {{1, 1}, diag}}, 2);
        EXPECT_EQ(pair.declare_ghosts().size(), 1u);
        EXPECT_EQ(pair.pair_cutoff(), 3);
        double energy = 0.0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_EQ(energy, r == 1 ? 6 : 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], r == 1 ? -4 : 0);
    }
}

TEST(PairTable, LaunchRejectsInnerDistanceAndUnresolvedType)
{
    for (const auto* mode : {"linear", "spline"})
    {
        auto f = pt::four_atom_chain();
        PairTable pair({{{0, 0}, {{2, 5}, {1, 1}, {2, 5}, {}, {}, true}}}, 2, {1, 1, 1}, mode);
        double energy = 0.0;
        pt::Voigt stress;
        EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::runtime_error);
        f.span(kAtom_type)[0] = 1;
        EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
    }
}

TEST(PairTable, LaunchFiltersBeforeDomainCheckInCachedAndDirectRows)
{
    for (const auto* mode : {"linear", "spline"})
    {
        for (bool direct : {false, true})
        {
            auto f = pt::four_atom_chain();
            auto pairs = atv_test::all_pairs_half(4);
            // Pad storage beyond the cache budget without changing active rows.
            if (direct)
                pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
            cpu::Context ctx;
            ctx.md.pair_list = &pairs;
            // E = (24.25 - r²)/2 and F = r give unit G in either mode.
            PairTable pair({4, 5}, {4.125, -0.375}, {4, 5}, 2, {}, std::array{1., 1.}, true, {0, 0, 0.5}, mode);
            pair.build({ctx, f});
            pair.launch({ctx, f, 0, 0});
            EXPECT_EQ(f.meta.get(kEnergy), 1);
            EXPECT_EQ(f.span(kAtom_fx)[0], -2.25);
            EXPECT_EQ(f.span(kAtom_fx)[3], 2.25);
        }
    }
}
} // namespace
