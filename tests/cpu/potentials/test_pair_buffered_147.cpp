#include "atomiverse/cpu/potentials/pair_buffered_147.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "support/reference.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;

TEST(PairBuffered147, ConstructorRejectsInvalidInputs)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((cpu::PairBuffered147{{}, 9, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, nan}}}, 9, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, 1, 1.01}}}, 9, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, 1}}}, 9, 0}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, 1}}}, 9, 1, 9}), std::invalid_argument);
}

TEST(PairBuffered147, ConstructorPreservesInputsAndResolvesDefaults)
{
    const std::map<int, std::vector<double>> coeffs{{2, {3, 1}}, {7, {4, 2, .75}}};
    const cpu::PairBuffered147 defaults{coeffs, 9, 1.2};
    EXPECT_EQ(defaults.coeffs(), coeffs);
    EXPECT_TRUE(defaults.overrides().empty());
    EXPECT_DOUBLE_EQ(defaults.bond_bound(), 1.2);
    EXPECT_DOUBLE_EQ(defaults.taper(), 8.1);
    EXPECT_EQ(defaults.special(), (std::array<double, 4>{0, 0, 1, 1}));

    const std::map<std::pair<int, int>, std::array<double, 2>> overrides{{{7, 2}, {3.5, 1.5}}};
    const std::array<double, 4> weights{0, .2, .45, .65};
    const cpu::PairBuffered147 pair{coeffs, 9, 2, 7.5, weights, overrides};
    EXPECT_EQ(pair.coeffs(), coeffs);
    EXPECT_EQ(pair.overrides(), overrides);
    EXPECT_DOUBLE_EQ(pair.bond_bound(), 2);
    EXPECT_DOUBLE_EQ(pair.taper(), 7.5);
    EXPECT_EQ(pair.special(), weights);
}

TEST(PairBuffered147, NeighborCutoffPadsBothReducedEndpoints)
{
    cpu::PairBuffered147 pair{{{0, {2, 1, 0}}, {1, {3, 1, .75}}, {2, {4, 1, 1}}}, 9, 2};
    EXPECT_DOUBLE_EQ(pair.neighbor_cutoff(), 10);
}

TEST(PairBuffered147, BuildRequiresSpecialListForScalingOrReduction)
{
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 7;
    f.span(kAtom_tag)[1] = 10;
    f.rebuild_tag_index(0, 2);
    f.add_bond(7, 10, 0);
    cpu::Context ctx;
    cpu::PairBuffered147 scaled{{{0, {3, 1}}}, 9, 1};
    cpu::PairBuffered147 reduced{{{0, {3, 1, .75}}}, 9, 1, std::nullopt, {1, 1, 1, 1}};
    cpu::PairBuffered147 plain{{{0, {3, 1}}}, 9, 1, std::nullopt, {1, 1, 1, 1}};
    EXPECT_THROW(scaled.build({ctx, f}), std::invalid_argument);
    EXPECT_THROW(reduced.build({ctx, f}), std::invalid_argument);
    EXPECT_NO_THROW(plain.build({ctx, f}));
    f.build_special_list();
    EXPECT_NO_THROW(scaled.build({ctx, f}));
    EXPECT_NO_THROW(reduced.build({ctx, f}));
}

TEST(PairBuffered147, LaunchSplitsOnlySiteForcesOutsideAtomicCutoff)
{
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_tag)[i] = 7 + i * 3;
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_x)[i] = i == 2 ? 3.5 : i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_fx)[i] = 1;
    }
    f.rebuild_tag_index(0, 3);
    f.add_bond(10, 7, 0);
    f.build_special_list();
    cpu::PairBuffered147 pair{{{0, {3, 2, .5}}, {1, {3, 0}}, {2, {3, 2}}}, 3.4, 1};
    cpu::Context ctx;
    auto list = atv_test::all_pairs_half(3);
    ctx.md.pair_list = &list;
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, false, false});
    EXPECT_NEAR(f.meta.get(kEnergyPair), -2, 1e-13);
    EXPECT_EQ(f.meta.get(kStress)[0], 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    pair.launch({ctx, f});
    // Halgren (1992) at r=R: U=-epsilon and U'=7 epsilon/R (1/1.07 - 1/1.12).
    const double force = 14. / 3 * (1 / 1.07 - 1 / 1.12);
    EXPECT_NEAR(f.meta.get(kEnergy), -4, 1e-13);
    EXPECT_NEAR(f.meta.get(kStress)[0], -3 * force, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 1 + .5 * force, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 1 + .5 * force, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[2], 1 - force, 1e-13);
}

TEST(PairBuffered147, LaunchRequiresPaddedHalfList)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    cpu::PairBuffered147 pair{{{0, {3, 2, .5}}}, 4, 1};
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f}), std::runtime_error);
    auto list = atv_test::all_pairs_half(2);
    list.cutoff = 4.99;
    ctx.md.pair_list = &list;
    EXPECT_THROW(pair.launch({ctx, f}), std::runtime_error);
}

TEST(PairBuffered147, LaunchBatchesAndTailAgreeAtMinimumDiameter)
{
    // Halgren (1992), U(R)=-epsilon. The probes are mutually noninteracting.
    constexpr int probes = 19;
    cpu::Frame f(probes + 1);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i <= probes; ++i)
    {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = i == 0 ? 0 : 1;
        f.span(kAtom_x)[i] = i == 0 ? 0 : 3;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_fx)[i] = 0;
    }
    f.rebuild_tag_index(0, probes + 1);
    cpu::PairBuffered147 pair{{{0, {3, 0}}, {1, {3, 0}}}, 4, 1, 3.5, {1, 1, 1, 1}, {{{0, 1}, {3, 2}}}};
    cpu::Context ctx;
    auto list = atv_test::all_pairs_half(probes + 1);
    ctx.md.pair_list = &list;
    pair.build({ctx, f});
    pair.launch({ctx, f});
    EXPECT_NEAR(f.meta.get(kEnergy), -2. * probes, 1e-12);
    const double force = 14. / 3 * (1 / 1.07 - 1 / 1.12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], probes * force, 1e-12);
    for (int i = 1; i <= probes; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_fx)[i], -force, 1e-13);
    }
}

TEST(PairBuffered147, LaunchMatchesReducedSiteEnergiesVirialsAndForces)
{
    // LAMMPS 22 Jul 2025 update 4, real, atom_style amoeba, pair_style amoeba include hal,
    // zero bonds and multipoles, special_bonds lj/coul 0.5 0.5 0.5 one/five yes, run 0.
    // R-MIN DIAMETER, CUBIC-MEAN/HHG, taper 8.1 to 9.0. Unwrap the periodic x face
    // for the half list. Rows store pe, compute pair amoeba [1], pressure NULL pair
    // times volume / nktv2p and gather_atoms f by ID, padded to six atoms.
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 26>, 11>>("buffered_147");
    constexpr double water[][3] = {{.30, 4.1, 5.2},     {29.49, 4.46, 5.47}, {.51, 3.25, 5.58},
                                   {27.22, 5.28, 6.16}, {27.35, 6.18, 5.86}, {26.49, 5.07, 6.73}};
    constexpr double chain[][3] = {
        {29.51, 4.46, 5.47}, {.30, 4.1, 5.2}, {1.56, 4.74, 5.64}, {2.88, 4.46, 6.26}, {3.62, 4.89, 6.61}};
    constexpr double water_reductions[] = {0, .73, .91, 1, .91, .91};
    constexpr std::array<double, 4> chain_weights[] = {
        {0, 0, 0, 0}, {0, 0, .45, 0}, {0, 0, 0, .65}, {0, .2, .45, .65}, {.03, 0, 0, 0}};
    constexpr int water_types[] = {1, 2, 2, 1, 2, 2};
    constexpr int chain_types[] = {2, 1, 1, 1, 2};
    for (std::size_t row = 0; row < pins.size(); ++row)
    {
        SCOPED_TRACE(row);
        const bool linear = row >= std::size(water_reductions);
        const double reduction = linear ? .82 : water_reductions[row];
        const int n = linear ? 5 : 6;
        const auto* xyz = linear ? chain : water;
        const int* types = linear ? chain_types : water_types;
        const auto weights =
            linear ? chain_weights[row - std::size(water_reductions)] : std::array<double, 4>{0, 0, 1, 1};
        std::map<std::pair<int, int>, std::array<double, 2>> overrides;
        if (row == 4)
            overrides[{2, 1}] = {3.03, .052};
        cpu::PairBuffered147 pair{
            {{1, {3.405, .110}}, {2, {2.655, .0135, reduction}}}, 9, 1.2, std::nullopt, weights, overrides};
        auto list = atv_test::all_pairs_half(n);
        cpu::Context ctx;
        ctx.units = units::from_style("real");
        ctx.md.pair_list = &list;
        for (bool reverse : {false, true})
        {
            cpu::Frame f(n);
            f.box = cpu::Box(Mat3::diagonal(30, 32, 34));
            const auto index = [reverse, n](int i) { return reverse ? n - 1 - i : i; };
            for (int i = 0; i < n; ++i)
            {
                const int j = index(i);
                f.span(kAtom_tag)[j] = 7 * i + 3;
                f.span(kAtom_type)[j] = types[i];
                double x = xyz[i][0];
                if (row == 5 && i >= 3)
                    x -= 5.3;
                f.span(kAtom_x)[j] = x > 15 ? x - 30 : x;
                f.span(kAtom_y)[j] = xyz[i][1];
                f.span(kAtom_z)[j] = xyz[i][2];
                f.span(kAtom_fx)[j] = f.span(kAtom_fy)[j] = f.span(kAtom_fz)[j] = 0;
            }
            f.rebuild_tag_index(0, n);
            for (int i = 0; i < 4; ++i)
            {
                const int a = linear ? i : 3 * (i / 2);
                const int b = linear ? i + 1 : a + 1 + i % 2;
                f.add_bond(7 * a + 3, 7 * b + 3, 1);
            }
            f.build_special_list();
            pair.build({ctx, f});
            pair.launch({ctx, f});
            const auto check = [&](int col, double actual) {
                const double expected = pins[row][col];
                EXPECT_NEAR(actual, expected, 1e-8 * std::abs(expected)) << col;
            };
            check(0, f.meta.get(kEnergy));
            check(1, f.meta.get(kEnergyPair));
            for (int k = 0; k < 6; ++k)
                check(2 + k, f.meta.get(kStress)[k]);
            for (int i = 0; i < n; ++i)
            {
                check(8 + 3 * i, f.span(kAtom_fx)[index(i)]);
                check(9 + 3 * i, f.span(kAtom_fy)[index(i)]);
                check(10 + 3 * i, f.span(kAtom_fz)[index(i)]);
            }
        }
    }
}
