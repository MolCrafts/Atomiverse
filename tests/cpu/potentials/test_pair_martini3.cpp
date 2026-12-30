#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "cpu/potentials/typed_lj_helpers.h"
#include "support/reference.h"
#endif

#include "atomiverse/cpu/potentials/pair_martini3.h"
#include "cpu/neighbor/all_pairs_list.h"

using namespace ATV;

TEST(PairMartini3, ConstructorRejectsMissingCrossTerm)
{
    EXPECT_THROW((cpu::PairMartini3{{{0, 0, 1, 1}, {1, 1, 2, 1}}, 2, 1, 3}), std::invalid_argument);
}

TEST(PairMartini3, MemoryBytesCountsResolvedTableAndFilteredRows)
{
    cpu::PairMartini3 pair{{{0, 0, 1, 1}, {0, 1, 1, 1}, {1, 1, 2, 1}}, 2, 1, 3};
    constexpr auto table = 4 * sizeof(LJPairCoeff);
    EXPECT_EQ(pair.memory_bytes(), table);
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_charge)[0] = f.span(kAtom_charge)[1] = 0;
    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &pairs;
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0});
    // Each owner has a count and an offset. The half list keeps one neighbor.
    EXPECT_EQ(pair.memory_bytes(), table + (2 * f.capacity() + 1) * sizeof(int));
    pair.destroy({ctx, f});
    EXPECT_EQ(pair.memory_bytes(), table);
}

TEST(PairMartini3, LaunchAddsFiniteDielectricAndShiftedLennardJones)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = -1;
    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &pairs;
    cpu::PairMartini3 pair{{{0, 0, 1, 1}}, 2, 3, 4};
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0});
    // r = sigma = 1, rc = 2, D = 4 gives krf = 1/24, crf = 2/3.
    // The LJ shift is 4 (1/64 - 1/4096), and F/r = 24 - 3 (1 - 2/24).
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyPair), 63.0 / 1024 - 9.0 / 8);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -21.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 21.25);
    pair.destroy({ctx, f});
}

#if defined(ATV_HAS_EVALUATE) && defined(ATV_HAS_NEIGHBOR)
namespace
{
// Martini v3.0.0 DPPC v1 and W, examples/python/martini3.py fragment().
// Two lipids (second mirrored in x) and four waters. Positions in nm.
cpu::Frame hydrated_dppc()
{
    constexpr double lipid[][3] = {{-0.09, -0.065, 0.755},   {0.07, -0.13, 0.395},   {0, 0, 0},
                                   {0.054, 0.311, -0.012},   {-0.04, -0.083, -0.46}, {-0.075, -0.06, -0.934},
                                   {-0.061, -0.105, -1.397}, {-0.012, -0.09, -1.87}, {0.092, 0.397, -0.47},
                                   {0.067, 0.415, -0.939},   {0.093, 0.388, -1.405}, {0.119, 0.425, -1.869}};
    constexpr double water[][3] = {{0.54, 0.30, 3.17}, {0.30, 3.28, 2.50}, {2.88, 1.04, 3.08}, {2.85, 0.24, 3.49}};
    cpu::Frame f(28);
    f.box = cpu::Box::orthorhombic(37, 34, 45);
    for (int i = 0; i < 28; ++i)
    {
        const int j = i % 12;
        const int type = i >= 24 ? 5 : std::min(j, 4); // Q1, Q5, SN4a, N4a, C1, W
        f.span(kAtom_tag)[i] = 28 - i;
        f.span(kAtom_type)[i] = type;
        f.span(kAtom_mass)[i] = type == 2 ? 54 : 72;
        f.span(kAtom_charge)[i] = type == 0 ? 1 : (type == 1 ? -1 : 0);
        if (i < 24)
        {
            f.span(kAtom_x)[i] = 10 * (i < 12 ? 0.09 + lipid[j][0] : 3.7 - 0.77 - lipid[j][0]);
            f.span(kAtom_y)[i] = 10 * ((i < 12 ? 0.35 : 0.53) + lipid[j][1]);
            f.span(kAtom_z)[i] = 10 * ((i < 12 ? 2.18 : 2.24) + lipid[j][2]);
        }
        else
        {
            f.span(kAtom_x)[i] = 10 * water[i - 24][0];
            f.span(kAtom_y)[i] = 10 * water[i - 24][1];
            f.span(kAtom_z)[i] = 10 * water[i - 24][2];
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 28);
    for (int first : {28, 16})
    {
        f.add_bond(first, first - 1, 0);
        f.add_bond(first - 1, first - 2, 1);
        f.add_bond(first - 2, first - 3, 2);
        f.add_bond(first - 2, first - 4, 3);
        f.add_bond(first - 3, first - 8, 4);
        f.add_angle(first - 1, first - 2, first - 3, 0);
        f.add_angle(first - 1, first - 2, first - 4, 1);
        for (int tail : {first - 4, first - 8})
        {
            f.add_angle(tail == first - 4 ? first - 2 : first - 3, tail, tail - 1, 2);
            for (int j = 0; j < 3; ++j)
                f.add_bond(tail - j, tail - j - 1, 5);
            for (int j = 0; j < 2; ++j)
                f.add_angle(tail - j, tail - j - 1, tail - j - 2, 2);
        }
    }
    f.build_special_list();
    return f;
}
} // namespace

TEST(PairMartini3, LaunchMatchesPeriodicHydratedDppc)
{
    // OpenMM 8.6.1.dev-b399af4 Reference, getState energy and xyz forces in input order
    // (kJ/mol, kJ/mol/nm). Group masks 1,2,4,8,15: shifted 12-6 CustomNonbondedForce,
    // NonbondedForce with q/sqrt(15), epsilon=0, D=1e16, periodic HarmonicBondForce,
    // CustomAngleForce k/2 (cos(theta)-cos(theta0))^2 and total. CutoffPeriodic 1.1 nm,
    // no switch or tail, direct bonds excluded from both pair terms.
    using Row = std::array<double, 85>;
    const auto pin = atv_test::Reference::load<std::array<Row, 5>>("martini3_dppc");
    // Upper triangle in the bead order above, epsilon in kJ/mol and sigma in nm.
    const std::vector<LJTypeCoeff> table = {
        {0, 0, 3.98, 0.47},  {0, 1, 3.79, 0.47}, {0, 2, 4.236, 0.43}, {0, 3, 4.726, 0.47}, {0, 4, 2.578, 0.485},
        {0, 5, 5.22, 0.465}, {1, 1, 6.45, 0.47}, {1, 2, 4.386, 0.43}, {1, 3, 4.887, 0.47}, {1, 4, 2.046, 0.62},
        {1, 5, 6.34, 0.465}, {2, 2, 2.6, 0.41},  {2, 3, 2.93, 0.43},  {2, 4, 2.16, 0.43},  {2, 5, 3, 0.425},
        {3, 3, 3.39, 0.47},  {3, 4, 2.79, 0.47}, {3, 5, 3.5, 0.465},  {4, 4, 3.39, 0.47},  {4, 5, 2.06, 0.47},
        {5, 5, 4.65, 0.47}};
    constexpr double kcal = 4.184;
    constexpr double ev = 96.48533212331002; // kJ/mol per eV from exact e and N_A
    constexpr double degree = std::numbers::pi / 180;
    const auto check = [](double actual, double expected) { EXPECT_NEAR(actual, expected, 1e-8 * std::abs(expected)); };
    const auto evaluate = [&](int mask, double unit, double q5_c1_sigma) {
        auto f = hydrated_dppc();
        cpu::Evaluate eval;
        eval.set_units(unit == kcal ? "real" : "metal");
        if (mask & 3)
        {
            auto rows = table;
            for (auto& row : rows)
            {
                if (row.type_i == 1 && row.type_j == 4)
                    row.sigma = q5_c1_sigma;
                row.sigma *= 10;
                row.epsilon = (mask & 1) ? row.epsilon / unit : 0;
            }
            if (!(mask & 2))
                std::fill_n(f.span(kAtom_charge).data(), f.nlocal(), 0);
            eval.set_neighbor(cpu::NeighborList<>{11, 2.75});
            eval.set_evaluator(cpu::PairMartini3{rows, 11, 138.93545764438198 * 10 / (15 * unit),
                                                 std::numeric_limits<double>::infinity()});
        }
        if (mask & 4)
        {
            const double k = 0.5 / (100 * unit);
            eval.set_evaluator(cpu::BondHarmonic{{7000 * k, 1350 * k, 2500 * k, 5000 * k, 3600 * k, 3800 * k},
                                                 {4, 4.2, 3.12, 4.7, 4.7, 4.7}});
        }
        if (mask & 8)
        {
            const double k = 0.5 / unit;
            eval.set_evaluator(
                cpu::AngleCosineSquared{{21.5 * k, 31.2 * k, 35 * k}, {108 * degree, 139.1 * degree, 180 * degree}});
        }
        eval.build();
        eval.run(f);
        return f;
    };
    const auto compare = [&](int mask, const Row& row, double unit) {
        SCOPED_TRACE(mask);
        SCOPED_TRACE(unit);
        const auto f = evaluate(mask, unit, 0.62);
        check(f.meta.get(kEnergy), row[0] / unit);
        for (int j = 0; j < 28; ++j)
        {
            const auto tag = f.span(kAtom_tag)[j];
            ASSERT_GE(tag, 1);
            ASSERT_LE(tag, 28);
            const auto offset = 1 + 3 * (28 - tag);
            SCOPED_TRACE(tag);
            check(f.span(kAtom_fx)[j], row[offset] / (10 * unit));
            check(f.span(kAtom_fy)[j], row[offset + 1] / (10 * unit));
            check(f.span(kAtom_fz)[j], row[offset + 2] / (10 * unit));
        }
        if (mask == 15)
        {
            check(f.meta.get(kEnergyPair), (pin[0][0] + pin[1][0]) / unit);
            check(f.meta.get(kEnergyBond), pin[2][0] / unit);
            check(f.meta.get(kEnergyAngle), pin[3][0] / unit);
        }
    };
    compare(1, pin[0], kcal);
    compare(2, pin[1], kcal);
    compare(4, pin[2], kcal);
    compare(8, pin[3], kcal);
    compare(15, pin[4], kcal);
    compare(15, pin[4], ev);
    // Mixing Q5 and C1 would replace their explicit 0.62 nm cross diameter.
    const auto mixed = evaluate(15, kcal, 0.47);
    EXPECT_GT(std::abs(mixed.meta.get(kEnergy) * kcal - pin[4][0]), 1e-8 * std::abs(pin[4][0]));
}

TEST(PairMartini3, LaunchExcludesOnlyDirectBondsAcrossCellFace)
{
    auto f = atv_test::potentials::typed_line({0, 0, 0}, {29, 2, 5}, true, 30);
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = 0.5;
    f.span(kAtom_charge)[2] = -1;
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{10, 2.75});
    eval.set_evaluator(cpu::PairMartini3{{{0, 0, 0, 4.7}}, 10, 138.93545764438198 * 10 / (2 * 4.184), 4});
    eval.set_evaluator(cpu::BondHarmonic{{3500 / 418.4}, {3}});
    eval.build();
    eval.run(f);
    // Equilibrium bonds, D=4 and cutoff 1 nm. Only the 0.6 nm 1–3 pair remains.
    constexpr double a = -138.93545764438198 / 2;
    constexpr double energy = a * (1 / 0.6 + 0.6 * 0.6 / 3 - 4.0 / 3) / 4.184;
    constexpr double force = -a * (1 / (0.6 * 0.6) - 2 * 0.6 / 3) / 41.84;
    EXPECT_NEAR(f.meta.get(kEnergy), energy, 1e-8 * std::abs(energy));
    constexpr double fx[] = {force, 0, -force};
    for (int i = 0; i < 3; ++i)
    {
        const auto tag = f.span(kAtom_tag)[i];
        EXPECT_NEAR(f.span(kAtom_fx)[i], fx[tag], 1e-8 * std::abs(fx[tag]));
        EXPECT_EQ(f.span(kAtom_fy)[i], 0);
        EXPECT_EQ(f.span(kAtom_fz)[i], 0);
    }
}

TEST(PairMartini3, LaunchOmitsDistantAndBondedPairs)
{
    auto f = atv_test::potentials::typed_line({0, 0, 0}, {0, 3, 15}, true, 30);
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = 0.5;
    f.span(kAtom_charge)[2] = -1;
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{11, 2.75});
    eval.set_evaluator(cpu::PairMartini3{
        {{0, 0, 4 / 4.184, 4.7}}, 11, 138.93545764438198 * 10 / (15 * 4.184), std::numeric_limits<double>::infinity()});
    eval.build();
    eval.run(f);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(f.span(kAtom_fx)[i], 0);
        EXPECT_EQ(f.span(kAtom_fy)[i], 0);
        EXPECT_EQ(f.span(kAtom_fz)[i], 0);
    }
}
#endif
