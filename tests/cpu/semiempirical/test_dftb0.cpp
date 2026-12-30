/// @file tests/cpu/semiempirical/test_dftb0.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB0` (cpu/semiempirical/dftb0.h):
///        parameter sets, molecular results, input rejection and the layout the Python binding
///        relies on.

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/units/frame.h"
#endif
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(DFTB0, ComponentBaseSharesObjectAddress)
{
    // nanobind upcasts DFTB0 to its bound `cpu::Component` base without
    // adjusting the pointer; a nonzero base offset hands MD a misaligned
    // Component (SIGSEGV in Runtime::build_plan).
    DFTB0 dftb0;
    EXPECT_EQ(static_cast<const void*>(static_cast<cpu::Component*>(&dftb0)), static_cast<const void*>(&dftb0));
}

TEST(DFTB0, SetKPointsRejectsInvalidOffsetsOnLattice)
{
    DFTB0 method(DftbBoundary::lattice);
    const electronic::MonkhorstPack shifted{.offsets = std::array{1, 0, 0}};
    method.set_k_points(shifted);
    EXPECT_THROW(method.set_k_points({.offsets = std::array{0, 2, 0}}), std::invalid_argument);
    EXPECT_EQ(method.k_points(), shifted);
}

TEST(DFTB0, RunRejectsUnsupportedSpeciesAndOddValence)
{
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_fluorine_atom();
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    frame.span(kAtom_atomic_number)[0] = 7;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
}

TEST(DFTB0, LaunchRequiresRebuildWhenOccupationChanges)
{
    auto frame = atv_test::semiempirical::make_water();
    cpu::FramePairs pairs(frame, 6., cpu::NeighborListMode::Full);
    auto ctx = pairs.context();
    for (int i = 0; i < frame.nlocal(); ++i)
        ctx.frame.span(kAtom_atomic_number)[i] = frame.span(kAtom_atomic_number)[i];
    DFTB0 method(DftbBoundary::lattice);
    method.build({ctx.runtime, ctx.frame});
    // O -> C preserves the six orbitals but changes the occupied count from four to three.
    ctx.frame.span(kAtom_atomic_number)[0] = 6;
    EXPECT_THROW(method.launch(ctx), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
}

TEST(DFTB0, ForcesRejectsCoincidentSitesWithoutPublishing)
{
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_h2(0.0);
    frame.meta.get(kEnergy) = 42;
    frame.span(kAtom_charge)[0] = 3;
    frame.span(kAtom_fx)[1] = 7;
    EXPECT_THROW(method.calc_forces(frame), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), 42);
    EXPECT_EQ(frame.span(kAtom_charge)[0], 3);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 7);
}

TEST(DFTB0, RunPublishesNeutralChargesAndPreservesForces)
{
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_h2();
    frame.span(kAtom_charge)[0] = 1;
    frame.span(kAtom_charge)[1] = -1;
    frame.span(kAtom_fx)[0] = 7;
    method.calc_energy(frame);
    EXPECT_TRUE(std::isfinite(method.last_energy()));
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), method.last_energy());
    ASSERT_EQ(method.last_charges().size(), 2u);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], 0, 1e-12);
        EXPECT_EQ(frame.span(kAtom_charge)[i], method.last_charges()[i]);
    }
    EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
}

TEST(DFTB0, ForcesFactorizeForSeparatedDimers)
{
    // A block diagonal problem exercises the threaded contractions with
    // degenerate occupied levels and no inter-dimer matrix elements.
    auto pair = atv_test::semiempirical::make_h2();
    DFTB0 method;
    method.calc_forces(pair);
    constexpr int count = 32;
    cpu::Frame frame(2 * count);
    frame.box = cpu::Box::cubic(20.0 * count);
    for (int i = 0; i < 2 * count; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = pair.span(kAtom_x)[i % 2];
        const int molecule = i / 2;
        frame.span(kAtom_y)[i] = 20.0 * molecule;
        frame.span(kAtom_z)[i] = 0;
    }
    method.calc_forces(frame);
    for (int i = 0; i < 2 * count; ++i)
    {
        EXPECT_NEAR(frame.span(kAtom_fx)[i], pair.span(kAtom_fx)[i % 2], 1e-10);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], 0, 1e-10);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], 0, 1e-10);
        EXPECT_NEAR(frame.span(kAtom_charge)[i], 0, 1e-10);
    }
}

TEST(DFTB0, CalcForcesOfAWrappedMoleculeEqualTheWholeOnes)
{
    DFTB0 method;
    atv_test::expect_wrap_changes_nothing(
        atv_test::semiempirical::make_stretched_water(), [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-8);
}

TEST(DFTB0, ConstructorRejectsInvalidTablesAndThreeObLattice)
{
    EXPECT_EQ(DFTB0().sk_set(), DftbSkSet::MioSketch);
    EXPECT_THROW(DFTB0(DftbBoundary::cluster, static_cast<DftbSkSet>(99)), std::invalid_argument);
    EXPECT_THROW(DFTB0(DftbBoundary::lattice, DftbSkSet::ThreeOb), std::invalid_argument);
}

TEST(DFTB0, CalcForcesThreeObUsesOnlyTheNearestImage)
{
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    auto frame = atv_test::semiempirical::make_stretched_water();
    frame.box = cpu::Box::cubic(5.);
    atv_test::expect_wrap_changes_nothing(frame, [&](cpu::Frame& f) { method.calc_forces(f); }, 1e-8);

    auto isolated = frame;
    isolated.box = cpu::Box::cubic(30.);
    method.calc_forces(frame);
    method.calc_forces(isolated);
    EXPECT_NEAR(frame.meta.get(kEnergy), isolated.meta.get(kEnergy), 1e-8);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_NEAR(frame.span(key)[i], isolated.span(key)[i], 1e-8);
    }
}

TEST(DFTB0, EvaluateRefreshesPrivateThreeObNeighbors)
{
    auto parent = atv_test::semiempirical::make_water();
    cpu::FramePairs pairs(parent, 2., cpu::NeighborListMode::Half);
    auto qm = atv_test::semiempirical::make_h2(9.);
    auto& runtime = pairs.context().runtime;
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    method.prepare({runtime, qm});

    // Move the second hydrogen from outside the cutoff to an image across the face.
    qm.span(kAtom_x)[1] = 20. - 0.74;
    method.evaluate({runtime, qm});
    auto isolated = atv_test::semiempirical::make_h2(0.74);
    method.calc_forces(isolated);
    EXPECT_NEAR(qm.meta.get(kEnergy), isolated.meta.get(kEnergy), 1e-8);
    for (int i = 0; i < qm.nlocal(); ++i)
        EXPECT_NEAR(qm.span(kAtom_fx)[i], -isolated.span(kAtom_fx)[i], 1e-8);
}

TEST(DFTB0, LaunchRejectsInsufficientThreeObCutoff)
{
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    ASSERT_EQ(method.as_neighbor_consumer(), &method);
    ASSERT_GT(method.neighbor_cutoff(), 1.);
    auto frame = atv_test::semiempirical::make_water();
    cpu::FramePairs pairs(frame, 1., cpu::NeighborListMode::Full);
    auto ctx = pairs.context();
    for (int i = 0; i < frame.nlocal(); ++i)
        ctx.frame.span(kAtom_atomic_number)[i] = frame.span(kAtom_atomic_number)[i];
    method.build({ctx.runtime, ctx.frame});
    EXPECT_THROW(method.launch(ctx), std::runtime_error);
}

namespace
{
// Formamide, then a distorted second molecule in the stacked dimer (Å).
constexpr std::array<int, 6> elements{6, 8, 7, 1, 1, 1};
constexpr std::array<std::array<double, 3>, 12> positions{{
    {0., 0., 0.},
    {1.21, 0.04, -0.03},
    {-0.68, 1.17, 0.10},
    {-0.55, -0.93, 0.04},
    {-0.21, 2.02, 0.36},
    {-1.67, 1.13, -0.11},
    {0.45, 0.21, 3.26},
    {-0.713, 0.149, 3.313},
    {1.13, -0.96, 3.36},
    {1., 1.14, 3.30},
    {0.632, -1.774, 3.568},
    {2.12, -0.92, 3.15},
}};

cpu::Frame formamide(int count, bool reverse = false)
{
    cpu::Frame frame(count);
    frame.box = cpu::Box::cubic(40.);
    for (int i = 0; i < count; ++i)
    {
        const int row = reverse ? count - 1 - i : i;
        frame.span(kAtom_atomic_number)[i] = elements[row % 6];
        frame.span(kAtom_tag)[i] = row + 1;
        frame.span(kAtom_x)[i] = positions[row][0];
        frame.span(kAtom_y)[i] = positions[row][1];
        frame.span(kAtom_z)[i] = positions[row][2];
    }
    return frame;
}

// DFTB+ 26.1 library, coordinates above (1.8897261245650618 Bohr/Å).
// SCC=No, neutral, H:s C/O/N:p, RelativelyRobust, Fermi 0 K, FiniteDiff
// delta=2^-13 Bohr, no dispersion or field. get_energy (27.211386245988 eV/Ha).
// Rows of get_gross_charges (e) and -get_gradients (eV/Å) in order:
// 3ob-3-1 monomer, 3ob-3-1 dimer, mio-1-1 monomer.
constexpr double three_ob_energy = -233.74859746690154;
using FormamideRows = std::array<std::array<double, 4>, 24>;

void check_formamide(const cpu::Frame& frame, int offset)
{
    const auto rows = atv_test::Reference::load<FormamideRows>("dftb0_formamide");
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        SCOPED_TRACE(i);
        // The neighbor list can reorder the driver's rows. Tags follow the input geometry.
        const auto tag = frame.span(kAtom_tag)[i];
        ASSERT_GE(tag, 1);
        ASSERT_LE(tag, frame.nlocal());
        const auto& ref = rows[offset + tag - 1];
        EXPECT_NEAR(frame.span(kAtom_charge)[i], ref[0], 1e-5);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], ref[1], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], ref[2], 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], ref[3], 1e-4);
    }
}
} // namespace

TEST(DFTB0, CalcForcesMatchesFormamideInEitherOrder)
{
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    for (const bool reverse : {false, true})
    {
        auto monomer = formamide(6, reverse);
        method.calc_forces(monomer);
        EXPECT_NEAR(method.last_energy(), three_ob_energy, 1e-5);
        check_formamide(monomer, 0);
        auto dimer = formamide(12, reverse);
        method.calc_forces(dimer);
        EXPECT_NEAR(method.last_energy(), -467.0512425109384, 1e-5);
        check_formamide(dimer, 6);
    }
}

TEST(DFTB0, CalcForcesUsesMioByDefault)
{
    DFTB0 implicit;
    DFTB0 explicit_mio(DftbBoundary::cluster, DftbSkSet::MioSketch);
    for (auto* method : {&implicit, &explicit_mio})
    {
        auto frame = formamide(6);
        method->calc_forces(frame);
        EXPECT_NEAR(method->last_energy(), -233.30185588590453, 1e-5);
        check_formamide(frame, 18);
    }
}

TEST(DFTB0, CalcEnergyPublishesThreeObFormamideSpectrumAndCharges)
{
    auto frame = formamide(6);
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    method.calc_energy(frame);
    EXPECT_NEAR(frame.meta.get(kEnergy), three_ob_energy, 1e-5);
    const auto rows = atv_test::Reference::load<FormamideRows>("dftb0_formamide");
    for (int i = 0; i < frame.nlocal(); ++i)
        EXPECT_NEAR(frame.span(kAtom_charge)[i], rows[i][0], 1e-5);
    // DFTB+ 26.1 band.out, 3ob-3-1 monomer, bands 9 and 10 printed to four decimals in eV.
    const auto bands = method.last_eigenvalues();
    ASSERT_EQ(bands.size(), 1u);
    ASSERT_EQ(bands.front().size(), 15u);
    EXPECT_NEAR(bands.front()[8], -7.3745, 5e-5);
    EXPECT_NEAR(bands.front()[9], -0.7237, 5e-5);
}

#ifdef ATV_HAS_EVALUATE
TEST(DFTB0, LaunchUsesParentLengthForThreeObNeighbors)
{
    auto frame = formamide(6);
    units::annotate(frame, "electronic");
    for (const auto& [style, reach] : {std::pair{"electron", 14.0}, std::pair{"nano", 0.75}})
    {
        auto parent = units::convert(frame, style);
        cpu::Evaluate driver;
        driver.set_units(style);
        driver.set_neighbor(cpu::NeighborList<>{reach, 0.3});
        driver.set_evaluator(DFTB0{DftbBoundary::cluster, DftbSkSet::ThreeOb});
        driver.build();
        driver.run(parent);
        const auto result = units::convert(parent, "electronic");
        EXPECT_NEAR(result.meta.get(kEnergy), three_ob_energy, 1e-5);
        check_formamide(result, 0);
    }
}
#endif
