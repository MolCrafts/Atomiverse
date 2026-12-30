/// @file tests/cpu/semiempirical/test_dftb0.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB0` (cpu/semiempirical/dftb0.h):
///        input rejection and the layout the Python binding
///        relies on.

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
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
