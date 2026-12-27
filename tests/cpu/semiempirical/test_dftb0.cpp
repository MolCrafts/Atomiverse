/// @file tests/cpu/semiempirical/test_dftb0.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB0` (cpu/semiempirical/dftb0.h):
///        input rejection, force capability and the layout the Python binding
///        relies on.

#include <cmath>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(DFTB0, ProvidesForceIsTrue) {
    DFTB0 zero;
    EXPECT_TRUE(zero.provides_force());
}

TEST(DFTB0, ComponentBaseSharesObjectAddress) {
    // nanobind upcasts DFTB0 to its bound `cpu::Component` base without
    // adjusting the pointer; a nonzero base offset hands MD a misaligned
    // Component (SIGSEGV in Runtime::build_plan).
    DFTB0 dftb0;
    EXPECT_EQ(static_cast<const void*>(static_cast<cpu::Component*>(&dftb0)),
              static_cast<const void*>(&dftb0));
}

TEST(DFTB0, RunRejectsUnsupportedSpeciesAndOddValence) {
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_fluorine_atom();
    EXPECT_THROW(method.run(frame), std::runtime_error);
    frame.span(kAtom_atomic_number)[0] = 7;
    EXPECT_THROW(method.run(frame), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
}

TEST(DFTB0, ForcesRejectsCoincidentSitesWithoutPublishing) {
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_h2(0.0);
    frame.meta.get(kEnergy) = 42;
    frame.span(kAtom_charge)[0] = 3;
    frame.span(kAtom_fx)[1] = 7;
    EXPECT_THROW(method.forces(frame), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), 42);
    EXPECT_EQ(frame.span(kAtom_charge)[0], 3);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 7);
}

TEST(DFTB0, RunPublishesNeutralChargesAndPreservesForces) {
    DFTB0 method;
    auto frame = atv_test::semiempirical::make_h2();
    frame.span(kAtom_charge)[0] = 1;
    frame.span(kAtom_charge)[1] = -1;
    frame.span(kAtom_fx)[0] = 7;
    method.run(frame);
    EXPECT_TRUE(std::isfinite(method.last_energy()));
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), method.last_energy());
    ASSERT_EQ(method.last_charges().size(), 2u);
    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(method.last_charges()[i], 0, 1e-12);
        EXPECT_EQ(frame.span(kAtom_charge)[i], method.last_charges()[i]);
    }
    EXPECT_EQ(frame.span(kAtom_fx)[0], 7);
}

TEST(DFTB0, ForcesFactorizeForSeparatedDimers) {
    // A block diagonal problem exercises the threaded contractions with
    // degenerate occupied levels and no inter-dimer matrix elements.
    auto pair = atv_test::semiempirical::make_h2();
    DFTB0 method;
    method.forces(pair);
    constexpr int count = 32;
    cpu::Frame frame(2 * count);
    frame.box = cpu::Box::cubic(20.0 * count);
    for (int i = 0; i < 2 * count; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = pair.span(kAtom_x)[i % 2];
        frame.span(kAtom_y)[i] = 20.0 * (i / 2);
        frame.span(kAtom_z)[i] = 0;
    }
    const auto check_dimers = [&] {
        method.forces(frame);
        for (int i = 0; i < 2 * count; ++i) {
            EXPECT_NEAR(frame.span(kAtom_fx)[i], pair.span(kAtom_fx)[i % 2],
                        1e-10);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], 0, 1e-10);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], 0, 1e-10);
            EXPECT_NEAR(frame.span(kAtom_charge)[i], 0, 1e-10);
        }
    };
    check_dimers();
    // Move one bond across the density tile boundary in the same workspace.
    std::swap(frame.span(kAtom_y)[1], frame.span(kAtom_y)[2 * count - 1]);
    check_dimers();
}
