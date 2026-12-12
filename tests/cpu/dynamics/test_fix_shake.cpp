/// @file tests/cpu/dynamics/test_fix_shake.cpp
/// @brief Unit tests of `cpu::md::FixShake` (cpu/dynamics/fix_shake.h):
///        constructor and `constrain_bond()` checks, its single binding, the
///        run-zero reaction virial of `initialize_forces()`, one constrained
///        rotor step, and the predicted-position forward communication.
///
/// The rotor checks shared with `FixRattle` and `FixLincs` live in
/// `constraint_virial_helpers.h`.
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"

#include "cpu/dynamics/constraint_virial_helpers.h"

using namespace ATV;

namespace dyn_test = atv_test::dynamics;

TEST(FixShake, ConstructorRejectsInfiniteTimestep) {
    EXPECT_THROW((cpu::md::FixShake{std::numeric_limits<double>::infinity()}),
                 std::invalid_argument);
}

TEST(FixShake, ConstrainBondRejectsNanLength) {
    cpu::md::FixShake shake(1);
    EXPECT_THROW(
        shake.constrain_bond(0, std::numeric_limits<double>::quiet_NaN()),
        std::invalid_argument);
}

TEST(FixShake, NameIsShake) {
    cpu::md::FixShake shake(1);
    EXPECT_EQ(shake.name(), "shake");
}

TEST(FixShake, DefaultBindingsHasOneBinding) {
    cpu::md::FixShake shake(1);
    EXPECT_EQ(shake.default_bindings().size(), 1u);
}

TEST(FixShake, InitializeForcesWritesReactionVirialInEveryUnitStyle) {
    for (const char* u : {"lj", "real", "metal"})
        dyn_test::expect_initial_reaction_virial<cpu::md::FixShake>(u);
}

TEST(FixShake, LaunchHoldsRigidRotorWithZeroMolecularPressure) {
    dyn_test::expect_rigid_rotor_molecular_pressure<cpu::md::FixShake>();
}

// The SHAKE force stage sends one forward pass: each owner's predicted next
// position (LAMMPS xshake), image-shifted like a coordinate.
TEST(FixShake, PackForwardCommSendsPredictedPositionWithImageShift) {
    cpu::Context ctx;
    ctx.units = units::from_style("lj");
    auto f = dyn_test::rotor();
    cpu::md::FixShake fix(0.01, 1e-13);
    fix.constrain_bond(0, 1);
    fix.build({ctx, f});
    fix.initialize_forces({ctx, f, slot_of(md::Phase::post_force), 0});
    fix.set_comm_mode(cpu::md::FixShake::CommMode::PREDICTED);
    const int list[2] = {0, 1};
    const int none[3] = {0, 0, 0}, image[3] = {1, 0, -2};
    double plain[6], shifted[6];
    ASSERT_EQ(fix.pack_forward_comm(2, list, plain, 0, none), 6);
    ASSERT_EQ(fix.pack_forward_comm(2, list, shifted, 1, image), 6);
    // The solved prediction holds the bond at its constrained length.
    double d2 = 0;
    for (int d = 0; d < 3; ++d)
        d2 += (plain[d] - plain[3 + d]) * (plain[d] - plain[3 + d]);
    EXPECT_NEAR(d2, 1.0, 1e-11);
    const double shift[3] = {10.0, 0.0, -20.0};
    for (int k = 0; k < 6; ++k)
        EXPECT_DOUBLE_EQ(shifted[k], plain[k] + shift[k % 3]);
    // Unpacking writes the prediction rows back, not the Frame columns.
    const double x0 = f.span(kAtom_x)[0];
    fix.unpack_forward_comm(2, 0, shifted);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], x0);
    double again[6];
    ASSERT_EQ(fix.pack_forward_comm(2, list, again, 0, none), 6);
    for (int k = 0; k < 6; ++k)
        EXPECT_DOUBLE_EQ(again[k], shifted[k]);
}
