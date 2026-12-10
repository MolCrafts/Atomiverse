/// @file tests/cpu/component/test_zero.cpp
/// @brief Unit tests of the accumulator-zeroing components of
///        cpu/component/zero.h (`ZeroForces`, `ZeroEnergy`, `ZeroStress`).
///
/// `ZeroEnergy` clears `kEnergy` plus every per-term key in lockstep so the
/// per-step invariant `kEnergy == Σ per-term (+ unclassified)` holds: a term
/// it forgets accumulates across steps while `kEnergy` restarts.

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

/// An energy-only launch (forces not requested) leaves the forces alone.
TEST(ZeroForces, LaunchLeavesForcesWhenForcesNotRequested) {
    cpu::Frame frame(1);
    cpu::Context ctx;
    frame.span(kAtom_fx)[0] = 2.0;
    frame.span(kAtom_fy)[0] = 3.0;
    frame.span(kAtom_fz)[0] = 4.0;
    cpu::ZeroForces forces;
    forces.launch({ctx, frame, 0, 0, false, false});
    EXPECT_EQ(frame.span(kAtom_fx)[0], 2.0);
    EXPECT_EQ(frame.span(kAtom_fy)[0], 3.0);
    EXPECT_EQ(frame.span(kAtom_fz)[0], 4.0);
}

/// An energy-only launch (stress not requested) leaves the stress alone.
TEST(ZeroStress, LaunchLeavesStressWhenStressNotRequested) {
    cpu::Frame frame(1);
    cpu::Context ctx;
    frame.meta.get(kStress).fill(5.0);
    cpu::ZeroStress stress;
    stress.launch({ctx, frame, 0, 0, false, false});
    for (double value : frame.meta.get(kStress))
        EXPECT_EQ(value, 5.0);
}

/// Exact equality, not a tolerance: zeroing writes the literal 0. The clear is
/// unconditional (a second launch clears a new, negative electronic term), and
/// kinetic energy and stress are not touched.
TEST(ZeroEnergy, LaunchClearsTotalAndEveryEnergyTermOnly) {
    cpu::Frame frame;
    frame.meta.set(kEnergy, 1.5);
    frame.meta.set(kEnergyPair, 0.5);
    frame.meta.set(kEnergyBond, 0.25);
    frame.meta.set(kEnergyAngle, 0.5);
    frame.meta.set(kEnergyDihedral, 0.25);
    frame.meta.set(kEnergyImproper, 0.1);
    frame.meta.set(kEnergyChargingWork, 0.4);
    frame.meta.get(kEnergyElectronic) = 3.0;
    frame.meta.set(kKinetic, 99.0); // should NOT be touched by ZeroEnergy
    auto stress = frame.meta.get(kStress);
    stress[0] = 1.0; // should NOT be touched by ZeroEnergy
    frame.meta.set(kStress, stress);

    cpu::Context runtime;
    cpu::ZeroEnergy zero;
    zero.launch(cpu::LaunchContext{runtime, frame, 0, 0});

    EXPECT_EQ(frame.meta.get(kEnergy), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyPair), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyBond), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyAngle), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyDihedral), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyImproper), 0.0);
    EXPECT_EQ(frame.meta.get(kEnergyChargingWork), 0.0);
    EXPECT_EQ(static_cast<double>(frame.meta.get(kEnergyElectronic)), 0.0)
        << "ZeroEnergy left kEnergyElectronic at "
        << static_cast<double>(frame.meta.get(kEnergyElectronic))
        << " — a per-term key that is not cleared in lockstep with kEnergy "
           "accumulates across steps and breaks `kEnergy == sum of terms`";
    // ZeroEnergy must NOT touch kinetic or stress.
    EXPECT_EQ(frame.meta.get(kKinetic), 99.0);
    EXPECT_EQ(frame.meta.get(kStress)[0], 1.0);

    frame.meta.get(kEnergyElectronic) =
        -12.5; // sign matters: ES terms are negative
    zero.launch(cpu::LaunchContext{runtime, frame, 0, 0});
    EXPECT_EQ(static_cast<double>(frame.meta.get(kEnergyElectronic)), 0.0);
}
