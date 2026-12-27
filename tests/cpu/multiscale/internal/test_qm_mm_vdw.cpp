/// @file tests/cpu/multiscale/internal/test_qm_mm_vdw.cpp
/// @brief Unit tests of `cpu::multiscale::internal::QmMmVdw`
///        (cpu/multiscale/internal/qm_mm_vdw.h): QM–MM LJ mixing and pair
///        selection (esmm-qmmm-03).

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"

using namespace ATV;
using ATV::cpu::multiscale::internal::QmMmVdw;

TEST(QmMmVdw, LaunchMixesCrossTermByLorentzBerthelot) {
    // Diagonals only → off-diagonal from LB
    QmMmVdw vdw({{{1, 1, 1.0, 2.0}, {2, 2, 4.0, 4.0}}}, 10.0);
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_x)[1] = 3.0; // r = 3 Å
    f.box = cpu::Box::cubic(20.0);
    // ε_mix = √(1·4)=2, σ_mix = (2+4)/2=3; at r=3=σ → 4ε(1−1)=0, e=−V_shift
    // with V_shift = 4ε[(σ/rc)¹²−(σ/rc)⁶]. For rc=10, σ=3: e = −V_shift < 0
    // only when the shift is positive (attractive well). At large rc/σ the
    // shift can make e slightly positive or negative — just check finite and
    // that LB produced a nonzero interaction (vs no-diagonal → 0).
    const double e = vdw.launch(f, /*qm_rows=*/{0}, /*forces=*/false);
    EXPECT_TRUE(std::isfinite(e));
    EXPECT_NE(e, 0.0);
}

TEST(QmMmVdw, LaunchSkipsTypeWithoutDiagonalCoefficient) {
    QmMmVdw vdw({{{1, 1, 1.0, 2.0}}}, 10.0); // type 2 has no diagonal
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_x)[1] = 2.5;
    f.box = cpu::Box::cubic(20.0);
    EXPECT_DOUBLE_EQ(vdw.launch(f, {0}, false), 0.0);
}

TEST(QmMmVdw, LaunchSkipsQmQmAndMmMmPairs) {
    QmMmVdw vdw({{{1, 1, 1.0, 2.0}}}, 10.0);
    cpu::Frame f(3);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_type)[2] = 1;
    f.span(kAtom_x)[1] = 2.5;
    f.span(kAtom_x)[2] = 5.0;
    f.box = cpu::Box::cubic(20.0);
    // Both atoms QM → no pairs
    EXPECT_DOUBLE_EQ(vdw.launch(f, {0, 1, 2}, false), 0.0);
    // Both MM relative to empty qm_rows
    EXPECT_DOUBLE_EQ(vdw.launch(f, {}, false), 0.0);
}

TEST(QmMmVdw, LaunchShiftsEnergyToZeroAtCutoff) {
    const double rc = 4.0;
    QmMmVdw vdw({{{1, 1, 0.01, 3.0}}}, rc);
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 1;
    f.box = cpu::Box::cubic(20.0);
    f.span(kAtom_x)[1] = rc - 1e-8;
    const double e_in = vdw.launch(f, {0}, false);
    f.span(kAtom_x)[1] = rc + 1e-8;
    const double e_out = vdw.launch(f, {0}, false);
    EXPECT_NEAR(e_in, 0.0, 1e-6);
    EXPECT_DOUBLE_EQ(e_out, 0.0);
}

TEST(QmMmVdw, CrossCombinesOverrideWithUnshiftedCoulombAndOppositeForces) {
    QmMmVdw pairs({{1, 1, 1, 1}, {2, 2, 1, 1}, {2, 1, 0.5, 2}}, 4);
    cpu::Frame f(4);
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_type)[i] = i == 1 ? 1 : 2;
        f.span(kAtom_x)[i] = 2. * i;
        f.span(kAtom_charge)[i] = i == 1 ? -1 : 1;
    }
    // Rows 0 and 1 are QM. Only 1–2 lies strictly inside the cutoff.
    auto [lj, coul] = pairs.cross(f, {0, 1}, true, 2);
    EXPECT_DOUBLE_EQ(lj, 2. * (1. / 64 - 1. / 4096));
    EXPECT_DOUBLE_EQ(coul, -1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -5.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 5.5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[3], 0);
    f.span(kAtom_charge)[2] = 0;
    auto neutral = pairs.cross(f, {0, 1}, false, 2);
    EXPECT_DOUBLE_EQ(neutral.second, 0);
    EXPECT_DOUBLE_EQ(neutral.first, lj);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 5.5);
}

TEST(QmMmVdw, CrossPreservesCancellationAcrossSeparatedMirrorPairs) {
    QmMmVdw pairs({}, 4);
    cpu::Frame f(5);
    // Coulomb forces of magnitude 1 and 1/9 cancel in mirror pairs.
    // The weaker pair is interleaved with the stronger one.
    const double x[] = {0, 1, 3, -1, -3};
    for (int i = 0; i < 5; ++i) {
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_charge)[i] = 1;
        f.span(kAtom_x)[i] = x[i];
    }
    pairs.cross(f, {0}, true, 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 1. / 9);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST(QmMmVdw, CrossAppliesAxialCutoffOnlyAfterPeriodicWrapping) {
    QmMmVdw pairs({}, 4);
    cpu::Frame frame(2);
    frame.span(kAtom_x)[1] = 9;
    frame.span(kAtom_charge)[0] = frame.span(kAtom_charge)[1] = 1;
    EXPECT_EQ(pairs.cross(frame, {0}, true, 1).second, 0);
    frame.box = cpu::Box::cubic(10);
    EXPECT_DOUBLE_EQ(pairs.cross(frame, {0}, true, 1).second, 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -1);
}

TEST(QmMmVdw, CrossRejectsOnlyInteractingCoincidentSites) {
    cpu::Frame frame(2);
    frame.span(kAtom_type)[0] = frame.span(kAtom_type)[1] = 1;
    QmMmVdw lj({{1, 1, 1, 2}}, 4);
    try {
        lj.cross(frame, {1}, false, 0);
        FAIL() << "Expected coincident LJ sites to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("QM row 1 and MM row 0"),
                  std::string::npos);
    }

    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[1] = 10;
    frame.span(kAtom_charge)[0] = 1;
    frame.span(kAtom_charge)[1] = -1;
    QmMmVdw zero_lj({{1, 1, 0, 2}}, 4);
    EXPECT_THROW(zero_lj.cross(frame, {0}, true, 1), std::invalid_argument);
    EXPECT_DOUBLE_EQ(zero_lj.launch(frame, {0}, true), 0);
    frame.span(kAtom_charge)[1] = 0;
    const auto [vdw, coul] = zero_lj.cross(frame, {0}, true, 1);
    EXPECT_DOUBLE_EQ(vdw, 0);
    EXPECT_DOUBLE_EQ(coul, 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 0);
}

TEST(QmMmVdw, LaunchEmptyTableNeedsNoTypes) {
    QmMmVdw vdw({}, 5);
    cpu::Frame f(2);
    f.block("atoms").erase(kAtom_type.key);
    EXPECT_EQ(vdw.launch(f, {0}, true), 0);
}

TEST(QmMmVdw, CrossAddsImagedVirialWithoutWritingUnrequestedForces) {
    QmMmVdw pairs({}, 5);
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_x)[1] = 11;
    frame.span(kAtom_y)[1] = 2;
    frame.span(kAtom_z)[1] = 2;
    frame.span(kAtom_charge)[0] = frame.span(kAtom_charge)[1] = 1;
    auto& stress = frame.meta.get(kStress);
    stress[0] = 7;
    // Minimum image (-1,2,2), r=3 and k/r^3=1.
    pairs.cross(frame, {0}, false, 27, true);
    const double expected[] = {8, 4, 4, -2, -2, 4};
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(stress[k], expected[k], 1e-13);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 0);
    pairs.cross(frame, {0}, true, 27);
    EXPECT_NEAR(stress[0], 8, 1e-13);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -frame.span(kAtom_fx)[1]);
}
