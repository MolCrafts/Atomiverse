/// @file tests/cpu/semiempirical/internal/test_nddo_solver.cpp
/// @brief Unit tests of `NDDOSolver` (cpu/semiempirical/internal/nddo_solver.h):
///        the preparation boundaries of `build()` / `scf_prepare()`, SCF
///        controls, force-storage reservation and the refusals of
///        `compute_forces()` / `commit_density()`; no self-consistency loop.
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace {

/// Two hydrogens 0.74 Å apart along x.
cpu::Frame make_h2_frame() {
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 0.74 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    return frame;
}

} // namespace

TEST(NDDOSolver, BuildRejectsUnvalidatedChargeAndMultiplicityForMndoPm3) {
    cpu::Frame frame = make_h2_frame();
    frame.span(kAtom_x)[1] = .8;
    for (const auto method : {ATV::semiempirical::SemiEmpiricalMethod::MNDO,
                              ATV::semiempirical::SemiEmpiricalMethod::PM3}) {
        NDDOConfig config;
        config.method = method;
        NDDOSolver supported{config};
        EXPECT_NO_THROW(supported.build(frame));
        EXPECT_EQ(supported.result().method, method);
        EXPECT_FALSE(supported.result().converged);
        config.charge = 1;
        NDDOSolver charged{config};
        EXPECT_THROW(charged.build(frame), std::invalid_argument);
        config.charge = 0;
        config.multiplicity = 3;
        NDDOSolver triplet{config};
        EXPECT_THROW(triplet.build(frame), std::invalid_argument);
    }
}

TEST(NDDOSolver, ScfPrepareRejectsUnvalidatedElementForMndoPm3) {
    cpu::Frame frame = make_h2_frame();
    frame.span(kAtom_x)[1] = .8;
    for (const auto method : {ATV::semiempirical::SemiEmpiricalMethod::MNDO,
                              ATV::semiempirical::SemiEmpiricalMethod::PM3}) {
        NDDOConfig config;
        config.method = method;
        NDDOSolver supported{config};
        ASSERT_NO_THROW(supported.build(frame));
        frame.span(kAtom_atomic_number)[0] = 16;
        EXPECT_THROW(supported.scf_prepare(frame), std::runtime_error);
        frame.span(kAtom_atomic_number)[0] = 1;
        EXPECT_NO_THROW(supported.scf_prepare(frame));
    }
}

TEST(NDDOSolver, ScfPrepareRebuildsElementIdentityAtUnchangedSize) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    frame.span(kAtom_atomic_number)[0] = 8;
    solver.scf_prepare(frame);
    EXPECT_EQ(solver.system().atoms[0].atomic_number, 8);
    EXPECT_EQ(solver.system().n_electrons, 6);
    EXPECT_EQ(solver.system().n_orbitals, 4);
    EXPECT_FALSE(solver.has_density());
}

TEST(NDDOSolver, ScfPrepareRebuildsAtomCount) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    cpu::Frame hydrogen(2);
    for (int a = 0; a < 2; ++a) {
        hydrogen.span(kAtom_atomic_number)[a] = 1;
        hydrogen.span(kAtom_x)[a] = 0.74 * a;
        hydrogen.span(kAtom_y)[a] = hydrogen.span(kAtom_z)[a] = 0;
    }
    solver.scf_prepare(hydrogen);
    EXPECT_EQ(solver.system().atoms.size(), 2);
    EXPECT_EQ(solver.system().n_orbitals, 2);
    EXPECT_EQ(solver.system().n_electrons, 2);
}

TEST(NDDOSolver, ScfPrepareRejectsInvalidGeometryAndCanRetry) {
    cpu::Frame frame(2);
    for (int a = 0; a < 2; ++a) {
        frame.span(kAtom_atomic_number)[a] = 1;
        frame.span(kAtom_x)[a] = 0.74 * a;
        frame.span(kAtom_y)[a] = frame.span(kAtom_z)[a] = 0;
    }
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    solver.result().converged = true;
    frame.span(kAtom_x)[1] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(solver.scf_prepare(frame), std::invalid_argument);
    EXPECT_FALSE(solver.result().converged);
    frame.span(kAtom_x)[1] = 0;
    EXPECT_THROW(solver.scf_prepare(frame), std::invalid_argument);
    frame.span(kAtom_x)[1] = 0.74;
    EXPECT_NO_THROW(solver.scf_prepare(frame));
    cpu::Frame empty;
    EXPECT_THROW(solver.scf_prepare(empty), std::invalid_argument);
}

TEST(NDDOSolver, ComputeForcesWithoutDensityClearsSuccessAndOldForces) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    // A stale result flag must never bypass the converged-density precondition.
    solver.result().converged = true;
    solver.result().forces_ev_a = {1, 2, 3};
    EXPECT_THROW(solver.compute_forces(frame), std::runtime_error);
    EXPECT_FALSE(solver.result().converged);
    EXPECT_TRUE(solver.result().forces_ev_a.empty());
    EXPECT_NO_THROW(solver.scf_prepare(frame));
}

TEST(NDDOSolver, SetScfControlsUpdatesWithoutRebuildingWorkspace) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    const auto* const matrix = solver.state().packed_hcore.data();
    const auto hcore = solver.state().packed_hcore;
    solver.set_scf_controls(700, 1e-11, 1e-13);
    EXPECT_EQ(solver.config().max_iter, 700);
    EXPECT_EQ(solver.config().density_tol, 1e-11);
    EXPECT_EQ(solver.config().energy_tol, 1e-13);
    EXPECT_EQ(solver.state().packed_hcore.data(), matrix);
    EXPECT_EQ(solver.state().packed_hcore, hcore);
}

TEST(NDDOSolver, SetScfControlsRejectsInvalidValuesAndKeepsPrevious) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    solver.set_scf_controls(700, 1e-11, 1e-13);
    EXPECT_THROW(solver.set_scf_controls(0, 1e-8, 1e-10),
                 std::invalid_argument);
    EXPECT_THROW(solver.set_scf_controls(5, 0, 1e-10), std::invalid_argument);
    EXPECT_THROW(solver.set_scf_controls(
                     5, 1e-8, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    EXPECT_THROW(solver.set_scf_controls(
                     5, std::numeric_limits<double>::quiet_NaN(), 1e-10),
                 std::invalid_argument);
    EXPECT_EQ(solver.config().max_iter, 700);
    EXPECT_EQ(solver.config().density_tol, 1e-11);
    EXPECT_EQ(solver.config().energy_tol, 1e-13);
}

TEST(NDDOSolver, ConstructorRejectsNonPositiveMaxIter) {
    NDDOConfig invalid;
    invalid.max_iter = 0;
    EXPECT_THROW((NDDOSolver{invalid}), std::invalid_argument);
}

TEST(NDDOSolver, ScfPrepareKeepsForceStorageReservedByBuild) {
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 0.74 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    EXPECT_TRUE(solver.result().forces_ev_a.empty());
    EXPECT_GE(solver.result().forces_ev_a.capacity(), 6u);
    const auto capacity = solver.result().forces_ev_a.capacity();
    solver.scf_prepare(frame);
    EXPECT_EQ(solver.result().forces_ev_a.capacity(), capacity);

    cpu::Frame larger(4);
    for (int i = 0; i < 4; ++i) {
        larger.span(kAtom_atomic_number)[i] = 1;
        larger.span(kAtom_x)[i] = 0.74 * i;
        larger.span(kAtom_y)[i] = larger.span(kAtom_z)[i] = 0;
    }
    solver.scf_prepare(larger);
    EXPECT_GE(solver.result().forces_ev_a.capacity(), 12u);
    EXPECT_TRUE(solver.result().forces_ev_a.empty());
    EXPECT_FALSE(solver.has_density());
}

TEST(NDDOSolver, CommitDensityRejectsMissingDensity) {
    cpu::Frame frame = make_h2_frame();
    NDDOSolver solver{NDDOConfig{}};
    solver.build(frame);
    solver.scf_prepare(frame);
    EXPECT_THROW(solver.commit_density(), std::runtime_error);
    EXPECT_FALSE(solver.has_density());
}

TEST(NDDOSolver, BuildRefusesOverlappingGeometry) {
    cpu::Frame frame = make_h2_frame();
    frame.span(kAtom_x)[1] = 0.30;
    for (const auto method : {ATV::semiempirical::SemiEmpiricalMethod::AM1,
                              ATV::semiempirical::SemiEmpiricalMethod::RM1,
                              ATV::semiempirical::SemiEmpiricalMethod::MNDO,
                              ATV::semiempirical::SemiEmpiricalMethod::PM3}) {
        NDDOConfig config;
        config.method = method;
        NDDOSolver cold{config};
        EXPECT_THROW(cold.build(frame), std::invalid_argument);
    }
}

TEST(NDDOSolver, ScfPrepareRefusesOverlapBeforeScfAndCanRetry) {
    // The refusal rule itself (`require_nddo_contacts`) is pinned in
    // tests/semiempirical/test_nddo_geometry.cpp; this pins that the solver
    // applies it for every NDDO method.
    cpu::Frame frame = make_h2_frame();
    for (const auto method : {ATV::semiempirical::SemiEmpiricalMethod::AM1,
                              ATV::semiempirical::SemiEmpiricalMethod::RM1,
                              ATV::semiempirical::SemiEmpiricalMethod::MNDO,
                              ATV::semiempirical::SemiEmpiricalMethod::PM3}) {
        NDDOConfig config;
        config.method = method;
        NDDOSolver solver{config};
        solver.build(frame);
        frame.span(kAtom_x)[1] = 0.30;
        EXPECT_THROW(solver.scf_prepare(frame), std::invalid_argument);
        EXPECT_FALSE(solver.result().converged);
        frame.span(kAtom_x)[1] = 0.74;
        EXPECT_NO_THROW(solver.scf_prepare(frame));
    }
}

TEST(NDDOSolver, BuildRejectsInvalidSpinOccupations) {
    auto frame = make_h2_frame();
    for (int multiplicity : {0, 2, 5, std::numeric_limits<int>::max()}) {
        NDDOSolver solver{NDDOConfig{.multiplicity = multiplicity}};
        EXPECT_THROW(solver.build(frame), std::runtime_error);
        EXPECT_FALSE(solver.built());
    }
    NDDOSolver rm1{
        NDDOConfig{.method = ATV::semiempirical::SemiEmpiricalMethod::RM1,
                   .multiplicity = 3}};
    EXPECT_THROW(rm1.build(frame), std::runtime_error);
}

TEST(NDDOSolver, BuildSeedsSeparateSpinTraces) {
    auto frame = make_h2_frame();
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[1] = 1.1;
    NDDOSolver solver{NDDOConfig{.multiplicity = 2}};
    solver.build(frame);
    const auto& state = solver.state();
    double alpha = 0, beta = 0;
    for (int i = 0; i < solver.system().n_orbitals; ++i) {
        const auto k = packed_index(i, i);
        alpha += state.initial_spin_density[k];
        beta += state.initial_packed_density[k] - state.initial_spin_density[k];
    }
    EXPECT_NEAR(alpha, 3, 1e-12);
    EXPECT_NEAR(beta, 2, 1e-12);
}

TEST(NDDOSolver, CommitStagedDensityHonorsDiscardAndFailedRebuild) {
    auto frame = make_h2_frame();
    NDDOSolver solver{NDDOConfig{.multiplicity = 3}};
    solver.build(frame);
    solver.scf_prepare(frame);
    ASSERT_EQ(solver.system().n_beta, 0);
    solver.result().converged = true;
    solver.stage_density();
    solver.discard_staged_density();
    solver.commit_staged_density();
    EXPECT_FALSE(solver.has_density());
    solver.commit_density();
    EXPECT_TRUE(solver.has_density());
    solver.stage_density();
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_atomic_number)[1] = 1;
    EXPECT_THROW(solver.build(frame), std::runtime_error);
    solver.commit_staged_density();
    EXPECT_FALSE(solver.has_density());
    EXPECT_FALSE(solver.built());
}

TEST(NDDOSolver, StageDensityRejectsUnconvergedReplacement) {
    auto frame = make_h2_frame();
    NDDOSolver solver{NDDOConfig{.multiplicity = 3}};
    solver.build(frame);
    solver.scf_prepare(frame);
    solver.result().converged = true;
    solver.commit_density();

    frame.span(kAtom_x)[1] += 0.05;
    solver.scf_prepare(frame);
    EXPECT_THROW(solver.stage_density(), std::runtime_error);
    EXPECT_TRUE(solver.has_density());
}

TEST(NDDOSolver, ScfCheckCancelsOneElectronSelfInteraction) {
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 1;
    atom.span(kAtom_x)[0] = atom.span(kAtom_y)[0] = atom.span(kAtom_z)[0] = 0;
    NDDOSolver solver{NDDOConfig{.multiplicity = 2}};
    solver.build(atom);
    solver.scf_prepare(atom);
    // The initial projector is exact for a single 1s AO. No SCF loop.
    solver.scf_check();
    EXPECT_NEAR(solver.result().total_energy_ev, solver.state().packed_hcore[0],
                1e-12);
    EXPECT_DOUBLE_EQ(solver.result().mulliken_charges[0], 0);
}

TEST(NDDOSolver, ScfDensityIncludesReinforcingSpinChanges) {
    cpu::Frame chain(3);
    for (int i = 0; i < 3; ++i) {
        chain.span(kAtom_atomic_number)[i] = 1;
        chain.span(kAtom_x)[i] = 0.9 * i;
        chain.span(kAtom_y)[i] = chain.span(kAtom_z)[i] = 0;
    }
    NDDOSolver solver{NDDOConfig{.multiplicity = 2}};
    solver.build(chain);
    solver.scf_prepare(chain);
    solver.scf_diagonalize();
    solver.scf_density();
    // From the diagonal guess each spin projector has off-diagonals
    // bounded by 1/2 and diagonal changes bounded by 2/3. Both spins
    // contribute to the nearest-neighbour bond in the total density.
    EXPECT_GT(solver.density_residual(), 2.0 / 3.0);
}

TEST(NDDOSolver, SetScfControlsCapsOnlyLooseOpenShellDensityTolerance) {
    NDDOSolver solver{NDDOConfig{.multiplicity = 2}};
    solver.set_scf_controls(200, 1e-10, 1e-12);
    EXPECT_DOUBLE_EQ(solver.config().density_tol, 1e-13);
    EXPECT_DOUBLE_EQ(solver.config().energy_tol, 1e-12);
    solver.set_scf_controls(200, 1e-14, 1e-12);
    EXPECT_DOUBLE_EQ(solver.config().density_tol, 1e-14);
}
