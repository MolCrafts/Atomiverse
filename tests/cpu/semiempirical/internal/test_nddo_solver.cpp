/// @file tests/cpu/semiempirical/internal/test_nddo_solver.cpp
/// @brief Unit tests of `NDDOSolver` (cpu/semiempirical/internal/nddo_solver.h):
///        the preparation boundaries of `build()` / `scf_prepare()`, SCF
///        controls, force-storage reservation and the refusals of
///        `compute_forces()` / `commit_density()`; no self-consistency loop.
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"
#include "support/reference.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace
{

/// Two hydrogens 0.74 Å apart along x.
cpu::Frame make_h2_frame()
{
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 0.74 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    return frame;
}

} // namespace

TEST(NDDOSolver, BuildChecksSingletOccupationsForMndoPm3)
{
    cpu::Frame frame = make_h2_frame();
    frame.span(kAtom_x)[1] = .8;
    for (const auto method :
         {ATV::semiempirical::SemiEmpiricalMethod::MNDO, ATV::semiempirical::SemiEmpiricalMethod::PM3})
    {
        NDDOSolver supported{method};
        EXPECT_NO_THROW(supported.build(frame));
        EXPECT_EQ(supported.result().method, method);
        EXPECT_FALSE(supported.result().converged);
        // CH has five valence electrons before applying the signed charge.
        auto ch = frame;
        ch.span(kAtom_atomic_number)[0] = 6;
        for (int charge : {-1, 1})
        {
            NDDOSolver ion{method, charge};
            ASSERT_NO_THROW(ion.build(ch));
            EXPECT_EQ(ion.system().n_alpha, (5 - charge) / 2);
            EXPECT_EQ(ion.system().n_beta, ion.system().n_alpha);
        }
        NDDOSolver full{method, -2};
        ASSERT_NO_THROW(full.build(frame));
        EXPECT_EQ(full.system().n_alpha, 2);
        EXPECT_EQ(full.system().n_beta, 2);
        NDDOSolver charged{method, /*charge=*/1};
        atv_test::semiempirical::expect_throw_has<std::invalid_argument>([&] { charged.build(frame); }, {"even"});
        for (int charge : {2, -4, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
        {
            SCOPED_TRACE(charge);
            NDDOSolver invalid{method, charge};
            atv_test::semiempirical::expect_throw_has<std::invalid_argument>([&] { invalid.build(frame); },
                                                                             {"capacity"});
        }
        NDDOSolver triplet{method, 0, /*multiplicity=*/3};
        EXPECT_THROW(triplet.build(frame), std::invalid_argument);
    }
}

// AmberTools 26.0 SQM 19, sqm -O -i sqm.in -o sqm.out. Singlet, qm_theory
// and qmcharge below, coordinates in Angstrom, maxcyc=0, tight_p_conv=1,
// scfconv=1.d-10, itrmax=1000, verbosity=4, printcharges=1. The "QM core -
// QM core energy" is independent of the density and printed to 1e-8 eV.
TEST(NDDOSolver, BuildMatchesSqmCoreRepulsionForAmmoniumAndMethanoate)
{
    using Method = ATV::semiempirical::SemiEmpiricalMethod;
    struct Site
    {
        int number;
        StorageReal x, y, z;
    };
    const std::vector<Site> ammonium{
        {7, 0, 0, 0}, {1, .62, .60, .56}, {1, -.59, -.61, .63}, {1, -.62, .54, -.59}, {1, .55, -.58, -.61}};
    const std::vector<Site> methanoate{{6, 0, 0, 0}, {8, 1.22, .08, .03}, {8, -.61, 1.12, -.04}, {1, -.58, -.94, .08}};
    const auto check = [](Method method, int charge, const std::vector<Site>& sites, double core_ev) {
        SCOPED_TRACE(testing::Message() << ATV::semiempirical::nddo_method_name(method) << " charge " << charge);
        cpu::Frame frame(static_cast<LocalInt>(sites.size()));
        for (std::size_t i = 0; i < sites.size(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = sites[i].number;
            frame.span(kAtom_x)[i] = sites[i].x;
            frame.span(kAtom_y)[i] = sites[i].y;
            frame.span(kAtom_z)[i] = sites[i].z;
        }
        NDDOSolver solver{method, charge};
        solver.build(frame);
        EXPECT_EQ(solver.result().iterations, 0);
        EXPECT_NEAR(solver.state().nuclear_repulsion_ev, core_ev, 1e-8);
    };
    check(Method::MNDO, +1, ammonium, 261.15875798);
    check(Method::MNDO, -1, methanoate, 789.83832006);
    check(Method::PM3, +1, ammonium, 256.89865135);
    check(Method::PM3, -1, methanoate, 781.87110478);
}

TEST(NDDOSolver, ScfPrepareRejectsUnvalidatedElementForMndoPm3)
{
    cpu::Frame frame = make_h2_frame();
    frame.span(kAtom_x)[1] = .8;
    for (const auto method :
         {ATV::semiempirical::SemiEmpiricalMethod::MNDO, ATV::semiempirical::SemiEmpiricalMethod::PM3})
    {
        NDDOSolver supported{method};
        ASSERT_NO_THROW(supported.build(frame));
        frame.span(kAtom_atomic_number)[0] = 16;
        EXPECT_THROW(supported.scf_prepare(frame), std::runtime_error);
        frame.span(kAtom_atomic_number)[0] = 1;
        EXPECT_NO_THROW(supported.scf_prepare(frame));
    }
}

TEST(NDDOSolver, ScfPrepareRebuildsElementIdentityAtUnchangedSize)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    NDDOSolver solver;
    solver.build(frame);
    frame.span(kAtom_atomic_number)[0] = 8;
    solver.scf_prepare(frame);
    EXPECT_EQ(solver.system().atoms[0].atomic_number, 8);
    EXPECT_EQ(solver.system().n_electrons, 6);
    EXPECT_EQ(solver.system().n_orbitals, 4);
    EXPECT_FALSE(solver.has_density());
}

TEST(NDDOSolver, ScfPrepareRebuildsAtomCount)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    NDDOSolver solver;
    solver.build(frame);
    cpu::Frame hydrogen(2);
    for (int a = 0; a < 2; ++a)
    {
        hydrogen.span(kAtom_atomic_number)[a] = 1;
        hydrogen.span(kAtom_x)[a] = 0.74 * a;
        hydrogen.span(kAtom_y)[a] = hydrogen.span(kAtom_z)[a] = 0;
    }
    solver.scf_prepare(hydrogen);
    EXPECT_EQ(solver.system().atoms.size(), 2);
    EXPECT_EQ(solver.system().n_orbitals, 2);
    EXPECT_EQ(solver.system().n_electrons, 2);
}

TEST(NDDOSolver, ScfPrepareRejectsInvalidGeometryAndCanRetry)
{
    cpu::Frame frame(2);
    for (int a = 0; a < 2; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = 1;
        frame.span(kAtom_x)[a] = 0.74 * a;
        frame.span(kAtom_y)[a] = frame.span(kAtom_z)[a] = 0;
    }
    NDDOSolver solver;
    solver.build(frame);
    solver.result().converged = true;
    solver.result().dipole_debye.emplace();
    frame.span(kAtom_x)[1] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(solver.scf_prepare(frame), std::invalid_argument);
    EXPECT_FALSE(solver.result().converged);
    EXPECT_FALSE(solver.last_result().dipole_debye);
    frame.span(kAtom_x)[1] = 0;
    EXPECT_THROW(solver.scf_prepare(frame), std::invalid_argument);
    frame.span(kAtom_x)[1] = 0.74;
    EXPECT_NO_THROW(solver.scf_prepare(frame));
    cpu::Frame empty;
    EXPECT_THROW(solver.scf_prepare(empty), std::invalid_argument);
}

TEST(NDDOSolver, ComputeForcesWithoutDensityClearsSuccessAndOldForces)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    NDDOSolver solver;
    solver.build(frame);
    // A stale result flag must never bypass the converged-density precondition.
    solver.result().converged = true;
    solver.result().dipole_debye.emplace();
    solver.result().forces_ev_a = {1, 2, 3};
    solver.result().orbital_energies_ev = {-3, 1};
    solver.result().homo_lumo_gap_ev = 4;
    EXPECT_THROW(solver.compute_forces(frame), std::runtime_error);
    EXPECT_TRUE(solver.result().orbital_energies_ev.empty());
    EXPECT_TRUE(std::isnan(solver.result().homo_lumo_gap_ev));
    EXPECT_FALSE(solver.result().converged);
    EXPECT_TRUE(solver.result().forces_ev_a.empty());
    EXPECT_FALSE(solver.last_result().dipole_debye);
    EXPECT_NO_THROW(solver.scf_prepare(frame));
}

TEST(NDDOSolver, ResetHistoryAndRebuildInvalidateTheDipole)
{
    const auto frame = make_h2_frame();
    NDDOSolver solver;
    solver.build(frame);
    solver.result().converged = true;
    solver.result().dipole_debye.emplace();
    solver.reset_history();
    EXPECT_FALSE(solver.last_result().converged);
    EXPECT_FALSE(solver.last_result().dipole_debye);

    solver.result().converged = true;
    solver.result().dipole_debye.emplace();
    solver.build(frame);
    EXPECT_FALSE(solver.last_result().converged);
    EXPECT_FALSE(solver.last_result().dipole_debye);
}

TEST(NDDOSolver, SetControlsUpdatesWithoutRebuildingWorkspace)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    NDDOSolver solver;
    solver.build(frame);
    const auto* const matrix = solver.state().packed_hcore.data();
    const auto hcore = solver.state().packed_hcore;
    ATV::semiempirical::NddoControls method(ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, 1);
    method.set_convergence(1e-11, 1e-13);
    method.set_max_iter(700);
    solver.set_controls(method);
    EXPECT_EQ(solver.max_iter(), 700);
    EXPECT_EQ(solver.density_tol(), 1e-11);
    EXPECT_EQ(solver.energy_tol(), 1e-13);
    EXPECT_EQ(solver.state().packed_hcore.data(), matrix);
    EXPECT_EQ(solver.state().packed_hcore, hcore);
}

TEST(NDDOSolver, ScfPrepareKeepsForceStorageReservedByBuild)
{
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 0.74 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    NDDOSolver solver;
    solver.build(frame);
    EXPECT_TRUE(solver.result().forces_ev_a.empty());
    EXPECT_GE(solver.result().forces_ev_a.capacity(), 6u);
    const auto capacity = solver.result().forces_ev_a.capacity();
    solver.scf_prepare(frame);
    EXPECT_EQ(solver.result().forces_ev_a.capacity(), capacity);

    cpu::Frame larger(4);
    for (int i = 0; i < 4; ++i)
    {
        larger.span(kAtom_atomic_number)[i] = 1;
        larger.span(kAtom_x)[i] = 0.74 * i;
        larger.span(kAtom_y)[i] = larger.span(kAtom_z)[i] = 0;
    }
    solver.scf_prepare(larger);
    EXPECT_GE(solver.result().forces_ev_a.capacity(), 12u);
    EXPECT_TRUE(solver.result().forces_ev_a.empty());
    EXPECT_FALSE(solver.has_density());
}

TEST(NDDOSolver, CommitDensityRejectsMissingDensity)
{
    cpu::Frame frame = make_h2_frame();
    NDDOSolver solver;
    solver.build(frame);
    solver.scf_prepare(frame);
    EXPECT_THROW(solver.commit_density(), std::runtime_error);
    EXPECT_FALSE(solver.has_density());
}

TEST(NDDOSolver, BuildRefusesOverlappingGeometry)
{
    cpu::Frame frame = make_h2_frame();
    frame.span(kAtom_x)[1] = 0.30;
    for (const auto method :
         {ATV::semiempirical::SemiEmpiricalMethod::AM1, ATV::semiempirical::SemiEmpiricalMethod::RM1,
          ATV::semiempirical::SemiEmpiricalMethod::MNDO, ATV::semiempirical::SemiEmpiricalMethod::PM3})
    {
        NDDOSolver cold{method};
        EXPECT_THROW(cold.build(frame), std::invalid_argument);
    }
}

TEST(NDDOSolver, ScfPrepareRefusesOverlapBeforeScfAndCanRetry)
{
    // The refusal rule itself (`require_nddo_contacts`) is pinned in
    // tests/semiempirical/test_nddo_geometry.cpp; this pins that the solver
    // applies it for every NDDO method.
    cpu::Frame frame = make_h2_frame();
    for (const auto method :
         {ATV::semiempirical::SemiEmpiricalMethod::AM1, ATV::semiempirical::SemiEmpiricalMethod::RM1,
          ATV::semiempirical::SemiEmpiricalMethod::MNDO, ATV::semiempirical::SemiEmpiricalMethod::PM3})
    {
        NDDOSolver solver{method};
        solver.build(frame);
        frame.span(kAtom_x)[1] = 0.30;
        EXPECT_THROW(solver.scf_prepare(frame), std::invalid_argument);
        EXPECT_FALSE(solver.result().converged);
        frame.span(kAtom_x)[1] = 0.74;
        EXPECT_NO_THROW(solver.scf_prepare(frame));
    }
}

TEST(NDDOSolver, BuildRejectsInvalidSpinOccupations)
{
    auto frame = make_h2_frame();
    for (int multiplicity : {0, 2, 5, std::numeric_limits<int>::max()})
    {
        NDDOSolver solver{ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, multiplicity};
        EXPECT_THROW(solver.build(frame), std::runtime_error);
        EXPECT_FALSE(solver.built());
    }
    NDDOSolver rm1{ATV::semiempirical::SemiEmpiricalMethod::RM1, 0, 3};
    EXPECT_THROW(rm1.build(frame), std::runtime_error);
}

TEST(NDDOSolver, BuildSeedsSeparateSpinTraces)
{
    auto frame = make_h2_frame();
    frame.span(kAtom_atomic_number)[0] = 6;
    frame.span(kAtom_x)[1] = 1.1;
    NDDOSolver solver{ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, 2};
    solver.build(frame);
    const auto& state = solver.state();
    double alpha = 0;
    double beta = 0;
    for (int i = 0; i < solver.system().n_orbitals; ++i)
    {
        const auto k = packed_index(i, i);
        alpha += state.initial_spin_density[k];
        beta += state.initial_packed_density[k] - state.initial_spin_density[k];
    }
    EXPECT_NEAR(alpha, 3, 1e-12);
    EXPECT_NEAR(beta, 2, 1e-12);
}

TEST(NDDOSolver, CommitStagedDensityHonorsDiscardAndFailedRebuild)
{
    auto frame = make_h2_frame();
    NDDOSolver solver{ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, 3};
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

TEST(NDDOSolver, StageDensityRejectsUnconvergedReplacement)
{
    auto frame = make_h2_frame();
    NDDOSolver solver{ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, 3};
    solver.build(frame);
    solver.scf_prepare(frame);
    solver.result().converged = true;
    solver.commit_density();

    frame.span(kAtom_x)[1] += 0.05;
    solver.scf_prepare(frame);
    EXPECT_THROW(solver.stage_density(), std::runtime_error);
    EXPECT_TRUE(solver.has_density());
}

TEST(NDDOSolver, ScfCheckCancelsOneElectronSelfInteraction)
{
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 1;
    atom.span(kAtom_x)[0] = atom.span(kAtom_y)[0] = atom.span(kAtom_z)[0] = 0;
    NDDOSolver solver{ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, 2};
    solver.build(atom);
    solver.scf_prepare(atom);
    // The initial projector is exact for a single 1s AO. No SCF loop.
    solver.scf_check();
    EXPECT_NEAR(solver.result().total_energy_ev, solver.state().packed_hcore[0], 1e-12);
    EXPECT_DOUBLE_EQ(solver.result().mulliken_charges[0], 0);
}

TEST(NDDOSolver, ScfDensityIncludesReinforcingSpinChanges)
{
    cpu::Frame chain(3);
    for (int i = 0; i < 3; ++i)
    {
        chain.span(kAtom_atomic_number)[i] = 1;
        chain.span(kAtom_x)[i] = 0.9 * i;
        chain.span(kAtom_y)[i] = chain.span(kAtom_z)[i] = 0;
    }
    NDDOSolver solver{ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, 2};
    solver.build(chain);
    solver.scf_prepare(chain);
    solver.scf_diagonalize();
    solver.scf_density();
    // From the diagonal guess each spin projector has off-diagonals
    // bounded by 1/2 and diagonal changes bounded by 2/3. Both spins
    // contribute to the nearest-neighbour bond in the total density.
    EXPECT_GT(solver.density_residual(), 2.0 / 3.0);
}

// OpenMOPAC 23.2.5, archive b8e7e3a61c:tools/tb_oracle/inputs/mopac/.
// Each record starts with Z and xyz [A] from inputs/<name>.mop:4-end.
// live-23.2.5 (am1-water, rm1-water) and mndo-pm3-23.2.5 (mndo-water,
// pm3-water): outputs/<name>.aux.txt:76-86, total P, levels [eV] and
// occupations [e]. uhf-23.2.5/outputs/ch3.aux.txt:91-112 gives both spins.
// Gaps use the adjacent AUX values at the electron counts on lines 30 or 54-55.
TEST(NDDOSolver, ComputeOrbitalsAtFixedReferenceDensities)
{
    using Method = ATV::semiempirical::SemiEmpiricalMethod;
    atv_test::Reference in("nddo_orbitals");
    for (const auto& [method, multiplicity] :
         {std::pair{Method::AM1, 1}, {Method::RM1, 1}, {Method::MNDO, 1}, {Method::PM3, 1}, {Method::AM1, 2}})
    {
        SCOPED_TRACE(testing::Message() << static_cast<int>(method) << " multiplicity " << multiplicity);
        std::vector<int> z;
        std::vector<double> xyz;
        in(z, xyz);
        ASSERT_EQ(xyz.size(), 3 * z.size());
        cpu::Frame frame(static_cast<int>(z.size()));
        for (std::size_t i = 0; i < z.size(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = z[i];
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[3 * i]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[3 * i + 1]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[3 * i + 2]);
        }
        const NDDOSystem system(frame, 0, multiplicity, method);
        const auto core = NDDOHCoreBuilder{}.build(system, frame);
        NDDODiagonalizer diagonalizer;
        diagonalizer.build(system.n_orbitals);
        struct Channel
        {
            std::vector<double> density;
            std::vector<double> levels;
            std::vector<double> occupations;
            double gap = 0;
        };
        Channel first;
        Channel beta;
        in(first.density, first.levels, first.occupations, first.gap);
        auto total = first.density;
        if (multiplicity == 1)
        {
            for (double& value : first.density)
                value *= 0.5;
        }
        else
        {
            in(beta.density, beta.levels, beta.occupations, beta.gap);
            ASSERT_EQ(total.size(), beta.density.size());
            for (std::size_t i = 0; i < total.size(); ++i)
                total[i] += beta.density[i];
        }
        const auto check = [&](const Channel& channel, int occupied) {
            const auto fock = NDDOFockBuilder{}.build(system, frame, core.packed_hcore, total, channel.density);
            std::vector<double> levels;
            std::vector<double> occupations;
            const double gap =
                diagonalizer.spectrum_packed(fock, occupied, multiplicity == 1 ? 2 : 1, levels, occupations);
            ASSERT_EQ(levels.size(), channel.levels.size());
            EXPECT_EQ(occupations, channel.occupations);
            for (std::size_t i = 0; i < levels.size(); ++i)
                EXPECT_NEAR(levels[i], channel.levels[i], 1e-5) << i;
            EXPECT_NEAR(gap, channel.gap, 1e-5);
        };
        check(first, system.n_alpha);
        if (multiplicity != 1)
            check(beta, system.n_beta);
    }
}

TEST(NDDOSolver, ComputeOrbitalsSeparatesExchangeAndClearsBothSpinsOnReset)
{
    cpu::Frame atom(1);
    atom.span(kAtom_atomic_number)[0] = 1;
    atom.span(kAtom_x)[0] = atom.span(kAtom_y)[0] = atom.span(kAtom_z)[0] = 0;
    NDDOSolver solver{ATV::semiempirical::SemiEmpiricalMethod::AM1, 0, 2};
    solver.build(atom);
    solver.scf_prepare(atom);
    EXPECT_THROW(solver.compute_orbitals(), std::runtime_error);
    // The initial hydrogen density is exact. Exchange cancels the self
    // interaction only for the occupied spin, leaving J(1s,1s) for beta.
    solver.result().converged = true;
    solver.compute_orbitals();
    const auto& result = solver.last_result();
    EXPECT_EQ(result.packed_density, std::vector<double>{1.0});
    EXPECT_EQ(result.packed_alpha_density, std::vector<double>{1.0});
    EXPECT_EQ(result.packed_beta_density, std::vector<double>{0.0});
    // A single alpha electron is a pure doublet, S(S+1) = 3/4.
    EXPECT_EQ(result.n_alpha, 1);
    EXPECT_EQ(result.n_beta, 0);
    EXPECT_EQ(result.spin_populations, std::vector<double>{1.0});
    EXPECT_EQ(result.spin_squared, 0.75);
    const auto& h = *solver.system().atoms.front().params;
    ASSERT_EQ(result.alpha_orbital_energies_ev.size(), 1u);
    ASSERT_EQ(result.beta_orbital_energies_ev.size(), 1u);
    EXPECT_NEAR(result.alpha_orbital_energies_ev[0], h.uss, 1e-12);
    EXPECT_NEAR(result.beta_orbital_energies_ev[0], h.uss + h.gss, 1e-12);
    EXPECT_TRUE(result.orbital_energies_ev.empty());
    EXPECT_TRUE(std::isnan(result.alpha_homo_lumo_gap_ev));
    EXPECT_TRUE(std::isnan(result.beta_homo_lumo_gap_ev));
    solver.reset_history();
    EXPECT_FALSE(result.converged);
    EXPECT_TRUE(result.packed_density.empty());
    EXPECT_TRUE(result.packed_alpha_density.empty());
    EXPECT_TRUE(result.packed_beta_density.empty());
    EXPECT_TRUE(result.alpha_orbital_energies_ev.empty());
    EXPECT_TRUE(result.beta_orbital_energies_ev.empty());
    EXPECT_TRUE(result.alpha_occupations.empty());
    EXPECT_TRUE(result.beta_occupations.empty());
    EXPECT_FALSE(result.n_alpha);
    EXPECT_FALSE(result.n_beta);
    EXPECT_TRUE(result.spin_populations.empty());
    EXPECT_FALSE(result.spin_squared);
}
