/// @file tests/cpu/task/test_task_materializer.cpp
/// @brief Unit tests for `cpu::task::TaskMaterializer` — the rank-agnostic
///        rebuilder that turns a TaskSpec into a runnable pipeline.
///
/// The fidelity contract under test: the driver materialized from a TaskSpec,
/// consumed via the single task-kind-agnostic `run(frame)` entry, is THE SAME
/// object a user would hand-build — so one `run()` of a few steps on a tiny
/// frame must agree BITWISE (EXPECT_EQ, no tolerance) with a directly-built
/// `cpu::md::MD` / `cpu::Evaluate` / `cpu::minimizer::Minimize` pipeline on an
/// identically constructed frame, one test per params arm. A params arm whose
/// domain was compiled out is refused by the constructor. Serial, no MPI.

#include <gtest/gtest.h>
#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/barostat.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/fix_lincs.h"
#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/parrinello_rahman_npt.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/pme.h"
#endif
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/minimize/cell_relax.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#ifdef ATV_HAS_PW
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#endif
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/potentials/angle_cosine.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/improper_harmonic.h"
#include "atomiverse/cpu/potentials/pair_born.h"
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"
#ifdef ATV_HAS_IO
#include "atomiverse/cpu/record/xyz_recorder.h"
#endif
#ifdef ATV_HAS_IO
#include "atomiverse/cpu/record/mrec_recorder.h"
#include "atomiverse/molpy.hpp"
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cpu/semiempirical/am1_solver.h"
#endif
#include "atomiverse/cpu/task/task_materializer.h"
#include "atomiverse/cpu/task/task_spec.h"

using namespace ATV;
using namespace ATV::cpu::task;

namespace {

// The bitwise-equality claims below compare two runs of the SAME pipeline
// configuration inside one process. Under OpenMP (> 1 thread) the force
// reduction order varies between runs, so bitwise equality only holds
// single-threaded — pin it before any parallel region fires (the
// test_evaluate_driver / test_scf_lindep convention; setenv would be too
// late, libgomp snapshots OMP_NUM_THREADS in its ELF constructor). This
// does not weaken the fidelity contract (materializer ≡ hand-built
// driver); it only removes scheduler noise from the comparison.
#ifdef _OPENMP
[[maybe_unused]] const bool kOmpPinned = [] {
    omp_set_num_threads(1);
    return true;
}();
#endif

// ── LJ fixture ──────────────────────────────────────────────────────────

// Argon-like LJ parameters; kSpacing ≈ 2^(1/6)·σ so the cluster starts near
// the LJ minimum and 5 steps at 1 fs stay tame. Classical MD runs on the
// LAMMPS lj row (boltz = mvv2e = ftm2v = 1), so with energies in
// eV, lengths in Å and masses in amu the time unit is sqrt(amu·Å²/eV)
// ≈ 10.18 fs and temperatures are k_B·T in eV.
constexpr double kEps = 0.0104;             // [eV]
constexpr double kSigma = 3.4;              // [Å]
constexpr double kCutoff = 6.0;             // [Å]
constexpr double kSkin = 0.3;               // [Å]
constexpr double kDt = 0.09822694585667956; // 1 fs = 1/sqrt(103.6427)
constexpr double kSpacing = 3.8;            // [Å]
constexpr double kTinit = 8.617333262e-4;   // k_B · 10 K [eV]
constexpr unsigned kSeed = 42u;
constexpr int kNSteps = 5;

// Electrostatics. α is the Ewald splitting parameter [1/Å]: it must be
// IDENTICAL on the real-space (`CoulLong`) and reciprocal-space
// (`KSpacePME`) halves or the driver refuses to build, so both the TaskSpec
// entries and the hand-built twin read it from here. 3.5/r_c is the LAMMPS
// rule of thumb: erfc(3.5) ≈ 7e-7, i.e. the screened real-space pair term
// is negligible by the cutoff (regressions/md/npt/REFERENCE.md).
constexpr double kAlpha = 3.5 / kCutoff; // [1/Å]
constexpr double kPmeSpacing = 1.0;      // [Å] target PME grid spacing
constexpr int kPmeOrder = 6;             // B-spline interpolation order

/// @brief Deterministic 10-atom LJ cluster (two rows of five along x) in a
///        30 Å cubic box — literals only, so two constructions are bitwise
///        identical (the test_bcast_frame reference-frame pattern).
cpu::Frame make_lj_frame() {
    constexpr int n = 10;
    cpu::Frame frame(n);
    for (int i = 0; i < n; ++i) {
        const int col = i % 5;
        const int row = i / 5;
        frame.span(ATV::kAtom_x)[i] = 8.0 + kSpacing * static_cast<double>(col);
        frame.span(ATV::kAtom_y)[i] =
            10.0 + kSpacing * static_cast<double>(row);
        frame.span(ATV::kAtom_z)[i] = 15.0;
        frame.span(ATV::kAtom_mass)[i] = 39.948;
        frame.span(ATV::kAtom_type)[i] = 18;          // per-type table key
        frame.span(ATV::kAtom_atomic_number)[i] = 18; // argon, for XYZ
    }
    frame.box = ATV::cpu::Box::cubic(30.0);
    return frame;
}

/// @brief `make_lj_frame()` with alternating ±1 e on the charge column.
///
/// Ten atoms, so the cell is net neutral — which is what the Ewald split
/// assumes (a charged cell would be silently neutralized by the PME
/// background and the comparison would be about that, not electrostatics).
/// Literals only, so two constructions stay bitwise identical.
cpu::Frame make_charged_lj_frame() {
    cpu::Frame frame = make_lj_frame();
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(ATV::kAtom_charge)[i] = (i % 2 == 0) ? 1.0 : -1.0;
    return frame;
}

/// @brief LJ cluster plus a two-atom harmonic bond (atoms 0–1, bond type 0).
///        Tag map populated first so `add_bond` can resolve global tags,
///        exactly as in tests/mpi/communication/test_bcast_frame.cpp / test_pe_single_chain.
cpu::Frame make_bonded_lj_frame() {
    cpu::Frame frame = make_lj_frame();
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_bond(/*ti=*/0, /*tj=*/1, /*type=*/0);
    frame.build_special_list();
    return frame;
}

/// @brief Bitwise frame agreement: scalars.energy and every atoms.x/y/z.
void expect_frames_bitwise_equal(const cpu::Frame& got,
                                 const cpu::Frame& want) {
    EXPECT_EQ(got.meta.get(ATV::kEnergy), want.meta.get(ATV::kEnergy));
    ASSERT_EQ(got.nlocal(), want.nlocal());
    const int n = want.nlocal();
    for (int i = 0; i < n; ++i) {
        SCOPED_TRACE("atom " + std::to_string(i));
        EXPECT_EQ(got.span(ATV::kAtom_x)[i], want.span(ATV::kAtom_x)[i]);
        EXPECT_EQ(got.span(ATV::kAtom_y)[i], want.span(ATV::kAtom_y)[i]);
        EXPECT_EQ(got.span(ATV::kAtom_z)[i], want.span(ATV::kAtom_z)[i]);
    }
}

/// @brief Bitwise cell agreement — all nine `Mat3` entries.
///
/// `expect_frames_bitwise_equal` covers energy and coordinates only, which is
/// everything a fixed-cell run can change. A variable-cell optimizer moves
/// the BOX as well, and it is the only state a cell relaxer writes that is
/// not a coordinate — so a materializer arm that dropped, say, `bulk_mod`
/// would still show identical atoms (they scale affinely with the cell) and
/// a different cell. Full matrix, not just `length(d)`: a triclinic relaxer
/// writes the off-diagonals.
void expect_boxes_bitwise_equal(const cpu::Box& got, const cpu::Box& want) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            SCOPED_TRACE("cell(" + std::to_string(i) + "," + std::to_string(j)
                         + ")");
            EXPECT_EQ(got.cell()(i, j), want.cell()(i, j));
        }
}

std::vector<std::vector<std::string>>
plan_signature(const Plan<cpu::Component>& plan) {
    std::vector<std::vector<std::string>> result;
    result.reserve(plan.slots.size());
    for (const auto& slot : plan.slots) {
        auto& names = result.emplace_back();
        names.reserve(slot.ops.size());
        for (const auto& op : slot.ops)
            names.push_back(op.component->name());
    }
    return result;
}

// ── (a) MD equivalence: LJ + NeighborList + VelocityVerlet + InitVelocity ─

TEST(TaskMaterializer, RunMatchesHandBuiltMdForLjEntries) {
    // TaskSpec mirror of the hand-built registration below, entry for entry.
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    // Hand-built driver with identical ctor args and identical registration
    // calls (the minimal working LJ wiring of tests/cpu/test_md_no_alloc.cpp
    // and tests/mpi/test_lj_nve.cpp).
    cpu::Frame direct_frame = make_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero LJ energy — the equivalence check would "
           "be vacuous";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

// ── (b) MD variant: + BondHarmonic (explicit) + NoseHoover (default) ─────

TEST(TaskMaterializer, RunMatchesHandBuiltMdForBondAndNoseHoover) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(MDComponentEntry{BondHarmonicParams{{2.0}, {kSpacing}},
                                       MDBinding{ATV::md::Phase::force, 1}});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{NoseHooverParams{kTinit, 100.0, kDt}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_bonded_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_bonded_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.on(ATV::md::Phase::force).add(cpu::BondHarmonic{{2.0}, {kSpacing}}, 1);
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_thermostat(cpu::md::NoseHoover{kTinit, 100.0, kDt});
    sim.build();
    sim.run(direct_frame, kNSteps);

    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

TEST(TaskMaterializer, RunMatchesHandBuiltMdForFixLangevin) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    // T_start == T_stop, so the ramp span the materializer installs
    // (`set_run_span(0, n_steps)`) is inert — T_live = T_start + delta·0 —
    // and the hand-built twin needs no matching call. Give this entry a
    // real ramp and the twin must gain `lang.set_run_span(0, kNSteps)`.
    entries.push_back(MDComponentEntry{
        FixLangevinParams{kTinit, kTinit, 100.0, kDt, kSeed}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_bonded_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_bonded_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_thermostat(cpu::md::FixLangevin{kTinit, kTinit, 100.0, kDt, kSeed});
    sim.build();
    sim.run(direct_frame, kNSteps);

    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

TEST(TaskMaterializer, RunMatchesHandBuiltMdForNoseHooverNptDefaults) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    // The knob tail is spelled out with the *C++ constructor defaults*
    // ({} would value-initialize couple_axis to {false,false,false} and
    // T_stop to 0.0, neither of which is the hand-built twin's behaviour).
    // T_stop < 0 folds to T_target, so the materializer's set_run_span is
    // inert here and the twin needs none.
    entries.push_back(MDComponentEntry{NoseHooverNhParams{kTinit,
                                                          100.0,
                                                          0.0,
                                                          1000.0,
                                                          kDt,
                                                          0.0,
                                                          3,
                                                          3,
                                                          {true, true, true},
                                                          -1.0},
                                       std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_bonded_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_bonded_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::NoseHooverNH{kTinit, 100.0, 0.0, 1000.0, kDt});
    sim.build();
    sim.run(direct_frame, kNSteps);

    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

// The NPT tail knobs (drag, chain lengths, per-axis couple, T_stop ramp)
// must reach the constructor — every one is set to a non-default value, and
// the ramp span the materializer installs (`set_run_span(0, n_steps)`) is
// live because T_stop != T_target.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForNoseHooverNptKnobs) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(MDComponentEntry{NoseHooverNhParams{kTinit,
                                                          100.0,
                                                          0.0,
                                                          1000.0,
                                                          kDt,
                                                          0.5,
                                                          4,
                                                          4,
                                                          {true, true, false},
                                                          50.0},
                                       std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_bonded_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_bonded_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    cpu::md::NoseHooverNH nh{
        kTinit, 100.0, 0.0, 1000.0, kDt, 0.5, 4, 4, {true, true, false}, 50.0};
    nh.set_run_span(0, kNSteps);
    sim.set_integrator(std::move(nh));
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero LJ energy — the equivalence check would "
           "be vacuous";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

// ParrinelloRahmanNPT is an Integrator (it replaces VelocityVerlet, like
// NoseHooverNH). Note the constructor order T, P, tau_T, tau_P, dt — it
// differs from NoseHooverNH's T, tau_T, P, tau_P, dt. Check that the
// materialized plan binds PR-NPT in the same phases as the direct driver.
TEST(TaskMaterializer, PlanMatchesHandBuiltMdForParrinelloRahmanNpt) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(MDComponentEntry{
        ParrinelloRahmanNptParams{kTinit, 0.0, 100.0, 1000.0, kDt},
        std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), 1});

    TaskMaterializer mat(spec);
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    // No ramp on PR-NPT — no set_run_span on either side.
    sim.set_integrator(
        cpu::md::ParrinelloRahmanNPT{kTinit, 0.0, 100.0, 1000.0, kDt});
    sim.build();
    // Test materialization without running a trajectory; triclinic PR-NPT
    // dynamics are checked by regressions/md/pr_npt_lj.
    EXPECT_EQ(plan_signature(mat.plan()), plan_signature(sim.plan()));
}

// The Berendsen barostat is a Barostat kind: it rides alongside a plain
// VelocityVerlet integrator via `set_barostat`, unlike the NPT integrators
// above which replace it.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForBerendsenBarostat) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{
        BerendsenBarostatParams{0.0, 1000.0, kDt, 2.0}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_bonded_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_bonded_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_barostat(cpu::md::Barostat{0.0, 1000.0, kDt, 2.0});
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero LJ energy — the equivalence check would "
           "be vacuous";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

// ── (b′) Electrostatics through the plural categorical evaluator slot ────
//
// Every Coulomb component is materialized categorically (`std::nullopt`
// binding → `set_evaluator`), which binds at the MD eval phase order 0 —
// the same slot PairLJCut already occupies. That is deliberate: the
// evaluator slot is plural, so the Coulomb style JOINS the pair style
// instead of replacing it. Equal-order ops keep registration order
// (`Plan` stable_sort), so the hand-built twin registers in exactly the
// entry order of the spec — a different order sums the force
// contributions in a different sequence and the bitwise claim would fail
// for a reason that has nothing to do with fidelity.

TEST(TaskMaterializer, RunMatchesHandBuiltMdForPairCoulCut) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{PairCoulCutParams{kCutoff}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_charged_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_charged_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_evaluator(cpu::PairCoulCut{kCutoff});
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero energy — the equivalence check would "
           "be vacuous";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

#ifdef ATV_HAS_KSPACE
// CoulLong + KSpacePME is ONE physical model split across two components,
// and the driver enforces that: exactly one real-space participant, exactly
// one reciprocal-space participant, matching α. Both halves therefore have
// to survive the wire round the same way — dropping either in the
// materializer is a build error, and mis-ordering them is a bitwise
// mismatch here.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForCoulLongAndPme) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    const auto real_space = entries.size();
    entries.push_back(MDComponentEntry{
        CoulLongParams{kAlpha, kCutoff, 0.25, 0.5, 0.75}, std::nullopt});
    entries.push_back(MDComponentEntry{
        KSpacePmeParams{kAlpha, kPmeSpacing, kPmeOrder}, std::nullopt});

    cpu::Frame categorical = make_charged_lj_frame();
    cpu::Frame bound = make_charged_lj_frame();
    cpu::Frame direct_frame = make_charged_lj_frame();
    for (auto* frame : {&categorical, &bound, &direct_frame}) {
        frame->rebuild_tag_index(0, frame->nlocal());
        // Fold the chain around a square so all shells lie inside kCutoff.
        frame->add_bond(0, 1, 0);
        frame->add_bond(1, 6, 0);
        frame->add_bond(6, 5, 0);
        frame->build_special_list();
    }
    const TaskSpec categorical_spec(MDTask{entries, kNSteps});
    TaskMaterializer(categorical_spec).run(categorical);
    entries[real_space].binding = MDBinding{ATV::md::Phase::force, 0};
    const TaskSpec bound_spec(MDTask{std::move(entries), kNSteps});
    TaskMaterializer(bound_spec).run(bound);

    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_evaluator(
        cpu::CoulLong{kAlpha, kCutoff}.set_special_bonds(0.25, 0.5, 0.75));
    // KSpacePME is move-only (it owns FFTW plans), so the prvalue goes
    // straight into the owning setter — no named local to move from.
    sim.set_evaluator(cpu::KSpacePME{kAlpha, kPmeSpacing, kPmeOrder});
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero energy — the equivalence check would "
           "be vacuous";
    expect_frames_bitwise_equal(categorical, direct_frame);
    expect_frames_bitwise_equal(bound, direct_frame);
}

// ID 36: the fused typed LJ + Ewald real space, every knob off its default
// (per-pair cutoff, unshifted, non-Amber specials, r^-4 rows), against the
// same component built by hand.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForPairLJCutCoulLong) {
    const std::vector<LJTypeCoeff> rows = {{18, 18, kEps, kSigma, 5.5}};
    const std::vector<R4TypeCoeff> r4 = {{18, 18, 0.004, 3.0, 5.0}};
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{
        PairLJCutCoulLongParams{rows, kAlpha, kCutoff, 0.0, 0.5, 1.0, 0.0, 0.5,
                                1.0, false, r4, /*tail=*/true},
        std::nullopt});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{
        KSpacePmeParams{kAlpha, kPmeSpacing, kPmeOrder}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_charged_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_charged_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.set_evaluator(cpu::PairLJCutCoulLong{rows, kAlpha, kCutoff}
                          .set_special_bonds(0.0, 0.5, 1.0, 0.0, 0.5, 1.0)
                          .set_energy_shift(false)
                          .set_tail_correction(true)
                          .set_r4_attraction(r4));
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_evaluator(cpu::KSpacePME{kAlpha, kPmeSpacing, kPmeOrder});
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0);
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}
#endif // ATV_HAS_KSPACE

// The typed PairLJCut mirror (rows + per-pair cutoff + r^-4) replays the
// per-type constructor, not the single-type one.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForTypedPairLJCut) {
    const std::vector<LJTypeCoeff> rows = {{18, 18, kEps, kSigma, 5.5}};
    const std::vector<R4TypeCoeff> r4 = {{18, 18, 0.004, 3.0, 5.0}};
    PairLJCutParams typed{0.0, 0.0, kCutoff};
    typed.coeffs = rows;
    typed.r4 = r4;
    typed.tail = true;
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{typed, std::nullopt});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.set_evaluator(
        cpu::PairLJCut{rows, kCutoff}.set_r4_attraction(r4).set_tail_correction(
            true));
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0);
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

// ── (b‴) The widened real-space catalogue (py-pair-styles) ──────────────
//
// Nine styles land in one change and the materializer replays all nine the
// SAME way — categorical `std::nullopt` entry → `set_evaluator`. Three
// parity runs therefore cover the breadth: the pipeline is uniform, so what
// each run has to catch is a per-style CONSTRUCTOR mistake (a dropped
// argument, a swapped pair, a vector rebuilt in the wrong order), which
// lands as a different geometry after a few steps and fails bitwise.
//
// All six pair styles here withdraw their `NeighborConsumer` (O(N²)
// all-pairs walks), so none of these runs registers a NeighborList — the
// MD driver requires an Integrator and one force writer, nothing else
// (`cpu::md::MD::validate_components`).

// Three steps is enough: every claim below is "the two pipelines diverge if
// any constructor argument differs", and divergence is visible on step one.
constexpr int kCatalogueSteps = 3;

// Buckingham A·exp(−r/ρ) − C/r⁶ [A in eV, ρ in Å, C in eV·Å⁶]. ρ = 0.35 Å
// puts the Born-Mayer wall at ~0.1 eV for the fixture's 3.8 Å spacing —
// small, but the whole point is that it is NOT zero.
constexpr double kBuckA = 5000.0;
constexpr double kBuckRho = 0.35;
constexpr double kBuckC = 20.0;
constexpr double kBuckCutoff = 8.0;
// Screened Coulomb A·exp(−κr)/r [A in eV·Å, κ in Å⁻¹].
constexpr double kYukawaA = 2.0;
constexpr double kYukawaKappa = 0.5;
constexpr double kYukawaCutoff = 7.0;
// WCA takes ε and σ ONLY — its cutoff is derived (2^(1/6)·σ), not chosen.
// σ = 3.6 Å puts that derived cutoff at 4.04 Å, outside the 3.8 Å fixture
// spacing, so the repulsive core is live; σ = kSigma would place it at
// 3.816 Å, a hair outside, and the style would contribute ~nothing.
constexpr double kWcaEps = 0.0125;
constexpr double kWcaSigma = 3.6;

TEST(TaskMaterializer, RunMatchesHandBuiltMdForBuckYukawaWca) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    // Three pair styles on the plural evaluator slot at once. Equal-order
    // ops keep registration order (`Plan` stable_sort), so the hand-built
    // twin below registers in exactly this sequence — a different order
    // sums the force contributions differently and the bitwise claim would
    // fail for a reason that has nothing to do with fidelity.
    entries.push_back(MDComponentEntry{
        PairBuckParams{kBuckA, kBuckRho, kBuckC, kBuckCutoff}, std::nullopt});
    entries.push_back(MDComponentEntry{
        PairYukawaParams{kYukawaA, kYukawaKappa, kYukawaCutoff}, std::nullopt});
    entries.push_back(
        MDComponentEntry{PairWcaParams{kWcaEps, kWcaSigma}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kCatalogueSteps});

    cpu::Frame materialized_frame = make_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_lj_frame();
    cpu::md::MD sim;
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_evaluator(cpu::PairBuck{kBuckA, kBuckRho, kBuckC, kBuckCutoff});
    sim.set_evaluator(cpu::PairYukawa{kYukawaA, kYukawaKappa, kYukawaCutoff});
    sim.set_evaluator(cpu::PairWCA{kWcaEps, kWcaSigma});
    sim.build();
    sim.run(direct_frame, kCatalogueSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero energy — the equivalence check would "
           "be vacuous";
    // The run actually moved something: a materializer that built all three
    // styles with zero parameters would still agree bitwise with a twin
    // that did the same, on a frame nothing ever pushed on.
    ASSERT_NE(direct_frame.span(ATV::kAtom_x)[0], 8.0)
        << "no atom moved — the equivalence check would compare two "
           "untouched frames";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

// Morse D(1 − e^{−α(r − r₀)})² [D in eV, α in Å⁻¹, r₀ in Å].
constexpr double kMorseD = 0.35;
constexpr double kMorseAlpha = 1.4;
constexpr double kMorseR0 = 3.9;
constexpr double kMorseCutoff = 6.0;
// Born-Mayer-Huggins, keyed on the force-field type `make_lj_frame` writes
// to `kAtom_type` (18). Type keys are used as-is, not as 0-based dense
// indices, which is exactly why the wire mirror carries the type pair
// explicitly instead of implying it from a row index.
// One row, i.e. the single-type C++ constructor expressed as length-1
// vectors — the shape the multi-type mirror has to keep expressible.
constexpr int kBornType = 18;
constexpr double kBornA = 1.0;
constexpr double kBornRho = 0.3;
constexpr double kBornSigma = 3.0;
constexpr double kBornC = 1.0;
constexpr double kBornD = 0.5;
constexpr double kBornCutoff = 6.0;
// DPD: γ > 0 on purpose. γ = 0 would switch the dissipative AND random
// terms off (σ = √(2γk_BT)) and the parity claim would then say nothing
// about the stochastic half of the style. Both sides run the same seed over
// the same steps, so the two streams are identical and the comparison stays
// bitwise.
constexpr double kDpdA = 12.0;
constexpr double kDpdGamma = 0.5;
constexpr double kDpdCutoff = 4.5;
constexpr std::uint64_t kDpdSeed = 7u;

TEST(TaskMaterializer, RunMatchesHandBuiltMdForMorseBornDpd) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{
        PairMorseParams{kMorseD, kMorseAlpha, kMorseR0, kMorseCutoff},
        std::nullopt});
    entries.push_back(MDComponentEntry{PairBornParams{/*type_i=*/{kBornType},
                                                      /*type_j=*/{kBornType},
                                                      /*A=*/{kBornA},
                                                      /*rho=*/{kBornRho},
                                                      /*sigma=*/{kBornSigma},
                                                      /*C=*/{kBornC},
                                                      /*D=*/{kBornD},
                                                      /*cutoff=*/kBornCutoff,
                                                      /*energy_shift=*/false,
                                                      /*tail=*/true},
                                       std::nullopt});
    entries.push_back(MDComponentEntry{
        PairDpdParams{kDpdA, kDpdGamma, kTinit, kDpdCutoff, kDt, kDpdSeed},
        std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kCatalogueSteps});

    cpu::Frame materialized_frame = make_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_lj_frame();
    cpu::md::MD sim;
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_evaluator(
        cpu::PairMorse{kMorseD, kMorseAlpha, kMorseR0, kMorseCutoff});
    // The parallel-vector mirror rebuilt into the coefficient-struct vector
    // the C++ constructor takes — the one place the wire layout and the
    // engine's `BornTypeCoeff` have to agree field for field.
    // The non-default flags make the energy depend on both reaching the
    // materialized component.
    sim.set_evaluator(cpu::PairBorn{
        std::vector<cpu::BornTypeCoeff>{{kBornType, kBornType, kBornA, kBornRho,
                                         kBornSigma, kBornC, kBornD}},
        kBornCutoff}
                          .set_energy_shift(false)
                          .set_tail_correction(true));
    sim.set_evaluator(
        cpu::PairDpd{kDpdA, kDpdGamma, kTinit, kDpdCutoff, kDt, kDpdSeed});
    sim.build();
    sim.run(direct_frame, kCatalogueSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero energy — the equivalence check would "
           "be vacuous";
    ASSERT_NE(direct_frame.span(ATV::kAtom_x)[0], 8.0)
        << "no atom moved — the equivalence check would compare two "
           "untouched frames";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

/// @brief Four atoms carrying one bond, one dihedral and one improper.
///
/// `make_bonded_lj_frame` above carries a BOND only, so the three bonded
/// styles of this slice have no topology to walk there. This is the
/// orthogonal-bond geometry the bonded unit tests use (φ = χ = π/2 exactly):
/// r₀=(0,0,0), r₁=(1,0,0), r₂=(1,1,0), r₃=(1,1,1), scaled by nothing —
/// literals only, so two constructions are bitwise identical. Default tags
/// are the identity (`kColIdentityTail`), which is what lets `add_*` resolve
/// 0/1/2/3 after the tag index is rebuilt.
cpu::Frame make_torsion_frame() {
    constexpr int n = 4;
    cpu::Frame frame(n);
    const double px[n] = {0.0, 1.0, 1.0, 1.0};
    const double py[n] = {0.0, 0.0, 1.0, 1.0};
    const double pz[n] = {0.0, 0.0, 0.0, 1.0};
    for (int i = 0; i < n; ++i) {
        frame.span(ATV::kAtom_x)[i] = 10.0 + px[i];
        frame.span(ATV::kAtom_y)[i] = 10.0 + py[i];
        frame.span(ATV::kAtom_z)[i] = 10.0 + pz[i];
        frame.span(ATV::kAtom_mass)[i] = 12.0;
        frame.span(ATV::kAtom_type)[i] = 0;
    }
    frame.box = ATV::cpu::Box::cubic(40.0);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_bond(/*ti=*/0, /*tj=*/1, /*type=*/0);
    frame.add_bond(1, 2, 0);
    frame.add_bond(2, 3, 0);
    frame.add_dihedral(/*ti=*/0, /*tj=*/1, /*tk=*/2, /*tl=*/3, /*type=*/0);
    frame.add_improper(/*ti=*/0, /*tj=*/1, /*tk=*/2, /*tl=*/3, /*type=*/0);
    frame.build_special_list();
    return frame;
}

// FENE −½KR₀²ln(1 − (r/R₀)²) [K in eV/Å², R₀ in Å]. R₀ = 2.0 Å against a
// 1.0 Å bond leaves plenty of headroom: `BondFene` THROWS at r ≥ R₀, and
// three steps of this pull shorten the bond by ~0.02 Å.
constexpr double kFeneK = 5.0;
constexpr double kFeneR0 = 2.0;
// CHARMM K(1 + cos(nφ − δ)) [K in eV, n dimensionless ≥ 1, δ in rad]. n = 2
// with a non-zero phase: n is the integer vector the wire mirror has to
// carry as integers, and δ ≠ 0 is what makes a dropped phase visible.
constexpr double kCharmmK = 0.3;
constexpr int kCharmmN = 2;
constexpr double kCharmmDelta = 0.5;
// Harmonic improper K(χ − χ₀)² [K in eV/rad², χ₀ in rad]. χ₀ = 0 against the
// fixture's χ = π/2 gives a live restoring torque from step one.
constexpr double kImproperK = 0.5;
constexpr double kImproperChi0 = 0.0;

TEST(TaskMaterializer, RunMatchesHandBuiltMdForFeneCharmmImproper) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{
        BondFeneParams{/*K=*/{kFeneK}, /*R0=*/{kFeneR0}}, std::nullopt});
    entries.push_back(
        MDComponentEntry{DihedralCharmmParams{/*K=*/{kCharmmK},
                                              /*n=*/{kCharmmN},
                                              /*delta=*/{kCharmmDelta},
                                              {0.5},
                                              {{0, 0, 0.2, 1}}},
                         std::nullopt});
    entries.push_back(MDComponentEntry{
        ImproperHarmonicParams{/*K=*/{kImproperK}, /*chi0=*/{kImproperChi0}},
        std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kCatalogueSteps});

    cpu::Frame materialized_frame = make_torsion_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_torsion_frame();
    cpu::md::MD sim;
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_evaluator(cpu::BondFene{{kFeneK}, {kFeneR0}});
    sim.set_evaluator(cpu::DihedralCharmm{
        {kCharmmK}, {kCharmmN}, {kCharmmDelta}, {0.5}, {{0, 0, 0.2, 1}}});
    sim.set_evaluator(cpu::ImproperHarmonic{{kImproperK}, {kImproperChi0}});
    sim.build();
    sim.run(direct_frame, kCatalogueSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero bonded energy — the topology never "
           "resolved and the equivalence check would be vacuous";
    ASSERT_NE(direct_frame.span(ATV::kAtom_x)[0], 10.0)
        << "no atom moved — the equivalence check would compare two "
           "untouched frames";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

/// @brief The torsion fixture plus a 90° angle 0-1-2 and ±charges.
cpu::Frame make_charged_angle_frame() {
    cpu::Frame frame = make_torsion_frame();
    frame.add_angle(/*ti=*/0, /*tj=*/1, /*tk=*/2, /*type=*/0);
    const double q[4] = {0.5, -0.25, 0.75, -1.0};
    for (int i = 0; i < 4; ++i)
        frame.span(ATV::kAtom_charge)[i] = q[i];
    return frame;
}

TEST(TaskMaterializer, RunMatchesHandBuiltMdForAngleCosineAndEfield) {
    // K(1 + cos θ) [K in eV] and a uniform field [V/Å] on the charges.
    constexpr double kCosK = 0.4;
    constexpr double kEx = 0.02, kEy = -0.01, kEz = 0.03;
    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{AngleCosineParams{/*K=*/{kCosK}}, std::nullopt});
    entries.push_back(
        MDComponentEntry{FixEfieldParams{kEx, kEy, kEz}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kCatalogueSteps});

    cpu::Frame materialized_frame = make_charged_angle_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_charged_angle_frame();
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_evaluator(cpu::AngleCosine{{kCosK}});
    sim.set_evaluator(cpu::md::FixEfield{kEx, kEy, kEz});
    sim.build();
    sim.run(direct_frame, kCatalogueSteps);

    ASSERT_NE(direct_frame.span(ATV::kAtom_x)[0], 10.0)
        << "no atom moved — the equivalence check would compare two "
           "untouched frames";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

// ── (b″) Recorder through the categorical recorder slot ─────────────────

#ifdef ATV_HAS_IO
/// @brief Per-frame atom lines of an XYZ trajectory ("symbol x y z" each).
///
/// The comment line is deliberately dropped: it carries typed meta rendered
/// from a molpy hash map, so its field ORDER is not reproducible between two
/// runs even when the physics is bit-identical. The count line and the atom
/// lines are.
std::vector<std::vector<std::string>>
read_xyz_atom_lines(const std::string& path) {
    std::ifstream is(path);
    if (!is)
        throw std::runtime_error("read_xyz_atom_lines: cannot open " + path);
    std::vector<std::vector<std::string>> frames;
    std::string line;
    while (std::getline(is, line)) {
        int n = 0;
        std::istringstream head(line);
        if (!(head >> n))
            throw std::runtime_error("read_xyz_atom_lines: bad count line: '"
                                     + line + "'");
        if (!std::getline(is, line)) // comment line
            throw std::runtime_error("read_xyz_atom_lines: truncated frame");
        auto& atoms = frames.emplace_back();
        atoms.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (!std::getline(is, line))
                throw std::runtime_error(
                    "read_xyz_atom_lines: truncated at atom "
                    + std::to_string(i));
            atoms.push_back(line);
        }
    }
    return frames;
}

// An XyzRecorder entry rides the categorical (`std::nullopt`) recorder slot —
// `set_record`, which binds it at md::Phase::end_of_step. The recorder is
// FrameImmutable, so the two runs' PHYSICS must stay bit-identical (that is
// the fidelity claim), and their two trajectory FILES must agree frame for
// frame and atom line for atom line: same cadence, same geometry, one file
// per path.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForXyzRecorder) {
    const auto path_a =
        (std::filesystem::temp_directory_path() / "atv_task_xyz_spec.xyz")
            .string();
    const auto path_b =
        (std::filesystem::temp_directory_path() / "atv_task_xyz_direct.xyz")
            .string();
    std::error_code ec;
    std::filesystem::remove(path_a, ec);
    std::filesystem::remove(path_b, ec);

    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{XyzRecorderParams{path_a, 2}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_lj_frame();
    cpu::md::MD sim;
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_record(cpu::XyzRecorder{path_b, 2});
    sim.build();
    sim.run(direct_frame, kNSteps);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero LJ energy — the equivalence check would "
           "be vacuous";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);

    ASSERT_TRUE(std::filesystem::exists(path_a));
    ASSERT_TRUE(std::filesystem::exists(path_b));
    const auto frames_a = read_xyz_atom_lines(path_a);
    const auto frames_b = read_xyz_atom_lines(path_b);
    // kNSteps = 5 at freq 2 → the initial state and the ends of steps 2, 4
    // (LAMMPS dump convention: completed steps 0, 2, 4).
    EXPECT_EQ(frames_a.size(), 3u);
    ASSERT_EQ(frames_a.size(), frames_b.size());
    for (std::size_t f = 0; f < frames_a.size(); ++f) {
        SCOPED_TRACE("frame " + std::to_string(f));
        EXPECT_EQ(frames_a[f], frames_b[f]);
    }

    std::filesystem::remove(path_a, ec);
    std::filesystem::remove(path_b, ec);
}
#else
// Gating contract (py-recorder-xyz ac-001): the params struct and the wire ID
// are unconditional, so an IO-less build still DECODES a payload naming the
// recorder — and must then refuse it loudly at materialize time rather than
// running a trajectory-less MD. Same shape as `throw_kspace_not_built`.
TEST(TaskMaterializer, ConstructorRejectsXyzRecorderWithoutIo) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{XyzRecorderParams{"traj.xyz", 2}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    try {
        TaskMaterializer mat(spec);
        cpu::Frame frame = make_lj_frame();
        mat.run(frame);
        FAIL() << "an XyzRecorder payload was accepted in an IO-less build";
    } catch (const std::runtime_error& err) {
        EXPECT_NE(std::string(err.what()).find("ATV_BUILD_IO"),
                  std::string::npos)
            << err.what();
    }
}
#endif // ATV_HAS_IO

// The `*.mrec` recorder rides the same categorical recorder slot. With the
// molpy streaming writer the materialized plan records the same frames a
// hand-built `cpu::MrecRecorder` does, and the physics stays bit-identical;
// without it the payload decodes but is refused where it would be built.
#ifdef ATV_HAS_IO
TEST(TaskMaterializer, RunMatchesHandBuiltMdForMrecRecorder) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto path_a = (dir / "atv_task_mrec_spec.mrec").string();
    const auto path_b = (dir / "atv_task_mrec_direct.mrec").string();
    std::error_code ec;
    std::filesystem::remove_all(path_a, ec);
    std::filesystem::remove_all(path_b, ec);

    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{MrecRecorderParams{path_a, 2, 0, false},
                                       std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});

    cpu::Frame materialized_frame = make_lj_frame();
    {
        TaskMaterializer mat(spec);
        mat.run(materialized_frame);
    } // teardown commits the store

    cpu::Frame direct_frame = make_lj_frame();
    {
        cpu::md::MD sim;
        sim.on(ATV::md::Phase::force)
            .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
        sim.on(ATV::md::Phase::force)
            .add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
        sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
        sim.set_integrator(cpu::md::VelocityVerlet{kDt});
        sim.set_record(cpu::MrecRecorder{path_b, 2, 0, false});
        sim.build();
        sim.run(direct_frame, kNSteps);
    }
    expect_frames_bitwise_equal(materialized_frame, direct_frame);

    // kNSteps = 5 → steps 0, 2, 4 in both stores, identical columns.
    for (std::uint64_t f = 0; f < 3; ++f) {
        SCOPED_TRACE("frame " + std::to_string(f));
        auto a = molrs::read_mrec_trajectory_frame(
            {path_a.data(), path_a.size()}, f);
        auto b = molrs::read_mrec_trajectory_frame(
            {path_b.data(), path_b.size()}, f);
        for (const char* col : {"x", "y", "z", "vx", "vy", "vz"}) {
            auto va = molrs::frame_column_f64(*a, "atoms", col);
            auto vb = molrs::frame_column_f64(*b, "atoms", col);
            ASSERT_EQ(va.size(), 10u) << col;
            EXPECT_EQ(std::vector<double>(va.begin(), va.end()),
                      std::vector<double>(vb.begin(), vb.end()))
                << col;
        }
    }
    EXPECT_THROW(
        molrs::read_mrec_trajectory_frame({path_a.data(), path_a.size()}, 3),
        std::exception);

    std::filesystem::remove_all(path_a, ec);
    std::filesystem::remove_all(path_b, ec);
}

TEST(TaskMaterializer, ConstructorRejectsZeroCaptureBufferBytes) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps,
                               /*capture_buffer_bytes=*/0});
    try {
        TaskMaterializer mat(spec);
        FAIL() << "capture_buffer_bytes 0 was accepted";
    } catch (const std::invalid_argument& err) {
        EXPECT_NE(std::string(err.what()).find("capture_buffer_bytes"),
                  std::string::npos)
            << err.what();
    }
}
#else
TEST(TaskMaterializer, ConstructorRejectsMrecRecorderWithoutIo) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{
        MrecRecorderParams{"traj.mrec", 1, 0, false}, std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), kNSteps});
    try {
        TaskMaterializer mat(spec);
        cpu::Frame frame = make_lj_frame();
        mat.run(frame);
        FAIL() << "an MrecRecorder payload was accepted without the writer";
    } catch (const std::runtime_error& err) {
        EXPECT_NE(std::string(err.what()).find("ATV_BUILD_IO"),
                  std::string::npos)
            << err.what();
    }
}
#endif // ATV_HAS_IO

#ifdef ATV_HAS_SEMIEMPIRICAL
// ── (c) SinglePoint AM1 equivalence on H2 ───────────────────────────────

/// @brief Fixed-geometry H2 (0.74 Å, 20 Å box) — the ms-scale AM1 fixture
///        this file owns; tests/mpi/communication/test_domain_serial_on_replica.cpp mirrors it
///        literal for literal so every rank builds a bitwise-identical
///        replica. Literals only, so two constructions here are identical too.
cpu::Frame make_h2_frame() {
    cpu::Frame frame(2);
    frame.span(ATV::kAtom_atomic_number)[0] = 1; // Z = 1 (hydrogen)
    frame.span(ATV::kAtom_atomic_number)[1] = 1;
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = 0.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.74;
    frame.box = ATV::cpu::Box::cubic(20.0);
    return frame;
}

TEST(TaskMaterializer, RunMatchesHandBuiltEvaluateForAm1SinglePoint) {
    // AM1Params mirroring the NDDOConfig defaults, spelled out so
    // the two pipelines demonstrably share one configuration.
    AM1Params params{};
    params.charge = 0;
    params.multiplicity = 1;
    params.max_iter = 200;
    params.density_tol = 1.0e-8;
    params.energy_tol = 1.0e-10;
    const TaskSpec spec(SinglePointTask{params});

    cpu::Frame materialized_frame = make_h2_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    // Directly-built single point: Evaluate + AM1 (same args as
    // AM1Params / constructor — no intermediate Config bag).
    cpu::Frame direct_frame = make_h2_frame();
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(ATV::evaluate::Phase::evaluate)
        .add(cpu::semiempirical::AM1{0, 1, 200, 1.0e-8, 1.0e-10});
    eval.build();
    eval.run(direct_frame);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "AM1 H2 single point produced zero energy — the equivalence "
           "check would be vacuous";
    EXPECT_EQ(materialized_frame.meta.get(ATV::kEnergy),
              direct_frame.meta.get(ATV::kEnergy));
    ASSERT_EQ(materialized_frame.nlocal(), direct_frame.nlocal());
    for (int i = 0; i < direct_frame.nlocal(); ++i) {
        SCOPED_TRACE("atom " + std::to_string(i));
        EXPECT_EQ(materialized_frame.span(ATV::kAtom_charge)[i],
                  direct_frame.span(ATV::kAtom_charge)[i]);
    }
}

// ── (c′) MD with an AM1 force source — semiempirical BOMD ───────────────

/// @brief `make_h2_frame()` with hydrogen masses on the mass column.
///
/// The single-point fixture leaves `mass` at its zero default — AM1 never
/// reads it. Dynamics does: VelocityVerlet divides the force by the mass, so
/// a massless frame integrates to non-finite positions and the bitwise claim
/// below would be a comparison of NaNs. Derived from the shared fixture (the
/// `make_charged_lj_frame` pattern) rather than by editing it, so the
/// single-point fixture and its tests/mpi mirror stay untouched.
cpu::Frame make_h2_bomd_frame() {
    cpu::Frame frame = make_h2_frame();
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(ATV::kAtom_mass)[i] = 1.008; // [amu]
    return frame;
}

// AM1 as an MD force source (py-am1-forces ac-002): the same
// `AM1Params` payload that drives a SinglePoint task is legal in an
// MDTask, where it rides the categorical (`std::nullopt`) evaluator slot —
// `set_evaluator`, which binds at md::Phase::force order 0, the same slot
// `on(force).add(evaluator)` fills in
// regressions/semiempirical/am1_water_bomd. Three steps: each one is a full
// AM1 SCF solve, and the fidelity claim needs no more than one force
// re-evaluation to catch a materializer arm that drops the gradient flag or
// swaps a tolerance.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForAm1) {
    constexpr double kBomdDt = 0.25;      // [fs] conservative for bare H–H
    constexpr int kBomdSteps = 3;         // AM1 SCF per step — keep it short
    constexpr double kBomdT = 10.0;       // [K] gentle KE, SCF-stable
    constexpr unsigned kBomdSeed = 7u;    // matches the BOMD regression
    constexpr int kBomdMaxIter = 300;     // tighter SCF than the AM1 defaults
    constexpr double kBomdDensTol = 1e-7; // so a dropped tolerance shows up
    constexpr double kBomdEnergyTol = 1e-9;

    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kBomdDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kBomdT, kBomdSeed}, std::nullopt});
    entries.push_back(MDComponentEntry{
        AM1Params{0, 1, kBomdMaxIter, kBomdDensTol, kBomdEnergyTol},
        std::nullopt});
    auto task = MDTask{std::move(entries), kBomdSteps};
    task.units = units::Style::real;
    const TaskSpec spec(std::move(task));

    cpu::Frame materialized_frame = make_h2_bomd_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    // Hand-built twin, registered in the spec's entry order: the method is
    // mounted directly and computes forces because the MD force phase asks.
    cpu::Frame direct_frame = make_h2_bomd_frame();
    cpu::md::MD sim;
    sim.set_units("real");
    sim.set_integrator(cpu::md::VelocityVerlet{kBomdDt});
    sim.set_observer(cpu::md::InitVelocity{kBomdT, kBomdSeed});
    sim.set_evaluator(cpu::semiempirical::AM1{0, 1, kBomdMaxIter, kBomdDensTol,
                                              kBomdEnergyTol});
    sim.build();
    sim.run(direct_frame, kBomdSteps);

    const double direct_energy = direct_frame.meta.get(ATV::kEnergy);
    ASSERT_NE(direct_energy, 0.0)
        << "AM1 H2 BOMD produced zero energy — the equivalence check would "
           "be vacuous";
    ASSERT_TRUE(std::isfinite(direct_energy))
        << "AM1 H2 BOMD produced a non-finite energy (" << direct_energy
        << ") — bitwise equality of two NaNs would be meaningless";
    // The run actually integrated: the bond length left its fixture value.
    ASSERT_NE(direct_frame.span(ATV::kAtom_z)[1], 0.74);
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

#else
// Gating contract, same shape as the PW one below: `AM1Params` and
// `SinglePointTask` decode on an SE-less build and must be refused at
// materialize time, on every AM1 home.
TEST(TaskMaterializer, ConstructorRejectsAm1WithoutSemiempirical) {
    auto expect_refused = [](const TaskSpec& spec, const char* what) {
        try {
            TaskMaterializer mat(spec);
            FAIL() << what << " was accepted in an SE-less build";
        } catch (const std::runtime_error& err) {
            EXPECT_NE(std::string(err.what()).find("ATV_BUILD_SEMIEMPIRICAL"),
                      std::string::npos)
                << err.what();
        }
    };
    expect_refused(TaskSpec(SinglePointTask{AM1Params{}}),
                   "a SinglePoint task");

    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{AM1Params{}, std::nullopt});
    expect_refused(TaskSpec(MDTask{std::move(entries), 1}), "an AM1 MD entry");
}
#endif // ATV_HAS_SEMIEMPIRICAL

// ── (c″) MD with a plane-wave force source — PW BOMD ────────────────────

#ifdef ATV_HAS_PW
/// @brief Two silicon atoms in a 4.5 Å cubic cell — the diamond two-atom
///        basis (0,0,0) and (a/4,a/4,a/4), masses on the mass column.
///
/// Same shape as `make_h2_bomd_frame`: literals only, so two constructions
/// are bitwise identical, and the mass column is filled because dynamics
/// divides the force by it. Silicon rather than hydrogen because the
/// in-tree analytic GTH parameterization used below is `GTH-PBE-q4`, i.e.
/// four valence electrons per atom: two atoms give eight, an even count,
/// which is what the restricted (`spin_polarized = false`) plane-wave force
/// path requires — the single-H BOMD regression has to go collinear doublet
/// for exactly that reason.
///
/// The cell is 4.5 Å, not silicon's 5.43 Å: plane-wave cost scales with the
/// cell volume through the density FFT grid, and this fixture is sized for
/// the millisecond budget of `tests/`, not for silicon physics (measured:
/// ~87 ms per BOMD step here, ~440 ms at 5.43 Å). Nothing downstream reads
/// the number as a lattice constant — the claim under test is that two
/// pipelines agree bit for bit.
cpu::Frame make_si2_bomd_frame() {
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(ATV::kAtom_atomic_number)[i] = 14; // Z = 14 (silicon)
        frame.span(ATV::kAtom_mass)[i] = 28.0855;     // [amu]
    }
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = 1.125; // a/4 [Å]
    frame.span(ATV::kAtom_y)[1] = 1.125;
    frame.span(ATV::kAtom_z)[1] = 1.125;
    frame.box = ATV::cpu::Box::cubic(4.5); // [Å]
    return frame;
}

// PW as an MD force source (py-pw-forces): the `PWParams` payload
// rides the categorical (`std::nullopt`) evaluator slot — `set_evaluator`,
// which binds at md::Phase::force order 0, the same slot
// `on(force).add(PW{…})` fills in
// regressions/pw/pw-bomd-h. Two steps, each one a full plane-wave SCF plus
// analytic forces.
//
// The SCF settings are deliberately CHEAP, not converged: 2 Ry is an order
// of magnitude below a production silicon cutoff, `k_mesh = 1` is Γ-only,
// and `max_iter = 2` stops the loop long before `tol` is met. That is sound
// here because the claim under test is FIDELITY — the materialized driver
// must reproduce the hand-built one bit for bit — and two pipelines running
// the same unconverged SCF must still agree exactly. Converging it would
// buy nothing and cost seconds per step, which `tests/` does not have.
TEST(TaskMaterializer, RunMatchesHandBuiltMdForPw) {
    constexpr double kPwDt = 0.5;      // [fs]
    constexpr int kPwSteps = 2;        // PW SCF per step — keep it short
    constexpr double kPwT = 10.0;      // [K] gentle KE
    constexpr unsigned kPwSeed = 7u;   // matches the BOMD regression
    constexpr double kPwEcut = 2.0;    // [Ry] cheap on purpose (see above)
    constexpr int kPwKMesh = 1;        // Γ only
    constexpr double kPwTol = 1e-4;    // never reached at max_iter = 2
    constexpr int kPwMaxIter = 2;      // cost cap, not a convergence claim
    constexpr double kPwMixBeta = 0.7; // cpu::pw::PW default
    constexpr int kPwPulayDepth = 5;   // cpu::pw::PW default
    constexpr double kPwDegauss = 0.02;
    constexpr int kPwMpOrder = 1;
    constexpr int kPwExtraBands = 4;

    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kPwDt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{InitVelocityParams{kPwT, kPwSeed}, std::nullopt});
    // `xc = 0` is LSDA, NOT the `XCType::PBE` default: the wire carries the
    // functional as an i32, so a materializer arm that forgot the cast (or
    // ignored the field) would silently run PBE and the twin below — which
    // names the enumerator — would disagree. It is also the cheaper
    // functional, no gradient corrections.
    entries.push_back(MDComponentEntry{
        PWParams{/*potentials=*/{{14, PWPotentialFormat::gth, "GTH-PBE-q4"}},
                 /*ecut_ry=*/kPwEcut,
                 /*k_mesh=*/kPwKMesh,
                 /*tol=*/kPwTol,
                 /*max_iter=*/kPwMaxIter,
                 /*mix_beta=*/kPwMixBeta,
                 /*pulay_depth=*/kPwPulayDepth,
                 /*xc=*/0,
                 /*spin_polarized=*/false,
                 /*multiplicity=*/1,
                 /*smearing=*/0,
                 /*degauss=*/kPwDegauss,
                 /*mp_order=*/kPwMpOrder,
                 /*extra_bands=*/kPwExtraBands},
        std::nullopt});
    auto task = MDTask{std::move(entries), kPwSteps};
    task.units = units::Style::real;
    const TaskSpec spec(std::move(task));

    cpu::Frame materialized_frame = make_si2_bomd_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    // Hand-built twin, registered in the spec's entry order. Every one of
    // the fifteen fields is spelled in the params' declaration order — the
    // order the codec writes and the materializer replays — the identity
    // fields (pseudopotential, ecut, k-mesh, xc) through the constructor and
    // the knobs by assignment, so a dropped or swapped field shows up as a
    // bitwise mismatch rather than as a silent default. The method is
    // mounted directly; the MD force phase requests its forces.
    cpu::Frame direct_frame = make_si2_bomd_frame();
    cpu::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(
                       molrs::Element::Si, "GTH-PBE-q4")},
                   kPwEcut,
                   kPwKMesh,
                   cpu::xc::XCType::LSDA};
    pw.tol = kPwTol;
    pw.max_iter = kPwMaxIter;
    pw.mix_beta = kPwMixBeta;
    pw.pulay_depth = kPwPulayDepth;
    pw.spin_polarized = false;
    pw.multiplicity = 1;
    pw.smearing = ATV::electronic::Smearing::none;
    pw.degauss = kPwDegauss;
    pw.mp_order = kPwMpOrder;
    pw.extra_bands = kPwExtraBands;

    cpu::md::MD sim;
    sim.set_units("real");
    sim.set_integrator(cpu::md::VelocityVerlet{kPwDt});
    sim.set_observer(cpu::md::InitVelocity{kPwT, kPwSeed});
    // `PW` is move-only (it owns FFTW plans and SCF workspaces), so the
    // solver moves into the evaluator and the evaluator prvalue moves into
    // the owning setter — no named local to copy from.
    sim.set_evaluator(std::move(pw));
    sim.build();
    sim.run(direct_frame, kPwSteps);

    const double direct_energy = direct_frame.meta.get(ATV::kEnergy);
    ASSERT_NE(direct_energy, 0.0)
        << "PW Si2 BOMD produced zero energy — the equivalence check would "
           "be vacuous";
    ASSERT_TRUE(std::isfinite(direct_energy))
        << "PW Si2 BOMD produced a non-finite energy (" << direct_energy
        << ") — bitwise equality of two NaNs would be meaningless";
    // The run actually integrated: atom 1 left its fixture coordinate.
    ASSERT_NE(direct_frame.span(ATV::kAtom_z)[1], 1.125);
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}
#else
// Gating contract (py-pw-forces): the params struct and the wire ID are
// unconditional, so a build without the plane-wave solver still DECODES a
// payload naming PW — and must then refuse it loudly at materialize time
// rather than running an MD with no force source. Same shape as
// `throw_kspace_not_built` / `throw_io_not_built`.
TEST(TaskMaterializer, ConstructorRejectsPwWithoutPw) {
    std::vector<MDComponentEntry> entries;
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{
        PWParams{/*potentials=*/{{14, PWPotentialFormat::gth, "GTH-PBE-q4"}}},
        std::nullopt});
    const TaskSpec spec(MDTask{std::move(entries), 1});

    try {
        TaskMaterializer mat(spec);
        cpu::Frame frame = make_lj_frame();
        mat.run(frame);
        FAIL() << "a PW payload was accepted in a PW-less build";
    } catch (const std::runtime_error& err) {
        EXPECT_NE(std::string(err.what()).find("ATV_BUILD_PW"),
                  std::string::npos)
            << err.what();
    }
}
#endif // ATV_HAS_PW

// ── (d) Minimize plan equivalence ───────────────────────────────────────

TEST(TaskMaterializer, PlanMatchesHandBuiltMinimizeForLbfgs) {
    const ForceConvergedParams convergence{0.02, 0.01, 0.003, 0.002, 2e-6};
    std::vector<MinimizeComponentEntry> entries;
    entries.push_back(MinimizeComponentEntry{
        NeighborListParams{kCutoff, kSkin},
        MinimizeBinding{ATV::minimizer::Phase::force, -10}});
    entries.push_back(MinimizeComponentEntry{
        PairLJCutParams{kEps, kSigma, kCutoff},
        MinimizeBinding{ATV::minimizer::Phase::force, 0}});
    entries.push_back(
        MinimizeComponentEntry{LBFGSParams{7, 0.02, 12}, std::nullopt});
    const TaskSpec spec(MinimizeTask{std::move(entries), 11, convergence});

    TaskMaterializer materialized(spec);

    cpu::minimizer::Minimize direct;
    direct.add_criterion(cpu::ForceConverged{
        convergence.ftol, convergence.rms_ftol, convergence.max_dtol,
        convergence.rms_dtol, convergence.etol});
    direct.on(ATV::minimizer::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10)
        .add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    // An unbound (`std::nullopt`) optimizer entry is materialized through the
    // categorical setter, so the hand-built mirror uses it too.
    direct.set_optimizer(cpu::minimizer::LBFGS{7, 0.02, 12});
    direct.build();

    EXPECT_EQ(plan_signature(materialized.plan()),
              plan_signature(direct.plan()));
}

// ── (e) Minimize run equivalence: CG, FIRE and isotropic cell relax ─────
//
// `PlanMatchesHandBuiltMinimizeForLbfgs` above compares PLANS, which
// catches a wrong slot but not a wrong constructor argument: two optimizers
// built from different numbers produce the identical plan signature. These
// three RUN the loop, so a dropped or swapped parameter lands as a different
// geometry (or a different cell) and the bitwise claim fails.

/// @brief Ten-atom LJ cluster compressed to 3.2 Å spacing.
///
/// The MD fixture sits at 3.8 Å ≈ r_min = 2^(1/6)σ = 3.816 Å, i.e. already
/// at the minimum: an optimizer started there has nothing to do, converges
/// on its first metrics publication and the "two pipelines agree" claim
/// becomes a comparison of two untouched frames. 3.2 Å is inside the
/// repulsive wall (|F| ≈ 0.2 eV/Å per atom), so five iterations demonstrably
/// move it. Literals only, so two constructions are bitwise identical.
cpu::Frame make_compressed_lj_frame() {
    constexpr int n = 10;
    constexpr double spacing = 3.2; // [Å]
    cpu::Frame frame(n);
    for (int i = 0; i < n; ++i) {
        const int col = i % 5;
        const int row = i / 5;
        frame.span(ATV::kAtom_x)[i] = 8.0 + spacing * static_cast<double>(col);
        frame.span(ATV::kAtom_y)[i] = 10.0 + spacing * static_cast<double>(row);
        frame.span(ATV::kAtom_z)[i] = 15.0;
        frame.span(ATV::kAtom_mass)[i] = 39.948;
        frame.span(ATV::kAtom_type)[i] = 0;
        frame.span(ATV::kAtom_tag)[i] = i + 1;
    }
    frame.box = ATV::cpu::Box::cubic(30.0);
    return frame;
}

// Tolerances an order of magnitude below the `ForceConverged` defaults: the
// claim under test is that both pipelines take the SAME five steps, so
// neither may stop early. Same numbers on the spec and on the twin.
constexpr double kMinFtol = 1e-4;    // [eV/Å]
constexpr double kMinRmsFtol = 5e-5; // [eV/Å]
constexpr double kMinMaxDtol = 1e-4; // [Å]
constexpr double kMinRmsDtol = 5e-5; // [Å]
constexpr double kMinEtol = 1e-9;    // [eV]
constexpr int kMinIters = 5;
constexpr double kCgAlpha0 = 0.05; // [Å²/eV], non-default (CG default 0.01)

TEST(TaskMaterializer, RunMatchesHandBuiltMinimizeForCg) {
    const ForceConvergedParams convergence{kMinFtol, kMinRmsFtol, kMinMaxDtol,
                                           kMinRmsDtol, kMinEtol};
    std::vector<MinimizeComponentEntry> entries;
    entries.push_back(MinimizeComponentEntry{
        NeighborListParams{kCutoff, kSkin},
        MinimizeBinding{ATV::minimizer::Phase::force, -10}});
    entries.push_back(MinimizeComponentEntry{
        PairLJCutParams{kEps, kSigma, kCutoff},
        MinimizeBinding{ATV::minimizer::Phase::force, 0}});
    // Categorical (`std::nullopt`) optimizer entry → `set_optimizer`, which
    // is where CG's own `default_bindings()` (search_direction, line_search,
    // convergence_check) take effect — three slots, one of which LBFGS
    // shares and none of which the plan test can tell apart by argument.
    entries.push_back(
        MinimizeComponentEntry{CGParams{kCgAlpha0}, std::nullopt});
    const TaskSpec spec(
        MinimizeTask{std::move(entries), kMinIters, convergence});

    cpu::Frame materialized_frame = make_compressed_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    // Hand-built twin: criterion first, then the entries in spec order —
    // the materializer's own sequence.
    cpu::Frame direct_frame = make_compressed_lj_frame();
    cpu::minimizer::Minimize direct;
    direct.add_criterion(cpu::ForceConverged{kMinFtol, kMinRmsFtol, kMinMaxDtol,
                                             kMinRmsDtol, kMinEtol});
    direct.on(ATV::minimizer::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10)
        .add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    direct.set_optimizer(cpu::minimizer::CG{kCgAlpha0});
    direct.build();
    direct.run(direct_frame, kMinIters);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero LJ energy — the equivalence check would "
           "be vacuous";
    // The optimizer actually stepped: atom 1 left its fixture coordinate.
    ASSERT_NE(direct_frame.span(ATV::kAtom_x)[1], 8.0 + 3.2)
        << "CG converged before moving anything — the equivalence check "
           "would compare two untouched frames";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

TEST(TaskMaterializer, RunMatchesHandBuiltMinimizeForFire) {
    // The LJ-tuned FIRE 1.0 knobs of regressions/minimizer/geometry:
    // ASE's dt0 = 0.1 assumes O(1) forces, and an LJ residual is ≪ 1 eV/Å,
    // so the pseudo-timestep and its ceiling are raised. Both are live
    // within five iterations (dt grows after n_min accelerating steps), and
    // alpha0 mixes the velocity on the very first one — a materializer arm
    // that dropped any of the three shows up as a different geometry here.
    // Field-EXACTNESS across the wire is the codec test's job
    // (`make_minimize_spec` spells all eight non-default).
    constexpr double kFireDt0 = 1.0;     // [fs]
    constexpr double kFireDtMax = 20.0;  // [fs]
    constexpr int kFireNMin = 5;         // Bitzek N_min
    constexpr double kFireFInc = 1.1;    // Δt growth
    constexpr double kFireFDec = 0.5;    // Δt shrink
    constexpr double kFireAlpha0 = 0.1;  // α_start
    constexpr double kFireFAlpha = 0.99; // α decay
    constexpr double kFireMaxStep = 0.2; // [Å]

    const ForceConvergedParams convergence{kMinFtol, kMinRmsFtol, kMinMaxDtol,
                                           kMinRmsDtol, kMinEtol};
    std::vector<MinimizeComponentEntry> entries;
    entries.push_back(MinimizeComponentEntry{
        NeighborListParams{kCutoff, kSkin},
        MinimizeBinding{ATV::minimizer::Phase::force, -10}});
    entries.push_back(MinimizeComponentEntry{
        PairLJCutParams{kEps, kSigma, kCutoff},
        MinimizeBinding{ATV::minimizer::Phase::force, 0}});
    entries.push_back(MinimizeComponentEntry{
        FIREParams{kFireDt0, kFireDtMax, kFireNMin, kFireFInc, kFireFDec,
                   kFireAlpha0, kFireFAlpha, kFireMaxStep},
        std::nullopt});
    const TaskSpec spec(
        MinimizeTask{std::move(entries), kMinIters, convergence});

    cpu::Frame materialized_frame = make_compressed_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    // FIRE has no constructor arguments — the knobs are public members with
    // ASE-aligned defaults, so the twin assigns them in DECLARATION order,
    // which is the order the params mirror and the codec use.
    cpu::Frame direct_frame = make_compressed_lj_frame();
    cpu::minimizer::FIRE fire;
    fire.dt0 = kFireDt0;
    fire.dt_max = kFireDtMax;
    fire.n_min = kFireNMin;
    fire.f_inc = kFireFInc;
    fire.f_dec = kFireFDec;
    fire.alpha0 = kFireAlpha0;
    fire.f_alpha = kFireFAlpha;
    fire.max_step = kFireMaxStep;

    cpu::minimizer::Minimize direct;
    direct.add_criterion(cpu::ForceConverged{kMinFtol, kMinRmsFtol, kMinMaxDtol,
                                             kMinRmsDtol, kMinEtol});
    direct.on(ATV::minimizer::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10)
        .add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    direct.set_optimizer(std::move(fire));
    direct.build();
    direct.run(direct_frame, kMinIters);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero LJ energy — the equivalence check would "
           "be vacuous";
    ASSERT_NE(direct_frame.span(ATV::kAtom_x)[1], 8.0 + 3.2)
        << "FIRE converged before moving anything — the equivalence check "
           "would compare two untouched frames";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
}

/// @brief Two LJ atoms 3.0 Å apart in a 6 Å cubic cell — the fixture of
///        regressions/minimizer/cell-relax, scaled to a unit-test
///        iteration budget.
///
/// Compressed on both counts: the pair sits inside r_min AND the cell is
/// small enough that the virial pressure is far from zero, so an isotropic
/// relaxer has a real scale step to take on every one of the four
/// iterations below. `PairLJCut` computes the virial by default, which is
/// what puts `kStress` on the Frame for the relaxer and for
/// `PressureConverged` to read — no wire knob is involved.
cpu::Frame make_compressed_cell_frame() {
    cpu::Frame frame(2);
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = 3.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.0;
    for (int i = 0; i < 2; ++i) {
        frame.span(ATV::kAtom_mass)[i] = 39.948;
        frame.span(ATV::kAtom_type)[i] = 0;
        frame.span(ATV::kAtom_tag)[i] = i + 1;
    }
    frame.box = ATV::cpu::Box::cubic(6.0);
    return frame;
}

TEST(TaskMaterializer, RunMatchesHandBuiltMinimizeForIsotropicCellRelax) {
    constexpr double kCellRc = 2.5 * kSigma; // [Å] the regression's cutoff
    constexpr double kCellL0 = 6.0;          // [Å] starting edge
    constexpr int kCellIters = 4;
    constexpr double kCellPTarget = 0.0;   // [eV/Å³] relaxed cell
    constexpr double kCellAlpha0 = 0.08;   // scale gain (default 0.05)
    constexpr double kCellMaxScale = 0.08; // |s−1| cap (default 0.05)
    constexpr double kCellBulkMod = 0.5;   // [eV/Å³] (default 1.0)
    constexpr double kCellPtol = 5e-4;     // [eV/Å³] (default 1e-5)

    std::vector<MinimizeComponentEntry> entries;
    entries.push_back(MinimizeComponentEntry{
        NeighborListParams{kCellRc, kSkin},
        MinimizeBinding{ATV::minimizer::Phase::force, -10}});
    entries.push_back(MinimizeComponentEntry{
        PairLJCutParams{kEps, kSigma, kCellRc},
        MinimizeBinding{ATV::minimizer::Phase::force, 0}});
    entries.push_back(MinimizeComponentEntry{
        IsotropicCellRelaxParams{kCellPTarget, kCellAlpha0, kCellMaxScale,
                                 kCellBulkMod},
        std::nullopt});
    // A variable-cell run does NOT terminate on forces: the criterion is the
    // pressure test, which is exactly why `MinimizeTask::convergence` had to
    // become a variant. `Minimize::install_defaults` only supplies its
    // `ForceConverged` default when no criterion was added, so naming this
    // one replaces it on both sides.
    const TaskSpec spec(
        MinimizeTask{std::move(entries), kCellIters,
                     PressureConvergedParams{kCellPTarget, kCellPtol}});

    cpu::Frame materialized_frame = make_compressed_cell_frame();
    TaskMaterializer mat(spec);
    mat.run(materialized_frame);

    cpu::Frame direct_frame = make_compressed_cell_frame();
    cpu::minimizer::Minimize direct;
    direct.add_criterion(cpu::PressureConverged{kCellPTarget, kCellPtol});
    direct.on(ATV::minimizer::Phase::force)
        .add(cpu::md::NeighborList<>{kCellRc, kSkin}, -10)
        .add(cpu::PairLJCut{kEps, kSigma, kCellRc}, 0);
    // Two of the four knobs are constructor arguments and two are public
    // members, so the twin spells the ctor first and then assigns the rest
    // in declaration order — the shape the materializer arm has to use, and
    // the one regressions/minimizer/cell-relax uses.
    cpu::minimizer::IsotropicCellRelax cell(kCellPTarget, kCellAlpha0);
    cell.max_scale = kCellMaxScale;
    cell.bulk_mod = kCellBulkMod;
    direct.set_optimizer(std::move(cell));
    direct.build();
    direct.run(direct_frame, kCellIters);

    ASSERT_NE(direct_frame.meta.get(ATV::kEnergy), 0.0)
        << "fixture produced zero LJ energy — the equivalence check would "
           "be vacuous";
    // The relaxer actually scaled the cell: a compressed start expands.
    ASSERT_GT(direct_frame.box.length(0), kCellL0)
        << "cell never expanded — the equivalence check would compare two "
           "untouched boxes";
    expect_frames_bitwise_equal(materialized_frame, direct_frame);
    expect_boxes_bitwise_equal(materialized_frame.box, direct_frame.box);
}

// ── (f) kind() accessor ─────────────────────────────────────────────────

TEST(TaskMaterializer, KindReportsTaskKindOfTheSpec) {
    // Minimal VALID MD composition: MD::build() (fired by the materializer
    // ctor) demands an Integrator plus a Force-capable component.
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin},
                                       MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                       MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    const TaskSpec md_spec(MDTask{std::move(entries), 1});
    EXPECT_EQ(TaskMaterializer(md_spec).kind(), TaskKind::MD);

#ifdef ATV_HAS_SEMIEMPIRICAL
    const TaskSpec sp_spec(SinglePointTask{AM1Params{}});
    EXPECT_EQ(TaskMaterializer(sp_spec).kind(), TaskKind::SinglePoint);
#endif

    std::vector<MinimizeComponentEntry> min_entries;
    min_entries.push_back(MinimizeComponentEntry{
        NeighborListParams{kCutoff, kSkin},
        MinimizeBinding{ATV::minimizer::Phase::force, -10}});
    min_entries.push_back(MinimizeComponentEntry{
        PairLJCutParams{kEps, kSigma, kCutoff},
        MinimizeBinding{ATV::minimizer::Phase::force, 0}});
    min_entries.push_back(MinimizeComponentEntry{LBFGSParams{}, std::nullopt});
    const TaskSpec min_spec(MinimizeTask{std::move(min_entries), 1, {}});
    EXPECT_EQ(TaskMaterializer(min_spec).kind(), TaskKind::Minimize);
}

// ── (g) Distance constraints through the categorical observer slot ──────

/// @brief One run step of a two-atom bonded pair with a SHAKE / RATTLE /
///        LINCS entry against the hand-built twin: positions, velocities and
///        the stress tensor must agree to the last double.
template <class Params, class Native>
void expect_constraint_run_matches_hand_built_md() {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_x)[i] = 4.5 + i;
        f.span(kAtom_y)[i] = 5;
        f.span(kAtom_z)[i] = 5;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_vy)[i] = i ? 0.1 : -0.1;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2);
    f.add_bond(0, 1, 0);
    auto direct = f;
    Params p{0.002, 1e-10, 500};
    p.constrain_bond(0, 1);
    TaskMaterializer task{
        TaskSpec(MDTask{{{VelocityVerletParams{0.002}, std::nullopt},
                         {BondHarmonicParams{{0.0}, {1.0}}, std::nullopt},
                         {p, std::nullopt}},
                        1})};
    task.run(f);
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.002});
    sim.set_evaluator(cpu::BondHarmonic{{0.0}, {1.0}});
    sim.set_observer(p.template component<Native>());
    sim.build();
    sim.run(direct, 1);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        for (int i = 0; i < 2; ++i)
            EXPECT_DOUBLE_EQ(f.span(key)[i], direct.span(key)[i]);
    for (int d = 0; d < 6; ++d)
        EXPECT_DOUBLE_EQ(f.meta.get(kStress)[d], direct.meta.get(kStress)[d]);
}

TEST(TaskMaterializer, RunMatchesHandBuiltMdForFixShake) {
    expect_constraint_run_matches_hand_built_md<FixShakeParams,
                                                cpu::md::FixShake>();
}

TEST(TaskMaterializer, RunMatchesHandBuiltMdForFixRattle) {
    expect_constraint_run_matches_hand_built_md<FixRattleParams,
                                                cpu::md::FixRattle>();
}

TEST(TaskMaterializer, RunMatchesHandBuiltMdForFixLincs) {
    expect_constraint_run_matches_hand_built_md<FixLincsParams,
                                                cpu::md::FixLincs>();
}

} // namespace
