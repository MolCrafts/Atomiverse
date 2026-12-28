/// @file tests/cpu/task/test_task_materializer.cpp
/// @brief Unit tests for `cpu::task::TaskMaterializer` — the rank-agnostic
///        rebuilder that turns a TaskSpec into a runnable pipeline.
///
/// The fidelity contract under test: the driver materialized from a TaskSpec
/// is THE SAME object a user would hand-build. Every params arm is one row of
/// a table that runs both for a few steps and compares them BITWISE; an
/// electronic method is compared field by field, without a solve. A params arm
/// whose domain was compiled out is refused by the constructor. Serial, no MPI.

#include <gtest/gtest.h>
#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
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
// the LJ minimum and a few steps at 1 fs stay tame. Classical MD runs on the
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
constexpr int kNSteps = 3;

// Electrostatics. α is the Ewald splitting parameter [1/Å]: it must be
// IDENTICAL on the real-space (`CoulLong`) and reciprocal-space
// (`KSpacePME`) halves or the driver refuses to build, so both the TaskSpec
// entries and the hand-built twin read it from here. 3.5/r_c is the LAMMPS
// rule of thumb: erfc(3.5) ≈ 7e-7, i.e. the screened real-space pair term
// is negligible by the cutoff.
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

/// @brief The torsion fixture plus a 90° angle 0-1-2 and ±charges.
cpu::Frame make_charged_angle_frame() {
    cpu::Frame frame = make_torsion_frame();
    frame.add_angle(/*ti=*/0, /*tj=*/1, /*tk=*/2, /*type=*/0);
    const double q[4] = {0.5, -0.25, 0.75, -1.0};
    for (int i = 0; i < 4; ++i)
        frame.span(ATV::kAtom_charge)[i] = q[i];
    return frame;
}

/// @brief Two atoms on a stretching bond of rest length 1 Å.
cpu::Frame make_constrained_pair_frame() {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_x)[i] = 4.5 + i;
        frame.span(kAtom_y)[i] = 5;
        frame.span(kAtom_z)[i] = 5;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_vy)[i] = i ? 0.1 : -0.1;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(0, 1, 0);
    return frame;
}

/// @brief Bitwise agreement of everything a run writes: energy, stress, cell,
///        positions, velocities and forces.
void expect_frames_bitwise_equal(const cpu::Frame& got,
                                 const cpu::Frame& want) {
    EXPECT_EQ(got.meta.get(kEnergy), want.meta.get(kEnergy));
    EXPECT_EQ(got.meta.get(kStress), want.meta.get(kStress));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(got.box.cell()(i, j), want.box.cell()(i, j))
                << "cell(" << i << "," << j << ")";
    ASSERT_EQ(got.nlocal(), want.nlocal());
    for (int i = 0; i < want.nlocal(); ++i) {
        SCOPED_TRACE("atom " + std::to_string(i));
        for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy,
                         kAtom_vz, kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_EQ(got.span(key)[i], want.span(key)[i]);
    }
}

// ── MD ──────────────────────────────────────────────────────────────────

/// @brief One MD composition, spelled as a TaskSpec and by hand. Both sides
///        register in the same order: equal-order force terms are summed in
///        registration order, and the comparison is bitwise.
struct MdCase {
    std::string name;
    cpu::Frame frame;
    std::vector<MDComponentEntry> entries;
    std::function<void(cpu::md::MD&)> compose;
    units::Style units = units::Style::lj;
};

const MDComponentEntry kVerlet{VelocityVerletParams{kDt}, std::nullopt};
const MDComponentEntry kNeighbor{NeighborListParams{kCutoff, kSkin},
                                 MDBinding{md::Phase::force, -10}};
const MDComponentEntry kInitVelocity{InitVelocityParams{kTinit, kSeed},
                                     std::nullopt};

/// @brief `extra` after the neighbor list, LJ pair and initial velocities.
std::vector<MDComponentEntry> lj_entries(std::vector<MDComponentEntry> extra) {
    std::vector<MDComponentEntry> entries{
        kNeighbor,
        {PairLJCutParams{kEps, kSigma, kCutoff},
         MDBinding{md::Phase::force, 0}},
        kInitVelocity};
    entries.insert(entries.end(), extra.begin(), extra.end());
    return entries;
}

/// @brief The hand-built side of `lj_entries`.
void compose_lj(cpu::md::MD& sim) {
    sim.on(md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10)
        .add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
}

template <class Params, class Native>
MdCase constraint_case(const char* name) {
    Params p{0.002, 1e-10, 500};
    p.constrain_bond(0, 1);
    return {name,
            make_constrained_pair_frame(),
            {{VelocityVerletParams{0.002}, std::nullopt},
             {BondHarmonicParams{{0.0}, {1.0}}, std::nullopt},
             {p, std::nullopt}},
            [p](cpu::md::MD& sim) {
                sim.set_integrator(cpu::md::VelocityVerlet{0.002});
                sim.set_evaluator(cpu::BondHarmonic{{0.0}, {1.0}});
                sim.set_observer(p.template component<Native>());
            }};
}

/// @brief One row per params arm; every knob has a non-default value.
std::vector<MdCase> md_cases() {
    std::vector<MdCase> cases;
    const auto verlet_row = [&](const char* name, cpu::Frame frame,
                                std::vector<MDComponentEntry> extra,
                                std::function<void(cpu::md::MD&)> add) {
        extra.insert(extra.begin(), kVerlet);
        cases.push_back({name, std::move(frame), lj_entries(std::move(extra)),
                         [add](cpu::md::MD& sim) {
                             compose_lj(sim);
                             sim.set_integrator(cpu::md::VelocityVerlet{kDt});
                             add(sim);
                         }});
    };

    // Integrators, thermostats and barostats.
    verlet_row("VelocityVerlet", make_lj_frame(), {}, [](cpu::md::MD&) {});
    verlet_row("VelocityVerlet in real units", make_lj_frame(), {},
               [](cpu::md::MD& sim) { sim.set_units("real"); });
    cases.back().units = units::Style::real;
    verlet_row(
        "BondHarmonic at an explicit order, NoseHoover", make_bonded_lj_frame(),
        {{BondHarmonicParams{{2.0}, {3.7}}, MDBinding{md::Phase::force, 1}},
         {NoseHooverParams{kTinit, 100.0, kDt}, std::nullopt}},
        [](cpu::md::MD& sim) {
            sim.on(md::Phase::force).add(cpu::BondHarmonic{{2.0}, {3.7}}, 1);
            sim.set_thermostat(cpu::md::NoseHoover{kTinit, 100.0, kDt});
        });
    // T_stop != T_start: the materializer installs the ramp span.
    verlet_row("FixLangevin", make_lj_frame(),
               {{FixLangevinParams{kTinit, 2 * kTinit, 100.0, kDt, kSeed},
                 std::nullopt}},
               [](cpu::md::MD& sim) {
                   cpu::md::FixLangevin langevin{kTinit, 2 * kTinit, 100.0, kDt,
                                                 kSeed};
                   langevin.set_run_span(0, kNSteps);
                   sim.set_thermostat(std::move(langevin));
               });
    verlet_row("Barostat", make_lj_frame(),
               {{BerendsenBarostatParams{0.0, 1000.0, kDt, 2.0}, std::nullopt}},
               [](cpu::md::MD& sim) {
                   sim.set_barostat(cpu::md::Barostat{0.0, 1000.0, kDt, 2.0});
               });
    cases.push_back({"NoseHooverNH", make_lj_frame(),
                     lj_entries({{NoseHooverNhParams{kTinit,
                                                     100.0,
                                                     0.0,
                                                     1000.0,
                                                     kDt,
                                                     0.5,
                                                     4,
                                                     4,
                                                     {true, true, false},
                                                     50.0},
                                  std::nullopt}}),
                     [](cpu::md::MD& sim) {
                         compose_lj(sim);
                         cpu::md::NoseHooverNH npt{
                             kTinit, 100.0, 0.0,
                             1000.0, kDt,   0.5,
                             4,      4,     {true, true, false},
                             50.0};
                         npt.set_run_span(0, kNSteps);
                         sim.set_integrator(std::move(npt));
                     }});
    // Argument order T, P, tau_T, tau_P, dt differs from NoseHooverNH.
    cases.push_back({"ParrinelloRahmanNPT", make_lj_frame(),
                     lj_entries({{ParrinelloRahmanNptParams{kTinit, 0.001,
                                                            100.0, 1000.0, kDt},
                                  std::nullopt}}),
                     [](cpu::md::MD& sim) {
                         compose_lj(sim);
                         sim.set_integrator(cpu::md::ParrinelloRahmanNPT{
                             kTinit, 0.001, 100.0, 1000.0, kDt});
                     }});

    // Pair styles.
    const std::vector<LJTypeCoeff> rows = {{18, 18, kEps, kSigma, 5.5}};
    const std::vector<R4TypeCoeff> r4 = {{18, 18, 0.004, 3.0, 5.0}};
    PairLJCutParams typed{0.0, 0.0, kCutoff};
    typed.coeffs = rows;
    typed.r4 = r4;
    typed.tail = true;
    cases.push_back({"PairLJCut per type",
                     make_lj_frame(),
                     {kNeighbor, kVerlet, kInitVelocity, {typed, std::nullopt}},
                     [=](cpu::md::MD& sim) {
                         sim.on(md::Phase::force)
                             .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
                         sim.set_integrator(cpu::md::VelocityVerlet{kDt});
                         sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
                         sim.set_evaluator(cpu::PairLJCut{rows, kCutoff}
                                               .set_r4_attraction(r4)
                                               .set_tail_correction(true));
                     }});
    verlet_row("PairBuck, PairYukawa, PairWCA", make_lj_frame(),
               {{PairBuckParams{5000.0, 0.35, 20.0, 8.0}, std::nullopt},
                {PairYukawaParams{2.0, 0.5, 7.0}, std::nullopt},
                {PairWcaParams{0.0125, 3.6}, std::nullopt}},
               [](cpu::md::MD& sim) {
                   sim.set_evaluator(cpu::PairBuck{5000.0, 0.35, 20.0, 8.0});
                   sim.set_evaluator(cpu::PairYukawa{2.0, 0.5, 7.0});
                   sim.set_evaluator(cpu::PairWCA{0.0125, 3.6});
               });
    verlet_row("PairMorse, PairBorn, PairDpd", make_lj_frame(),
               {{PairMorseParams{0.35, 1.4, 3.9, 6.0}, std::nullopt},
                {PairBornParams{{18},
                                {18},
                                {1.0},
                                {0.3},
                                {3.0},
                                {1.0},
                                {0.5},
                                6.0,
                                /*energy_shift=*/false,
                                /*tail=*/true},
                 std::nullopt},
                {PairDpdParams{12.0, 0.5, kTinit, 4.5, kDt, 7u}, std::nullopt}},
               [](cpu::md::MD& sim) {
                   sim.set_evaluator(cpu::PairMorse{0.35, 1.4, 3.9, 6.0});
                   sim.set_evaluator(
                       cpu::PairBorn{std::vector<cpu::BornTypeCoeff>{
                                         {18, 18, 1.0, 0.3, 3.0, 1.0, 0.5}},
                                     6.0}
                           .set_energy_shift(false)
                           .set_tail_correction(true));
                   sim.set_evaluator(
                       cpu::PairDpd{12.0, 0.5, kTinit, 4.5, kDt, 7u});
               });
    verlet_row(
        "PairCoulCut", make_charged_lj_frame(),
        {{PairCoulCutParams{kCutoff}, std::nullopt}},
        [](cpu::md::MD& sim) { sim.set_evaluator(cpu::PairCoulCut{kCutoff}); });
#ifdef ATV_HAS_KSPACE
    for (const bool bound : {false, true}) {
        auto frame = make_charged_lj_frame();
        frame.rebuild_tag_index(0, frame.nlocal());
        frame.add_bond(0, 1, 0);
        frame.add_bond(1, 6, 0);
        frame.add_bond(6, 5, 0);
        frame.build_special_list();
        verlet_row(
            bound ? "CoulLong at an explicit phase, KSpacePME"
                  : "CoulLong, KSpacePME",
            std::move(frame),
            {{CoulLongParams{kAlpha, kCutoff, 0.25, 0.5, 0.75},
              bound ? std::optional{MDBinding{md::Phase::force, 0}}
                    : std::nullopt},
             {KSpacePmeParams{kAlpha, kPmeSpacing, kPmeOrder}, std::nullopt}},
            [](cpu::md::MD& sim) {
                sim.set_evaluator(
                    cpu::CoulLong{kAlpha, kCutoff}.set_special_bonds(0.25, 0.5,
                                                                     0.75));
                sim.set_evaluator(
                    cpu::KSpacePME{kAlpha, kPmeSpacing, kPmeOrder});
            });
    }
    cases.push_back(
        {"PairLJCutCoulLong, KSpacePME",
         make_charged_lj_frame(),
         {kNeighbor,
          kVerlet,
          kInitVelocity,
          {PairLJCutCoulLongParams{rows, kAlpha, kCutoff, 0.0, 0.5, 1.0, 0.0,
                                   0.5, 1.0, false, r4, /*tail=*/true},
           std::nullopt},
          {KSpacePmeParams{kAlpha, kPmeSpacing, kPmeOrder}, std::nullopt}},
         [=](cpu::md::MD& sim) {
             sim.on(md::Phase::force)
                 .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
             sim.set_integrator(cpu::md::VelocityVerlet{kDt});
             sim.set_observer(cpu::md::InitVelocity{kTinit, kSeed});
             sim.set_evaluator(
                 cpu::PairLJCutCoulLong{rows, kAlpha, kCutoff}
                     .set_special_bonds(0.0, 0.5, 1.0, 0.0, 0.5, 1.0)
                     .set_energy_shift(false)
                     .set_tail_correction(true)
                     .set_r4_attraction(r4));
             sim.set_evaluator(cpu::KSpacePME{kAlpha, kPmeSpacing, kPmeOrder});
         }});
#endif

    // Bonded styles, the external field and the distance constraints.
    cases.push_back(
        {"BondFene, DihedralCharmm, ImproperHarmonic",
         make_torsion_frame(),
         {kVerlet,
          {BondFeneParams{{5.0}, {2.0}}, std::nullopt},
          {DihedralCharmmParams{{0.3}, {2}, {0.5}, {0.5}, {{0, 0, 0.2, 1}}},
           std::nullopt},
          {ImproperHarmonicParams{{0.5}, {0.1}}, std::nullopt}},
         [](cpu::md::MD& sim) {
             sim.set_integrator(cpu::md::VelocityVerlet{kDt});
             sim.set_evaluator(cpu::BondFene{{5.0}, {2.0}});
             sim.set_evaluator(cpu::DihedralCharmm{
                 {0.3}, {2}, {0.5}, {0.5}, {{0, 0, 0.2, 1}}});
             sim.set_evaluator(cpu::ImproperHarmonic{{0.5}, {0.1}});
         }});
    cases.push_back({"AngleCosine, FixEfield",
                     make_charged_angle_frame(),
                     {kVerlet,
                      {AngleCosineParams{{0.4}}, std::nullopt},
                      {FixEfieldParams{0.02, -0.01, 0.03}, std::nullopt}},
                     [](cpu::md::MD& sim) {
                         sim.set_integrator(cpu::md::VelocityVerlet{kDt});
                         sim.set_evaluator(cpu::AngleCosine{{0.4}});
                         sim.set_evaluator(
                             cpu::md::FixEfield{0.02, -0.01, 0.03});
                     }});
    cases.push_back(
        constraint_case<FixShakeParams, cpu::md::FixShake>("FixShake"));
    cases.push_back(
        constraint_case<FixRattleParams, cpu::md::FixRattle>("FixRattle"));
    cases.push_back(
        constraint_case<FixLincsParams, cpu::md::FixLincs>("FixLincs"));
    return cases;
}

TEST(TaskMaterializer, RunMatchesHandBuiltMd) {
    for (const auto& c : md_cases()) {
        SCOPED_TRACE(c.name);
        MDTask task{c.entries, kNSteps};
        task.units = c.units;
        cpu::Frame materialized = c.frame;
        TaskMaterializer(TaskSpec(std::move(task))).run(materialized);

        cpu::Frame direct = c.frame;
        cpu::md::MD sim;
        c.compose(sim);
        sim.build();
        sim.run(direct, kNSteps);

        // Two untouched frames would compare equal.
        ASSERT_NE(direct.span(kAtom_y)[0] + direct.span(kAtom_x)[0],
                  c.frame.span(kAtom_y)[0] + c.frame.span(kAtom_x)[0]);
        expect_frames_bitwise_equal(materialized, direct);
    }
}

// ── Recorders ───────────────────────────────────────────────────────────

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

/// @brief Run the LJ composition with recorder `params` writing to `path_a`,
///        and by hand with `native`.
void run_recorded_pair(MDComponentParams params, auto native) {
    cpu::Frame materialized = make_lj_frame();
    cpu::Frame direct = make_lj_frame();
    TaskMaterializer(
        TaskSpec(
            MDTask{lj_entries({kVerlet, {params, std::nullopt}}), kNSteps}))
        .run(materialized);
    cpu::md::MD sim;
    compose_lj(sim);
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_record(std::move(native));
    sim.build();
    sim.run(direct, kNSteps);
    expect_frames_bitwise_equal(materialized, direct);
}

TEST(TaskMaterializer, RunWritesTheFramesOfXyzRecorder) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto path_a = (dir / "atv_task_xyz_spec.xyz").string();
    const auto path_b = (dir / "atv_task_xyz_direct.xyz").string();
    std::filesystem::remove(path_a);
    std::filesystem::remove(path_b);
    run_recorded_pair(XyzRecorderParams{path_a, 2},
                      cpu::XyzRecorder{path_b, 2});
    const auto frames = read_xyz_atom_lines(path_a);
    EXPECT_EQ(frames.size(), 2u); // steps 0 and 2
    EXPECT_EQ(frames, read_xyz_atom_lines(path_b));
    std::filesystem::remove(path_a);
    std::filesystem::remove(path_b);
}

// The store is committed when the driver that owns the recorder is destroyed.
TEST(TaskMaterializer, RunWritesTheFramesOfMrecRecorder) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto path_a = (dir / "atv_task_mrec_spec.mrec").string();
    const auto path_b = (dir / "atv_task_mrec_direct.mrec").string();
    std::filesystem::remove_all(path_a);
    std::filesystem::remove_all(path_b);
    run_recorded_pair(MrecRecorderParams{path_a, 2, 0, false},
                      cpu::MrecRecorder{path_b, 2, 0, false});
    for (std::uint64_t f = 0; f < 2; ++f) { // steps 0 and 2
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
        molrs::read_mrec_trajectory_frame({path_a.data(), path_a.size()}, 2),
        std::exception);
    std::filesystem::remove_all(path_a);
    std::filesystem::remove_all(path_b);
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

// ── Electronic methods: every field reaches the method, no solve ─────────

/// @brief The nested method of type `Method` in a materialized plan.
template <class Method>
const Method& nested_method(const TaskMaterializer& mat) {
    for (const auto* component : mat.plan().components())
        if (const auto* method =
                dynamic_cast<const Method*>(component->nested_node()))
            return *method;
    throw std::logic_error("the plan holds no such method");
}

/// @brief An MD task whose only force source is `params`.
TaskSpec md_task_with(MDComponentParams params) {
    return TaskSpec(MDTask{{kVerlet, {std::move(params), std::nullopt}}, 1});
}

#ifdef ATV_HAS_SEMIEMPIRICAL
TEST(TaskMaterializer, ConstructorPassesEveryAm1Parameter) {
    const AM1Params params{1, 2, 300, 1e-7, 1e-9};
    for (const TaskSpec& spec :
         {TaskSpec(SinglePointTask{params}), md_task_with(params)}) {
        const TaskMaterializer mat(spec);
        const auto& am1 = nested_method<cpu::semiempirical::AM1>(mat);
        EXPECT_EQ(am1.charge, 1);
        EXPECT_EQ(am1.multiplicity, 2);
        EXPECT_EQ(am1.max_iter, 300);
        EXPECT_EQ(am1.density_tol, 1e-7);
        EXPECT_EQ(am1.energy_tol, 1e-9);
    }
}

/// AM1 H2 has two orbitals, fixed by symmetry.
TEST(TaskMaterializer, RunPublishesSinglePointEnergyInMetalUnits) {
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_z)[1] = 0.74;
    frame.box = cpu::Box::cubic(20.0);
    cpu::Frame direct = frame;
    TaskMaterializer(TaskSpec(SinglePointTask{AM1Params{}})).run(frame);
    cpu::semiempirical::AM1 am1;
    am1.build(direct);
    EXPECT_EQ(frame.meta.get(kEnergy), am1.run(direct).total_energy_ev);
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

#ifdef ATV_HAS_PW
TEST(TaskMaterializer, ConstructorPassesEveryPwParameter) {
    const TaskMaterializer mat(md_task_with(
        PWParams{/*potentials=*/{{14, PWPotentialFormat::gth, "GTH-PBE-q4"}},
                 /*ecut_ry=*/2.0,
                 /*k_mesh=*/3,
                 /*tol=*/1e-4,
                 /*max_iter=*/7,
                 /*mix_beta=*/0.6,
                 /*pulay_depth=*/4,
                 /*xc=*/static_cast<int>(cpu::xc::XCType::LSDA),
                 /*spin_polarized=*/true,
                 /*multiplicity=*/3,
                 /*smearing=*/1,
                 /*degauss=*/0.03,
                 /*mp_order=*/2,
                 /*extra_bands=*/6}));
    const auto& pw = nested_method<cpu::pw::PW>(mat);
    ASSERT_EQ(pw.potentials.size(), 1u);
    EXPECT_EQ(pw.potentials[0]->atomic_number(), 14);
    EXPECT_EQ(pw.ecut_ry, 2.0);
    EXPECT_EQ(pw.k_mesh, 3);
    EXPECT_EQ(pw.tol, 1e-4);
    EXPECT_EQ(pw.max_iter, 7);
    EXPECT_EQ(pw.mix_beta, 0.6);
    EXPECT_EQ(pw.pulay_depth, 4);
    EXPECT_EQ(pw.xc, cpu::xc::XCType::LSDA);
    EXPECT_TRUE(pw.spin_polarized);
    EXPECT_EQ(pw.multiplicity, 3);
    EXPECT_EQ(static_cast<int>(pw.smearing), 1);
    EXPECT_EQ(pw.degauss, 0.03);
    EXPECT_EQ(pw.mp_order, 2);
    EXPECT_EQ(pw.extra_bands, 6);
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

// ── Minimize ────────────────────────────────────────────────────────────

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

/// @brief Two LJ atoms 3.0 Å apart in a 6 Å cubic cell.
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

/// @brief One optimizer, spelled as params and by hand.
struct MinimizeCase {
    std::string name;
    cpu::Frame frame;
    double cutoff; // [Å]
    MinimizeComponentParams optimizer;
    MinimizeCriterionParams convergence;
    std::function<void(cpu::minimizer::Minimize&)> compose;
};

/// @brief One row per optimizer; no row converges within `kNSteps`.
std::vector<MinimizeCase> minimize_cases() {
    const ForceConvergedParams tight{1e-4, 5e-5, 1e-4, 5e-5, 1e-9};
    const auto add_tight = [](cpu::minimizer::Minimize& direct) {
        direct.add_criterion(cpu::ForceConverged{1e-4, 5e-5, 1e-4, 5e-5, 1e-9});
    };
    std::vector<MinimizeCase> cases;
    cases.push_back(
        {"LBFGS", make_compressed_lj_frame(), kCutoff, LBFGSParams{7, 0.02, 12},
         tight, [=](cpu::minimizer::Minimize& direct) {
             add_tight(direct);
             direct.set_optimizer(cpu::minimizer::LBFGS{7, 0.02, 12});
         }});
    cases.push_back({"CG", make_compressed_lj_frame(), kCutoff, CGParams{0.05},
                     tight, [=](cpu::minimizer::Minimize& direct) {
                         add_tight(direct);
                         direct.set_optimizer(cpu::minimizer::CG{0.05});
                     }});
    cases.push_back({"FIRE", make_compressed_lj_frame(), kCutoff,
                     FIREParams{/*dt0=*/1.0, /*dt_max=*/20.0, /*n_min=*/0,
                                /*f_inc=*/1.2, /*f_dec=*/0.4, /*alpha0=*/0.2,
                                /*f_alpha=*/0.9, /*max_step=*/0.3},
                     tight, [=](cpu::minimizer::Minimize& direct) {
                         add_tight(direct);
                         cpu::minimizer::FIRE fire;
                         fire.dt0 = 1.0;
                         fire.dt_max = 20.0;
                         fire.n_min = 0;
                         fire.f_inc = 1.2;
                         fire.f_dec = 0.4;
                         fire.alpha0 = 0.2;
                         fire.f_alpha = 0.9;
                         fire.max_step = 0.3;
                         direct.set_optimizer(std::move(fire));
                     }});
    // A variable-cell run ends on the pressure, not on the forces.
    cases.push_back(
        {"IsotropicCellRelax", make_compressed_cell_frame(), 2.5 * kSigma,
         IsotropicCellRelaxParams{/*P_target=*/0.0, /*alpha0=*/0.08,
                                  /*max_scale=*/0.08,
                                  /*bulk_mod=*/0.5},
         PressureConvergedParams{0.0, 5e-4},
         [](cpu::minimizer::Minimize& direct) {
             direct.add_criterion(cpu::PressureConverged{0.0, 5e-4});
             cpu::minimizer::IsotropicCellRelax cell(0.0, 0.08);
             cell.max_scale = 0.08;
             cell.bulk_mod = 0.5;
             direct.set_optimizer(std::move(cell));
         }});
    return cases;
}

TEST(TaskMaterializer, RunMatchesHandBuiltMinimize) {
    for (const auto& c : minimize_cases()) {
        SCOPED_TRACE(c.name);
        cpu::Frame materialized = c.frame;
        TaskMaterializer(TaskSpec(MinimizeTask{
                             {{NeighborListParams{c.cutoff, kSkin},
                               MinimizeBinding{minimizer::Phase::force, -10}},
                              {PairLJCutParams{kEps, kSigma, c.cutoff},
                               MinimizeBinding{minimizer::Phase::force, 0}},
                              {c.optimizer, std::nullopt}},
                             kNSteps,
                             c.convergence}))
            .run(materialized);

        cpu::Frame direct_frame = c.frame;
        cpu::minimizer::Minimize direct;
        direct.on(minimizer::Phase::force)
            .add(cpu::md::NeighborList<>{c.cutoff, kSkin}, -10)
            .add(cpu::PairLJCut{kEps, kSigma, c.cutoff}, 0);
        c.compose(direct);
        direct.build();
        direct.run(direct_frame, kNSteps);

        // Two untouched frames would compare equal.
        ASSERT_NE(direct_frame.span(kAtom_x)[1], c.frame.span(kAtom_x)[1]);
        expect_frames_bitwise_equal(materialized, direct_frame);
    }
}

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

} // namespace
