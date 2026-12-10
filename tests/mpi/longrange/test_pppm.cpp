/// @file tests/mpi/longrange/test_pppm.cpp
/// @brief Multi-rank tests of `cpu::KSpacePPPM::compute` (with `CoulLong`):
///        brick PPPM against Madelung, the mesh-arm selector and its FFT
///        subgroup, and the ghost depth of the brick.
///
/// Runs at N=1, 2 and 4; each test skips at the counts it is not built for.
///
/// Brick PPPM (local brick + reverse/forward + Alltoallv + pencil FFT) on a
/// 6^3 rock-salt lattice does not double-count: the static energy matches
/// Madelung on 1 and 2 ranks and the tag-gathered forces vanish by symmetry.
///
/// Mesh-arm selector: pins the arms of the `KSpacePPPM` mesh selector: the FFT pencils live on
/// every rank by default, and on cart ranks `[0, fft_ranks)` when the
/// constructor names fewer.
///
///   * world 1 → `mesh_arm() == Replicated`, explicit `fft_ranks = 1` is a
///     no-op on the energy (same code path ⇒ bitwise identical);
///   * world 2 → the default group is both ranks → `BrickWorld`;
///   * world 4 → the default is `BrickWorld` with 4 pencil ranks;
///     `fft_ranks = 3` is `BrickSubgroup` with one rank that holds no pencil,
///     and the physics is invariant: total energy and tag-aligned per-atom
///     forces match the `BrickWorld` run, and the reduced energy is
///     rank-consistent;
///   * world 2 and 4 → each brick arm equals the replicated arm
///     (`ATV_PPPM_ALLREDUCE=1`) for odd and even orders, which pins the
///     ghost extents of LAMMPS's centred stencil (`Grid3d::ghost_grid` with
///     `set_stencil_atom(-nlower, nupper)` and the odd-order 0.5 shift).
///
/// Geometry (grilling-corrected): cubic L = 18 Å with spacing 3.2 Å gives
/// `ceil(18 / 3.2) = 6`, `pppm_fft_size(6) = 6`; order 5 needs K ≥ 6 so the
/// order clamp leaves it alone. Eight ±1 e point charges, net neutral, off every cell edge and off the
/// 2×2×1 domain cuts at 9 Å.
///
/// One static evaluation per arm — no convergence loop, no timing, no external
/// engine. The arm checks compare arms with each other; the rock-salt
/// Madelung check is the only absolute pin.
///
/// Requires ATV_BUILD_KSPACE.

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "atomiverse/core/pppm_ik.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/gather.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"

using namespace ATV;

namespace {

// ── 6^3 rock-salt lattice for the Madelung check ────────────────────────────
namespace nacl {

constexpr double kD = 2.82;
// Same sizing as test_pme_nacl_parity: n=6 so L/2 > cutoff+skin under 2 ranks.
constexpr int kSide = 6;
constexpr int kN = kSide * kSide * kSide;
constexpr double kMadelung = 1.747564594633182;
constexpr double kCutoff = 1.9 * kD;
constexpr double kAlpha = 3.5 / kCutoff;
constexpr double kSpacing = 0.5;
constexpr int kOrder = 5;

constexpr double kStaticEnergyRel = 2e-3; // slightly looser than PME unit gate
constexpr double kForceAbs = 2e-3;

cpu::Frame make_nacl() {
    cpu::Frame frame(kN);
    int idx = 0;
    for (int i = 0; i < kSide; ++i)
        for (int j = 0; j < kSide; ++j)
            for (int k = 0; k < kSide; ++k) {
                frame.span(ATV::kAtom_x)[idx] = i * kD;
                frame.span(ATV::kAtom_y)[idx] = j * kD;
                frame.span(ATV::kAtom_z)[idx] = k * kD;
                frame.span(ATV::kAtom_charge)[idx] =
                    ((i + j + k) % 2 == 0) ? 1.0 : -1.0;
                frame.span(ATV::kAtom_mass)[idx] =
                    ((i + j + k) % 2 == 0) ? 22.9898 : 35.453;
                frame.span(ATV::kAtom_type)[idx] =
                    ((i + j + k) % 2 == 0) ? 0 : 1;
                frame.span(ATV::kAtom_tag)[idx] = idx + 1;
                frame.span(ATV::kAtom_vx)[idx] = 0.0;
                frame.span(ATV::kAtom_vy)[idx] = 0.0;
                frame.span(ATV::kAtom_vz)[idx] = 0.0;
                ++idx;
            }
    frame.box = cpu::Box::cubic(kSide * kD);
    return frame;
}

void build_static_pppm(cpu::md::MD& sim) {
    sim.set_integrator(cpu::md::VelocityVerlet{0.0});
    sim.set_neighbor(cpu::md::NeighborList<>{kCutoff, /*skin=*/0.3});
    sim.on(md::Phase::force).add(cpu::CoulLong{kAlpha, kCutoff});
    sim.set_evaluator(cpu::KSpacePPPM{kAlpha, kSpacing, kOrder});
}

} // namespace nacl

// ── eight off-symmetry charges for the mesh-arm parity checks ───────────────

constexpr double kBoxL = 18.0;   ///< cubic cell edge [Å]
constexpr double kSpacing = 3.2; ///< target mesh spacing [Å] → K = 6 per dim
constexpr int kOrder = 5;        ///< B-spline order; needs K ≥ order + 1 = 6
constexpr double kAlpha = 0.35;  ///< Ewald splitting [1/Å]
constexpr double kCutoff = 6.0;  ///< real-space cutoff [Å] (< L/2 at 2 cuts)
constexpr double kSkin = 0.3;    ///< neighbor skin [Å]

constexpr int kExpectedK0 = 6;          ///< mesh planes along dim 0
constexpr int kNAtoms = 8;              ///< eight ±1 e charges, net neutral
constexpr double kEnergyRel = 1e-9;     ///< arm-vs-arm total energy [relative]
constexpr double kForceAbs = 1e-9;      ///< arm-vs-arm per-atom force [eV/Å]
constexpr double kRankAgreeRel = 1e-10; ///< reduced energy across ranks [rel]

struct Site {
    double x, y, z; ///< position [Å]
    double q;       ///< charge [e]
    double mass;    ///< mass [amu]
    int type;
};

/// Corners of an inset cube (quadrant centres of the 2×2×1 decomposition at
/// world 4), nudged by hard-coded offsets so the reciprocal-space forces do
/// not vanish by symmetry — a zero-force system would make force parity
/// vacuous. Charges alternate: Σq = 0.
constexpr Site kSites[kNAtoms] = {
    {4.61, 4.42, 4.73, +1.0, 22.9898, 0},
    {4.38, 4.65, 13.29, -1.0, 35.453, 1},
    {4.72, 13.51, 4.36, -1.0, 35.453, 1},
    {4.45, 13.28, 13.62, +1.0, 22.9898, 0},
    {13.36, 4.57, 4.28, -1.0, 35.453, 1},
    {13.62, 4.31, 13.44, +1.0, 22.9898, 0},
    {13.29, 13.46, 4.55, +1.0, 22.9898, 0},
    {13.55, 13.39, 13.31, -1.0, 35.453, 1},
};

/// @brief Mesh planes along dim 0 for this test's box/spacing, from the real
/// sizing function the solver uses (`KSpacePPPM::ensure_grid`).
int resolved_k0() {
    return longrange::pppm_fft_size(
        static_cast<int>(std::ceil(kBoxL / kSpacing)));
}

std::string arm_label(cpu::PppmMeshArm arm) {
    switch (arm) {
    case cpu::PppmMeshArm::Replicated:
        return "Replicated";
    case cpu::PppmMeshArm::BrickWorld:
        return "BrickWorld";
    case cpu::PppmMeshArm::BrickSubgroup:
        return "BrickSubgroup";
    }
    return "<invalid>";
}

cpu::Frame make_charges() {
    cpu::Frame frame(kNAtoms);
    for (int i = 0; i < kNAtoms; ++i) {
        frame.span(ATV::kAtom_x)[i] = kSites[i].x;
        frame.span(ATV::kAtom_y)[i] = kSites[i].y;
        frame.span(ATV::kAtom_z)[i] = kSites[i].z;
        frame.span(ATV::kAtom_charge)[i] = kSites[i].q;
        frame.span(ATV::kAtom_mass)[i] = kSites[i].mass;
        frame.span(ATV::kAtom_type)[i] = kSites[i].type;
        frame.span(ATV::kAtom_tag)[i] = i + 1;
        frame.span(ATV::kAtom_vx)[i] = 0.0;
        frame.span(ATV::kAtom_vy)[i] = 0.0;
        frame.span(ATV::kAtom_vz)[i] = 0.0;
    }
    frame.box = cpu::Box::cubic(kBoxL);
    return frame;
}

/// @brief One static PPPM evaluation on a freshly built system.
struct ArmRun {
    double energy = 0.0; ///< frame total energy [eV]
    int fft_ranks = 0;   ///< self-reported FFT subgroup size
    cpu::PppmMeshArm arm = cpu::PppmMeshArm::Replicated; ///< self-reported arm
    cpu::md::mpi::GatheredFrame gathered{}; ///< tag-ordered, root only
};

/// @brief Build CoulLong + KSpacePPPM, run exactly one static step, report.
/// @param fft_ranks 0 = derive from the mesh (default arm), else pinned.
/// @param order Charge-assignment order.
ArmRun run_arm(int fft_ranks, int order = kOrder) {
    cpu::Frame frame = make_charges();
    // Held by reference so the accessors can be read after the run: a moved-in
    // evaluator would leave this object empty.
    cpu::KSpacePPPM kspace{kAlpha, kSpacing, order, fft_ranks};

    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_integrator(cpu::md::VelocityVerlet{0.0});
    sim.set_neighbor(cpu::md::NeighborList<>{kCutoff, kSkin});
    sim.on(md::Phase::force).add(cpu::CoulLong{kAlpha, kCutoff});
    sim.set_evaluator_ref(kspace);
    sim.build();
    sim.run(frame, 1);

    ArmRun out;
    out.energy = frame.meta.get(ATV::kEnergy);
    out.fft_ranks = kspace.fft_ranks();
    out.arm = kspace.mesh_arm();

    auto dd = sim.release_dd();
    if (dd != nullptr)
        out.gathered = cpu::md::mpi::gather_to_root(frame, *dd);
    return out;
}

int world_size() {
    int n = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &n);
    return n;
}

int world_rank() {
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

/// @brief Skip unless this launch has `want` ranks and multi-rank FFT is built.
/// @return true when the caller should keep running.
bool arm_case_enabled(int want) { return world_size() == want; }

} // namespace

// ── brick PPPM vs Madelung ─────────────────────────────────────────────────

TEST(KSpacePPPM, ComputeMatchesMadelungWithZeroForcesOnBrickRanks) {
    int world_size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (world_size != 1 && world_size != 2)
        GTEST_SKIP() << "1- or 2-rank specific; got world_size=" << world_size;

    auto frame = nacl::make_nacl();
    cpu::md::MD sim;
    nacl::build_static_pppm(sim);
    sim.build();
    sim.run(frame, 1);

    const double e_ref = -0.5 * nacl::kN * nacl::kMadelung
                         * units::UnitSystem::lj().coulomb_constant()
                         / nacl::kD;
    const double E = frame.meta.get(ATV::kEnergy);
    const double rel = std::fabs(E / e_ref - 1.0);
    EXPECT_LT(rel, nacl::kStaticEnergyRel)
        << "rank " << rank << " world=" << world_size << " Madelung rel=" << rel
        << " E=" << E << " ref=" << e_ref;

    auto dd = sim.release_dd();
    ASSERT_NE(dd, nullptr);
    auto gathered = cpu::md::mpi::gather_to_root(frame, *dd);
    if (rank == 0) {
        ASSERT_EQ(gathered.n_total, nacl::kN)
            << "each atom must be owned exactly once";
        double fmax = 0.0;
        double fsum[3] = {0, 0, 0};
        for (int i = 0; i < gathered.n_total; ++i) {
            fsum[0] += gathered.fx[i];
            fsum[1] += gathered.fy[i];
            fsum[2] += gathered.fz[i];
            fmax =
                std::max(fmax, std::max(std::fabs(gathered.fx[i]),
                                        std::max(std::fabs(gathered.fy[i]),
                                                 std::fabs(gathered.fz[i]))));
        }
        EXPECT_NEAR(fsum[0], 0.0, nacl::kForceAbs);
        EXPECT_NEAR(fsum[1], 0.0, nacl::kForceAbs);
        EXPECT_NEAR(fsum[2], 0.0, nacl::kForceAbs);
        EXPECT_NEAR(fmax, 0.0, 5e-3)
            << "rock-salt |F| residual (grid + brick noise)";
    }
}

// ── mesh-arm selection ─────────────────────────────────────────────────────

TEST(KSpacePPPM, ComputeSelectsReplicatedArmOnSingleRank) {
    if (world_size() != 1)
        GTEST_SKIP() << "1-rank specific; got world_size=" << world_size();

    const ArmRun run = run_arm(/*fft_ranks=*/0);
    EXPECT_EQ(run.arm, cpu::PppmMeshArm::Replicated)
        << "serial PPPM must report the replicated arm, got "
        << arm_label(run.arm);
    // `fft_ranks()` is documented as 0 only *before* the first compute(); after
    // one solve it must report the resolved group, which at world 1 is 1.
    // Without this the arm check above passes on a default-constructed
    // member alone.
    EXPECT_EQ(run.fft_ranks, 1)
        << "the resolved FFT group was never published after compute()";
}

TEST(KSpacePPPM, ComputeWithExplicitFftRanksOneIsBitwiseIdenticalOnSingleRank) {
    if (world_size() != 1)
        GTEST_SKIP() << "1-rank specific; got world_size=" << world_size();

    const ArmRun derived = run_arm(/*fft_ranks=*/0);
    const ArmRun pinned = run_arm(/*fft_ranks=*/1);
    EXPECT_EQ(pinned.arm, cpu::PppmMeshArm::Replicated)
        << "pinning fft_ranks=1 must not leave the replicated arm, got "
        << arm_label(pinned.arm);
    // Same arm, same mesh, same summation order ⇒ no float slack is allowed.
    EXPECT_EQ(derived.energy, pinned.energy)
        << "fft_ranks=1 took a different code path: derived=" << derived.energy
        << " pinned=" << pinned.energy;
}

// The default group is every rank: at world 2 and 4 it must alias the world
// (BrickWorld with `world` pencil ranks), not split it.
TEST(KSpacePPPM, ComputeDefaultsToBrickWorldArmOnMultiRank) {
    if (!arm_case_enabled(2) && !arm_case_enabled(4))
        GTEST_SKIP() << "2- or 4-rank specific; got world_size="
                     << world_size();
    ASSERT_EQ(resolved_k0(), kExpectedK0)
        << "geometry premise broken: L/spacing must resolve to K0=6";

    const ArmRun run = run_arm(/*fft_ranks=*/0);
    EXPECT_EQ(run.fft_ranks, world_size())
        << "every rank holds pencils by default";
    EXPECT_EQ(run.arm, cpu::PppmMeshArm::BrickWorld)
        << "the default group is every rank, got " << arm_label(run.arm);
}

TEST(KSpacePPPM, ComputeSelectsBrickSubgroupArmWithFewerFftRanks) {
    if (!arm_case_enabled(4))
        GTEST_SKIP() << "4-rank specific; got world_size=" << world_size();

    const ArmRun run = run_arm(/*fft_ranks=*/3);
    EXPECT_EQ(run.fft_ranks, 3);
    EXPECT_EQ(run.arm, cpu::PppmMeshArm::BrickSubgroup)
        << "one rank holds no pencil, so this is the subgroup arm, got "
        << arm_label(run.arm);
}

// ── reduced energy and subgroup parity ─────────────────────────────────────

// Every rank — at world 4 including the one without pencils (fft_ranks 3) —
// must see the same reduced energy. Reduce before any EXPECT so a one-rank
// failure cannot strand the others in a collective.
TEST(KSpacePPPM, ComputeLeavesSameReducedEnergyOnEveryRank) {
    if (!arm_case_enabled(2) && !arm_case_enabled(4))
        GTEST_SKIP() << "2- or 4-rank specific; got world_size="
                     << world_size();

    const bool subgroup = world_size() == 4;
    const ArmRun run = run_arm(/*fft_ranks=*/subgroup ? 3 : 0);
    double e_min = run.energy, e_max = run.energy;
    MPI_Allreduce(MPI_IN_PLACE, &e_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &e_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (subgroup)
        EXPECT_EQ(run.arm, cpu::PppmMeshArm::BrickSubgroup)
            << "fft_ranks=3 is not the subgroup arm: " << arm_label(run.arm);
    EXPECT_NEAR(e_min, e_max,
                kRankAgreeRel * std::max(1.0, std::fabs(run.energy)))
        << "ranks disagree on the reduced energy (missing/duplicated reduce, "
           "or non-member rank left out?)";
}

TEST(KSpacePPPM, ComputeSubgroupArmEnergyMatchesWorldArm) {
    if (!arm_case_enabled(4))
        GTEST_SKIP() << "4-rank specific; got world_size=" << world_size();

    const ArmRun subgroup = run_arm(/*fft_ranks=*/3);
    // Energy is a functional of the Hamiltonian, so only the summation
    // order may differ between the two pencil layouts.
    const ArmRun world = run_arm(/*fft_ranks=*/4);

    const double rel = std::fabs(subgroup.energy - world.energy)
                       / std::max(1.0, std::fabs(world.energy));
    EXPECT_LT(rel, kEnergyRel)
        << "subgroup FFT changed the energy: subgroup=" << subgroup.energy
        << " world=" << world.energy << " rel=" << rel;
    // Anti-false-green: without these an implementation that silently stays on
    // the world arm would pass the parity comparison trivially.
    EXPECT_EQ(subgroup.arm, cpu::PppmMeshArm::BrickSubgroup)
        << "fft_ranks=3 is not the subgroup arm: " << arm_label(subgroup.arm);
    EXPECT_EQ(world.arm, cpu::PppmMeshArm::BrickWorld)
        << "pinned fft_ranks=4 is not the world arm: " << arm_label(world.arm);
}

TEST(KSpacePPPM, ComputeSubgroupArmForcesMatchWorldArm) {
    if (!arm_case_enabled(4))
        GTEST_SKIP() << "4-rank specific; got world_size=" << world_size();

    const ArmRun subgroup = run_arm(/*fft_ranks=*/3);
    const ArmRun world = run_arm(/*fft_ranks=*/4);
    // Anti-false-green (every rank, before the root-only comparison).
    EXPECT_EQ(subgroup.arm, cpu::PppmMeshArm::BrickSubgroup)
        << "fft_ranks=3 is not the subgroup arm: " << arm_label(subgroup.arm);

    if (world_rank() != 0)
        return;
    ASSERT_EQ(subgroup.gathered.n_total, kNAtoms)
        << "each atom must be owned exactly once";
    ASSERT_EQ(world.gathered.n_total, kNAtoms);

    // Both gathers are tag-ordered, so index i is the same atom in both.
    double fmax = 0.0;
    double dmax = 0.0;
    for (int i = 0; i < kNAtoms; ++i) {
        ASSERT_EQ(subgroup.gathered.tag[static_cast<std::size_t>(i)],
                  world.gathered.tag[static_cast<std::size_t>(i)]);
        const std::size_t k = static_cast<std::size_t>(i);
        fmax =
            std::max(fmax, std::max(std::fabs(world.gathered.fx[k]),
                                    std::max(std::fabs(world.gathered.fy[k]),
                                             std::fabs(world.gathered.fz[k]))));
        dmax = std::max(
            dmax,
            std::max(std::fabs(subgroup.gathered.fx[k] - world.gathered.fx[k]),
                     std::max(std::fabs(subgroup.gathered.fy[k]
                                        - world.gathered.fy[k]),
                              std::fabs(subgroup.gathered.fz[k]
                                        - world.gathered.fz[k]))));
    }
    // The sites are deliberately off-symmetry, so a zero force field would
    // mean the mesh path never ran and the comparison below is vacuous.
    ASSERT_GT(fmax, 1e-3) << "reciprocal forces vanished; parity is vacuous";
    EXPECT_LT(dmax, kForceAbs)
        << "subgroup FFT changed the forces: max|ΔF| = " << dmax << " eV/Å";
}

// ── brick arms against the replicated arm, odd and even orders ─────────────

TEST(KSpacePPPM, ComputeBrickArmsMatchReplicatedForOddAndEvenOrders) {
    if (!arm_case_enabled(2) && !arm_case_enabled(4))
        GTEST_SKIP() << "2- or 4-rank specific; got "
                        "world_size="
                     << world_size();
    struct AllreduceEnv {
        bool present = std::getenv("ATV_PPPM_ALLREDUCE") != nullptr;
        std::string value = present ? std::getenv("ATV_PPPM_ALLREDUCE") : "";
        ~AllreduceEnv() {
            if (present)
                setenv("ATV_PPPM_ALLREDUCE", value.c_str(), 1);
            else
                unsetenv("ATV_PPPM_ALLREDUCE");
        }
    } restore;
    for (int order : {3, 4, 5, 6, 7}) {
        SCOPED_TRACE("order " + std::to_string(order));
        unsetenv("ATV_PPPM_ALLREDUCE");
        const ArmRun brick = run_arm(/*fft_ranks=*/0, order);
        setenv("ATV_PPPM_ALLREDUCE", "1", 1);
        const ArmRun replicated = run_arm(/*fft_ranks=*/0, order);
        unsetenv("ATV_PPPM_ALLREDUCE");
        EXPECT_NE(brick.arm, cpu::PppmMeshArm::Replicated)
            << "the default multi-rank arm must be a brick arm";
        EXPECT_EQ(replicated.arm, cpu::PppmMeshArm::Replicated);
        EXPECT_NEAR(brick.energy, replicated.energy,
                    kEnergyRel * std::max(1.0, std::fabs(replicated.energy)));
        if (world_rank() != 0)
            continue;
        // Root-only checks stay non-fatal: the other ranks go on to the next
        // order's collectives, so leaving the loop here would deadlock.
        EXPECT_EQ(brick.gathered.n_total, kNAtoms);
        EXPECT_EQ(replicated.gathered.n_total, kNAtoms);
        if (brick.gathered.n_total != kNAtoms
            || replicated.gathered.n_total != kNAtoms)
            continue;
        double fmax = 0.0, dmax = 0.0;
        for (int i = 0; i < kNAtoms; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            EXPECT_EQ(brick.gathered.tag[k], replicated.gathered.tag[k]);
            const double r[3] = {replicated.gathered.fx[k],
                                 replicated.gathered.fy[k],
                                 replicated.gathered.fz[k]};
            const double b[3] = {brick.gathered.fx[k], brick.gathered.fy[k],
                                 brick.gathered.fz[k]};
            for (int d = 0; d < 3; ++d) {
                fmax = std::max(fmax, std::fabs(r[d]));
                dmax = std::max(dmax, std::fabs(b[d] - r[d]));
            }
        }
        EXPECT_GT(fmax, 1e-3) << "reciprocal forces vanished; parity vacuous";
        EXPECT_LT(dmax, kForceAbs)
            << "brick arm changed the forces: max|ΔF| = " << dmax << " eV/Å";
    }
}

// ── ghost depth: LAMMPS set_distance(0.5·skin) ─────────────────────────────

namespace {

constexpr double kDriftSpacing = 1.0; ///< mesh spacing [Å] → K = 18
constexpr double kDriftCutoff = 3.0;  ///< real-space cutoff [Å]
constexpr double kDriftSkin = 5.0;    ///< skin [Å]: owned drift up to 2.5 Å
constexpr double kDriftStart = 8.85;  ///< [Å], 0.15 Å inside the 9 Å cut
constexpr double kDriftStep = 2.3;    ///< displacement in one step [Å]
constexpr double kDriftDt = 0.001;    ///< time step [ps]

/// @brief One MD step in which site 0 crosses a subdomain cut by 2.15 Å
/// (2.15 mesh cells) without reneighbouring (2.3 Å < skin/2 = 2.5 Å,
/// delay 0, check yes); the step's forces are taken at the displaced
/// position.
ArmRun run_drift(int axis, int order) {
    cpu::Frame frame = make_charges();
    StorageReal* r[3] = {frame.span(ATV::kAtom_x), frame.span(ATV::kAtom_y),
                         frame.span(ATV::kAtom_z)};
    StorageReal* v[3] = {frame.span(ATV::kAtom_vx), frame.span(ATV::kAtom_vy),
                         frame.span(ATV::kAtom_vz)};
    r[axis][0] = kDriftStart;
    v[axis][0] = kDriftStep / kDriftDt; // [Å/ps]
    cpu::KSpacePPPM kspace{kAlpha, kDriftSpacing, order};
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_integrator(cpu::md::VelocityVerlet{kDriftDt});
    sim.set_neighbor(cpu::md::NeighborList<>{kDriftCutoff, kDriftSkin,
                                             /*every=*/1, /*delay=*/0,
                                             /*check=*/true});
    sim.on(md::Phase::force).add(cpu::CoulLong{kAlpha, kDriftCutoff});
    sim.set_evaluator_ref(kspace);
    sim.build();
    sim.run(frame, 1);
    ArmRun out;
    out.energy = frame.meta.get(ATV::kEnergy);
    out.arm = kspace.mesh_arm();
    auto dd = sim.release_dd();
    if (dd != nullptr)
        out.gathered = cpu::md::mpi::gather_to_root(frame, *dd);
    return out;
}

/// @brief First axis the default decomposition cuts (dims > 1), or -1.
int cut_axis() {
    cpu::Frame frame = make_charges();
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_integrator(cpu::md::VelocityVerlet{0.0});
    sim.set_neighbor(cpu::md::NeighborList<>{kDriftCutoff, kDriftSkin});
    sim.on(md::Phase::force).add(cpu::CoulLong{kAlpha, kDriftCutoff});
    sim.set_evaluator(cpu::KSpacePPPM{kAlpha, kDriftSpacing, kOrder});
    sim.build();
    sim.run(frame, 1);
    auto dd = sim.release_dd();
    if (dd == nullptr)
        return -1;
    for (int d = 0; d < 3; ++d)
        if (dd->dims[d] > 1)
            return d;
    return -1;
}

} // namespace

TEST(KSpacePPPM, ComputeUsesSkinGhostsForAtomDriftingPastItsCut) {
    if (!arm_case_enabled(2) && !arm_case_enabled(4))
        GTEST_SKIP() << "2- or 4-rank specific; got "
                        "world_size="
                     << world_size();
    const int axis = cut_axis();
    ASSERT_GE(axis, 0) << "no cut axis in a multi-rank decomposition";
    // The first cut of 2 or 4 ranks sits at kBoxL/2 on that axis.
    ASSERT_GT(kDriftStart + kDriftStep - 0.5 * kBoxL, 2.0 * kDriftSpacing);
    ASSERT_LT(kDriftStep, 0.5 * kDriftSkin);
    struct AllreduceEnv {
        bool present = std::getenv("ATV_PPPM_ALLREDUCE") != nullptr;
        std::string value = present ? std::getenv("ATV_PPPM_ALLREDUCE") : "";
        ~AllreduceEnv() {
            if (present)
                setenv("ATV_PPPM_ALLREDUCE", value.c_str(), 1);
            else
                unsetenv("ATV_PPPM_ALLREDUCE");
        }
    } restore;
    for (int order : {5, 6}) {
        SCOPED_TRACE("order " + std::to_string(order));
        unsetenv("ATV_PPPM_ALLREDUCE");
        // A one-cell ghost margin threw "maps to mesh cells outside this
        // rank's ghost-extended brick" here.
        ArmRun brick;
        ASSERT_NO_THROW(brick = run_drift(axis, order));
        setenv("ATV_PPPM_ALLREDUCE", "1", 1);
        const ArmRun replicated = run_drift(axis, order);
        unsetenv("ATV_PPPM_ALLREDUCE");
        EXPECT_NE(brick.arm, cpu::PppmMeshArm::Replicated);
        EXPECT_NEAR(brick.energy, replicated.energy,
                    kEnergyRel * std::max(1.0, std::fabs(replicated.energy)));
        if (world_rank() != 0)
            continue;
        EXPECT_EQ(brick.gathered.n_total, kNAtoms);
        EXPECT_EQ(replicated.gathered.n_total, kNAtoms);
        if (brick.gathered.n_total != kNAtoms
            || replicated.gathered.n_total != kNAtoms)
            continue; // non-fatal: other ranks are in the next collectives
        double dmax = 0.0, fmax = 0.0;
        for (int i = 0; i < kNAtoms; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            EXPECT_EQ(brick.gathered.tag[k], replicated.gathered.tag[k]);
            const double rf[3] = {replicated.gathered.fx[k],
                                  replicated.gathered.fy[k],
                                  replicated.gathered.fz[k]};
            const double bf[3] = {brick.gathered.fx[k], brick.gathered.fy[k],
                                  brick.gathered.fz[k]};
            for (int d = 0; d < 3; ++d) {
                fmax = std::max(fmax, std::fabs(rf[d]));
                dmax = std::max(dmax, std::fabs(bf[d] - rf[d]));
            }
        }
        EXPECT_GT(fmax, 1e-3);
        EXPECT_LT(dmax, kForceAbs);
    }
}

TEST(KSpacePPPM, ComputeThrowsOnEveryRankForOutOfRangeAtom) {
    if (!arm_case_enabled(2) && !arm_case_enabled(4))
        GTEST_SKIP() << "2- or 4-rank specific; got "
                        "world_size="
                     << world_size();
    const int axis = cut_axis();
    ASSERT_GE(axis, 0) << "no cut axis in a multi-rank decomposition";
    // A 0.2 Å skin gives 0.1 Å of ghost cells beyond the cut, and the
    // neighbor list never rebuilds, so the 2.3 Å step leaves the owning
    // rank's brick. Only that rank detects it; every rank must throw
    // rather than wait in the next mesh collective.
    cpu::Frame frame = make_charges();
    StorageReal* r[3] = {frame.span(ATV::kAtom_x), frame.span(ATV::kAtom_y),
                         frame.span(ATV::kAtom_z)};
    StorageReal* v[3] = {frame.span(ATV::kAtom_vx), frame.span(ATV::kAtom_vy),
                         frame.span(ATV::kAtom_vz)};
    r[axis][0] = kDriftStart;
    v[axis][0] = kDriftStep / kDriftDt; // [Å/ps]
    cpu::KSpacePPPM kspace{kAlpha, kDriftSpacing, kOrder};
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_integrator(cpu::md::VelocityVerlet{kDriftDt});
    sim.set_neighbor(cpu::md::NeighborList<>{kDriftCutoff, /*skin=*/0.2,
                                             /*every=*/1000, /*delay=*/0,
                                             /*check=*/false});
    sim.on(md::Phase::force).add(cpu::CoulLong{kAlpha, kDriftCutoff});
    sim.set_evaluator_ref(kspace);
    sim.build();
    EXPECT_THROW(sim.run(frame, 1), std::runtime_error);
}
