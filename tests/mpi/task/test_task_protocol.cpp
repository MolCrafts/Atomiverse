/// @file tests/mpi/task/test_task_protocol.cpp
/// @brief Multi-rank tests of the cpu::task RUN_TASK/SHUTDOWN protocol
///        (`TaskDispatcher`, `WorkerLoop`) — TaskDispatcher on
///        rank 0, WorkerLoop on ranks > 0.
///
/// Launched under `mpirun -n N`. Runs at N=1, 2, 4 per CTest config.
///
/// Session shape: every TEST is one complete "task(s) → SHUTDOWN"
/// session, coordinated by rank branches INSIDE the test body —
/// rank 0 constructs a TaskDispatcher and dispatches, ranks > 0 construct a
/// WorkerLoop and block in run() until rank 0 broadcasts SHUTDOWN. Every
/// collective is entered by every rank in the same order (lockstep), so no
/// scenario can deadlock a passing binary; the bad-TaskSpec scenario pins
/// exactly the lockstep-preserving error path.
///
/// Reference tiering for the physics equivalence (a, c, e): the protocol
/// result must equal the SAME TaskSpec run directly (no protocol) through
/// TaskMaterializer on every rank — under MPI the direct run decomposes the
/// identical full-replica frame exactly like the protocol's post-broadcast
/// path, so typed Frame energy metadata (globally reduced by mpi::Reduce
/// at end_of_step) is comparable on rank 0 WITHOUT a second gather. Per-atom
/// trajectories are only whole on a single rank, so:
///   - every N:  energy relative 1e-10; result-frame shape (n atoms, the
///     full tag set in ascending order); passive columns (mass, type,
///     charge, image, box) exact against the fixture — this pins the
///     charge+image gather;
///   - N == 1:   additionally positions/velocities per atom within 1e-10
///     (absolute) against the whole direct frame. NOT bitwise: the protocol
///     path is a different code path with identical physics.
/// OpenMP is pinned to 1 thread (test_task_materializer convention) so the
/// comparison sees no scheduler noise.
///
/// Verifies:
///   - (a) dispatched ~10-atom LJ MD task ≡ direct run
///   - (b) clean SHUTDOWN releases every worker, exit 0
///   - (c) two sequential tasks in one session, worker loop-back
///   - (e) materialize-failing TaskSpec → dispatch() throws on
///         rank 0, workers survive, next valid task succeeds
///   - (f) Minimize uses the same result/gather protocol shape
///   - wrong-side validating ctors
///
/// Not testable here: the MPI-uninitialized WorkerLoop ctor throw (this
/// binary's main initializes MPI before any test runs) — covered by the
/// non-MPI-build compile path, as in test_bcast_frame.cpp.

#include <gtest/gtest.h>

#include <mpi.h>

#include "mpi/world_size.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/task/task_materializer.h"
#include "atomiverse/cpu/task/task_protocol.h"
#include "atomiverse/cpu/task/task_spec.h"
#ifdef ATV_HAS_IO
#include "atomiverse/molpy.hpp"
#endif

using namespace ATV;
using namespace ATV::cpu::task;

namespace
{

// Pin OpenMP to one thread before any parallel region fires, so the
// direct-vs-protocol comparison sees identical force-reduction order
// (the test_task_materializer.cpp convention; setenv would be too late).
#ifdef _OPENMP
[[maybe_unused]] const bool kOmpPinned = [] {
    omp_set_num_threads(1);
    return true;
}();
#endif

int world_size()
{
    int s = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

int world_rank()
{
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

// ── LJ fixture (the test_task_materializer.cpp cluster, plus nonzero
//    charge/image so the gather's passive columns are actually pinned) ──

constexpr double kEps = 0.0104;  // [eV]
constexpr double kSigma = 3.4;   // [Å]
constexpr double kCutoff = 6.0;  // [Å]
constexpr double kSkin = 0.3;    // [Å]
constexpr double kDt = 0.001;    // [ps]
constexpr double kSpacing = 3.8; // [Å] ≈ 2^(1/6)·σ, near the LJ minimum
constexpr double kTinit = 10.0;  // [K]
constexpr unsigned kSeed = 42u;
constexpr int kNAtoms = 10;
constexpr int kNSteps = 5;

/// @brief Expected charge of fixture atom `i` [e] — nonzero, distinct, inert
///        under LJ MD (no coulomb style registered), so it must gather back
///        bit-exactly.
StorageReal fixture_charge(int i) { return StorageReal((i % 2 == 0 ? 1.0 : -1.0) * (0.1 + 0.01 * i)); }

/// @brief Expected image flag of fixture atom `i` on axis `d` — nonzero and
///        untouched by this run (all atoms stay > cutoff inside the 30 Å
///        box for 5 steps at 10 K, so nothing wraps).
ATV::ImageInt fixture_image(int i, int d) { return static_cast<ATV::ImageInt>((d + 1) * (i - 4)); }

/// @brief Deterministic 10-atom LJ cluster (two rows of five along x) in a
///        30 Å cubic box — literals only, so every construction on every
///        rank is bitwise identical. Tags stay at the grow() identity
///        default (tag(i) == i), giving a known full tag set {0..9}.
cpu::Frame make_lj_frame()
{
    cpu::Frame frame(kNAtoms);
    for (int i = 0; i < kNAtoms; ++i)
    {
        const int col = i % 5;
        const int row = i / 5;
        frame.span(ATV::kAtom_x)[i] = 8.0 + kSpacing * static_cast<double>(col);
        frame.span(ATV::kAtom_y)[i] = 10.0 + kSpacing * static_cast<double>(row);
        frame.span(ATV::kAtom_z)[i] = 15.0;
        frame.span(ATV::kAtom_mass)[i] = 39.948;
        frame.span(ATV::kAtom_type)[i] = 18;
        frame.span(ATV::kAtom_charge)[i] = fixture_charge(i);
        for (int d = 0; d < 3; ++d)
            frame.span(ATV::kAtom_image)(i, d) = fixture_image(i, d);
    }
    frame.box = ATV::cpu::Box::cubic(30.0);
    return frame;
}

/// @brief MD task in the fixture's units: LAMMPS `metal` (eV, Å, ps, amu, K).
MDTask make_md_task(std::vector<MDComponentEntry> entries)
{
    MDTask task{std::move(entries), kNSteps};
    task.units = ATV::units::Style::metal;
    return task;
}

/// @brief The valid MD TaskSpec every happy-path scenario dispatches:
///        NeighborList + PairLJCut explicit at force (distinct orders),
///        VelocityVerlet + InitVelocity via default bindings, 5 steps.
TaskSpec make_lj_spec()
{
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{kCutoff, kSkin}, MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff}, MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    entries.push_back(MDComponentEntry{InitVelocityParams{kTinit, kSeed}, std::nullopt});
    return TaskSpec(make_md_task(std::move(entries)));
}

/// @brief Minimal typed Minimize task used only to exercise orchestration:
///        one iteration, then return control metadata and gather owner rows.
TaskSpec make_minimize_spec()
{
    std::vector<MinimizeComponentEntry> entries;
    entries.push_back(
        MinimizeComponentEntry{NeighborListParams{kCutoff, kSkin}, MinimizeBinding{ATV::minimizer::Phase::force, -10}});
    entries.push_back(MinimizeComponentEntry{PairLJCutParams{kEps, kSigma, kCutoff},
                                             MinimizeBinding{ATV::minimizer::Phase::force, 0}});
    entries.push_back(MinimizeComponentEntry{LBFGSParams{5, 0.01, 1}, std::nullopt});
    MinimizeTask task{std::move(entries), 1, {}};
    task.units = ATV::units::Style::metal;
    return TaskSpec(std::move(task));
}

/// @brief Run `spec` directly (no protocol) on a fresh fixture frame. A
///        COLLECTIVE over every rank when world > 1 (the materializer's
///        Runtime decomposes MPI_COMM_WORLD exactly like the protocol's
///        post-broadcast execution path) — every rank must call this at the
///        same point. After it returns, `scalars` holds the globally
///        reduced values on EVERY rank.
cpu::Frame direct_reference_run(const TaskSpec& spec)
{
    cpu::Frame frame = make_lj_frame();
    TaskMaterializer mat(spec);
    mat.run(frame);
    return frame;
}

/// @brief |got - want| <= 1e-10 · |want| (relative; want must be nonzero —
///        callers assert non-vacuity separately).
void expect_energy_close(double got, double want)
{
    EXPECT_LE(std::abs(got - want), 1e-10 * std::abs(want)) << "got " << got << " want " << want;
}

/// @brief Rank-0 result-frame contract: n atoms, full tag set {0..9} in
///        ascending order (tag-ordered gather), passive columns (mass,
///        type, charge, image) exact against the fixture, box intact, and
///        energy within 1e-10 relative of the direct reference.
void expect_result_frame_contract(const cpu::Frame& result, const cpu::Frame& direct)
{
    ASSERT_EQ(result.nlocal(), kNAtoms);
    EXPECT_EQ(result.nghost(), 0);

    for (int i = 0; i < kNAtoms; ++i)
    {
        SCOPED_TRACE("atom row " + std::to_string(i));
        // Identity tags + tag-ordered contract ⇒ row i carries tag i.
        ASSERT_EQ(result.span(ATV::kAtom_tag)[i], TagInt(i));
        EXPECT_EQ(result.span(ATV::kAtom_mass)[i], StorageReal(39.948));
        EXPECT_EQ(result.span(ATV::kAtom_type)[i], 18);
        // Passive columns ride the gather exactly (LJ MD never touches charge or image).
        EXPECT_EQ(result.span(ATV::kAtom_charge)[i], fixture_charge(i));
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(result.span(ATV::kAtom_image)(i, d), fixture_image(i, d)) << "image axis " << d;
    }

    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            EXPECT_EQ(result.box.cell()(r, c), (r == c) ? 30.0 : 0.0) << "box(" << r << ", " << c << ")";

    // Globally reduced scalars, comparable on rank 0 without a second
    // gather (mpi::Reduce wrote the global values onto every rank's
    // direct-run frame at end_of_step).
    expect_energy_close(result.meta.get(ATV::kEnergy), direct.meta.get(ATV::kEnergy));
    expect_energy_close(result.meta.get(ATV::kKinetic), direct.meta.get(ATV::kKinetic));

    // Forces are part of the result schema; 5 steps near the LJ minimum
    // must leave SOME nonzero component (presence check — per-atom force
    // comparison at N > 1 would need a second gather).
    bool any_force = false;
    for (int i = 0; i < kNAtoms && !any_force; ++i)
        any_force = result.span(ATV::kAtom_fx)[i] != 0.0 || result.span(ATV::kAtom_fy)[i] != 0.0 ||
                    result.span(ATV::kAtom_fz)[i] != 0.0;
    EXPECT_TRUE(any_force) << "gathered result carries no forces";
}

/// @brief N == 1 deep comparison: the whole direct frame is on this rank,
///        so positions/velocities compare per atom within 1e-10 absolute
///        (same physics, different code path — NOT bitwise by contract).
///        The direct run leaves its rows in the engine's spatially sorted
///        order while the protocol result is tag-ordered, so rows are joined
///        by tag — the atom's identity — not by index.
void expect_trajectory_close_serial(const cpu::Frame& result, const cpu::Frame& direct)
{
    ASSERT_EQ(result.nlocal(), direct.nlocal());
    std::unordered_map<ATV::TagInt, int> direct_row;
    for (int j = 0; j < direct.nlocal(); ++j)
        direct_row[direct.span(ATV::kAtom_tag)[j]] = j;
    for (int i = 0; i < result.nlocal(); ++i)
    {
        const ATV::TagInt tag = result.span(ATV::kAtom_tag)[i];
        SCOPED_TRACE("tag " + std::to_string(tag));
        const auto it = direct_row.find(tag);
        ASSERT_NE(it, direct_row.end()) << "tag missing from the direct run";
        const int j = it->second;
        EXPECT_NEAR(result.span(ATV::kAtom_x)[i], direct.span(ATV::kAtom_x)[j], 1e-10);
        EXPECT_NEAR(result.span(ATV::kAtom_y)[i], direct.span(ATV::kAtom_y)[j], 1e-10);
        EXPECT_NEAR(result.span(ATV::kAtom_z)[i], direct.span(ATV::kAtom_z)[j], 1e-10);
        EXPECT_NEAR(result.span(ATV::kAtom_vx)[i], direct.span(ATV::kAtom_vx)[j], 1e-10);
        EXPECT_NEAR(result.span(ATV::kAtom_vy)[i], direct.span(ATV::kAtom_vy)[j], 1e-10);
        EXPECT_NEAR(result.span(ATV::kAtom_vz)[i], direct.span(ATV::kAtom_vz)[j], 1e-10);
    }
}

} // namespace

// ── Validating ctors: wrong side throws locally, BEFORE any collective ──────
//
// Every rank checks its own wrong-side construction: rank 0 may not be a
// WorkerLoop, ranks > 0 may not be a TaskDispatcher, nobody may pass
// MPI_COMM_NULL to WorkerLoop. The constructors make no collective call,
// so no rank enters a collective here and lockstep is trivially preserved.

TEST(WorkerLoop, ConstructorRejectsRankZeroAndNullCommunicator)
{
    if (world_rank() == 0)
    {
        EXPECT_THROW(WorkerLoop(MPI_COMM_WORLD), std::runtime_error) << "WorkerLoop on rank 0 must throw";
    }
    EXPECT_THROW(WorkerLoop(MPI_COMM_NULL), std::runtime_error) << "WorkerLoop with a null communicator must throw";
}

TEST(TaskDispatcher, ConstructorRejectsWorkerRankOnTwoOrFourRanks)
{
    ASSERT_TRUE(atv_test::world_size_is({2, 4}));
    if (world_rank() != 0)
    {
        EXPECT_THROW(TaskDispatcher(MPI_COMM_WORLD), std::runtime_error) << "TaskDispatcher off rank 0 must throw";
    }
}

// ── (a) Dispatch ≡ direct run ──────────────

TEST(TaskDispatcher, DispatchMdTaskMatchesDirectRun)
{
    const TaskSpec spec = make_lj_spec();

    // Reference first, OUTSIDE the session (collective across all ranks).
    const cpu::Frame direct = direct_reference_run(spec);
    ASSERT_NE(direct.meta.get(ATV::kEnergy), 0.0) << "fixture produced zero LJ energy — the equivalence check would "
                                                     "be vacuous";

    if (world_rank() == 0)
    {
        TaskDispatcher dispatcher(MPI_COMM_WORLD);
        DispatchResult dispatched = dispatcher.dispatch(spec, make_lj_frame());
        const cpu::Frame& result = dispatched.frame;

        EXPECT_EQ(dispatched.control.iterations, kNSteps);
        EXPECT_FALSE(dispatched.control.converged);
        EXPECT_TRUE(dispatched.control.stop_reason.empty());

        expect_result_frame_contract(result, direct);
        if (world_size() == 1)
            expect_trajectory_close_serial(result, direct);

        dispatcher.shutdown();
    }
    else
    {
        WorkerLoop worker(MPI_COMM_WORLD);
        EXPECT_NO_THROW(worker.run()); // one RUN_TASK, then SHUTDOWN releases it
    }
}

TEST(TaskDispatcher, DispatchBrownianPreservesTaggedVelocitiesAndAppliesDrift)
{
    if (world_rank() != 0)
    {
        WorkerLoop worker(MPI_COMM_WORLD);
        EXPECT_NO_THROW(worker.run());
        return;
    }

    TaskDispatcher dispatcher(MPI_COMM_WORLD);
    const auto run = [&](double field, BigInt steps) {
        auto frame = make_lj_frame();
        frame.span(kAtom_x)[0] = 14.5;
        frame.span(kAtom_x)[1] = 29.5;
        for (int i = 0; i < kNAtoms; ++i)
        {
            frame.span(kAtom_tag)[i] = kNAtoms - i;
            frame.span(kAtom_vx)[i] = i + 1;
            frame.span(kAtom_charge)[i] = 1;
        }
        MDTask task{{{NeighborListParams{2.5, 0.3}, std::nullopt},
                     {PairLJCutParams{0.0, 1.0, 2.5}, std::nullopt},
                     {BrownianParams{0.01, 0.125, 1.25, 0x123456789abcdef0ULL}, std::nullopt},
                     {FixEfieldParams{field, -0.5 * field, 0.0}, std::nullopt}},
                    steps};
        return dispatcher.dispatch(TaskSpec(std::move(task)), std::move(frame)).frame;
    };
    const auto unforced = run(0.0, 1);
    const auto driven = run(0.5, 1);
    // A unit x drift exceeds half the skin, forcing exchange before draw two.
    const auto crossing = run(1000.0, 1);
    const auto free_two = run(0.0, 2);
    const auto driven_two = run(1000.0, 2);
    dispatcher.shutdown();

    ASSERT_EQ(unforced.nlocal(), kNAtoms);
    ASSERT_EQ(driven.nlocal(), kNAtoms);
    ASSERT_EQ(crossing.nlocal(), kNAtoms);
    ASSERT_EQ(free_two.nlocal(), kNAtoms);
    ASSERT_EQ(driven_two.nlocal(), kNAtoms);
    EXPECT_EQ(driven.nghost(), 0);
    // Gather orders rows by tag. Tag kNAtoms starts just below the x = 15 cut.
    cpu::md::mpi::DomainDecomposition domain;
    domain.init_topology(MPI_COMM_WORLD, 30, 30, 30);
    const auto owner = [&](const cpu::Frame& frame) {
        constexpr int row = kNAtoms - 1;
        EXPECT_EQ(frame.span(kAtom_tag)[row], kNAtoms);
        return domain.owner_of(frame.span(kAtom_x)[row], frame.span(kAtom_y)[row], frame.span(kAtom_z)[row], frame.box);
    };
    EXPECT_EQ(owner(unforced), domain.owner_of(14.5, 10, 15, unforced.box));
    EXPECT_EQ(owner(crossing) != owner(unforced), world_size() > 1);
    EXPECT_EQ(crossing.span(kAtom_image)(kNAtoms - 2, 0), fixture_image(1, 0) + 1);

    // Equal noise at each tag leaves D F dt / T in reduced units.
    for (int i = 0; i < kNAtoms; ++i)
    {
        ASSERT_EQ(unforced.span(kAtom_tag)[i], i + 1);
        ASSERT_EQ(driven.span(kAtom_tag)[i], i + 1);
        EXPECT_EQ(driven.span(kAtom_vx)[i], kNAtoms - i);
        EXPECT_EQ(driven.span(kAtom_charge)[i], 1);
        EXPECT_EQ(driven.span(kAtom_mass)[i], StorageReal(39.948));
        EXPECT_EQ(driven.span(kAtom_fx)[i], 0.5);
        EXPECT_EQ(driven.span(kAtom_fy)[i], -0.25);
        EXPECT_EQ(driven.span(kAtom_fz)[i], 0.0);
        EXPECT_NEAR(driven.span(kAtom_x)[i] - unforced.span(kAtom_x)[i], 0.0005, 5e-12);
        EXPECT_NEAR(driven.span(kAtom_y)[i] - unforced.span(kAtom_y)[i], -0.00025, 2.5e-12);
        EXPECT_EQ(driven.span(kAtom_z)[i], unforced.span(kAtom_z)[i]);

        ASSERT_EQ(free_two.span(kAtom_tag)[i], i + 1);
        ASSERT_EQ(driven_two.span(kAtom_tag)[i], i + 1);
        // Subtract the two unwrapped displacements. The common starting point cancels.
        constexpr double drift[] = {2.0, -1.0, 0.0};
        int axis = 0;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto images = driven_two.span(kAtom_image)(i, axis) - free_two.span(kAtom_image)(i, axis);
            const double delta = driven_two.span(key)[i] - free_two.span(key)[i] + driven_two.box.length(axis) * images;
            EXPECT_NEAR(delta, drift[axis], 1e-12);
            ++axis;
        }
    }
}

// ── (b) Clean SHUTDOWN ──────────────────────────────────────────────
//
// A zero-task session: SHUTDOWN right after constructing the pair must
// release every worker's run() and let every rank fall
// through to MPI_Finalize in main (exit 0 is the binary completing; no
// destructor may issue an MPI call, or finalize would blow up).

TEST(TaskDispatcher, ShutdownReleasesEveryWorker)
{
    if (world_rank() == 0)
    {
        TaskDispatcher dispatcher(MPI_COMM_WORLD);
        EXPECT_NO_THROW(dispatcher.shutdown());
    }
    else
    {
        WorkerLoop worker(MPI_COMM_WORLD);
        EXPECT_NO_THROW(worker.run());
    }
}

// ── (g) The `*.mrec` recorder rides the task wire ──────────────────────────
//
// An MD task carrying `MrecRecorderParams` records on every rank count: each
// rank gathers its owned rows to rank 0 in tag order (the LAMMPS `dump`
// gather, `md::mpi::gather_for_root_io`) and only rank 0 writes. Rank 0's
// store must hold the initial state plus one frame per step (LAMMPS dump
// convention: steps 0…kNSteps) with the WHOLE system, tag-ordered, and its
// last frame must be the state the dispatcher gathered back.
#ifdef ATV_HAS_IO
TEST(TaskDispatcher, DispatchMdTaskWithRecorderWritesWholeSystemOnRankZero)
{
    const std::string path =
        (std::filesystem::temp_directory_path() / ("atv_mpi_task_mrec_n" + std::to_string(world_size()) + ".mrec"))
            .string();
    if (world_rank() == 0)
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    std::vector<MDComponentEntry> entries = make_lj_spec().md().entries;
    entries.push_back(MDComponentEntry{MrecRecorderParams{path, /*every=*/1, 0, /*durable=*/false}, std::nullopt});
    const TaskSpec spec(make_md_task(std::move(entries)));

    if (world_rank() == 0)
    {
        TaskDispatcher dispatcher(MPI_COMM_WORLD);
        DispatchResult dispatched = dispatcher.dispatch(spec, make_lj_frame());
        dispatcher.shutdown();
        const cpu::Frame& result = dispatched.frame;
        ASSERT_EQ(result.nlocal(), kNAtoms);

        for (std::uint64_t f = 0; f <= static_cast<std::uint64_t>(kNSteps); ++f)
        {
            SCOPED_TRACE("frame " + std::to_string(f));
            auto fr = molrs::read_mrec_trajectory_frame({path.data(), path.size()}, f);
            auto tag = molrs::frame_column_i32(*fr, "atoms", "tag");
            ASSERT_EQ(tag.size(), static_cast<std::size_t>(kNAtoms)) << "rank 0 must write every rank's atoms";
            for (int i = 0; i < kNAtoms; ++i)
                EXPECT_EQ(tag[static_cast<std::size_t>(i)], i);
            auto mass = molrs::frame_column_f64(*fr, "atoms", "mass");
            for (double m : mass)
                EXPECT_DOUBLE_EQ(m, 39.948);
        }
        EXPECT_THROW(
            molrs::read_mrec_trajectory_frame({path.data(), path.size()}, static_cast<std::uint64_t>(kNSteps + 1)),
            std::exception);
        // The last recorded step is the end of the run: the gathered state.
        auto last = molrs::read_mrec_trajectory_frame({path.data(), path.size()}, static_cast<std::uint64_t>(kNSteps));
        auto x = molrs::frame_column_f64(*last, "atoms", "x");
        auto vx = molrs::frame_column_f64(*last, "atoms", "vx");
        for (int i = 0; i < kNAtoms; ++i)
        {
            EXPECT_NEAR(x[static_cast<std::size_t>(i)], result.span(ATV::kAtom_x)[i], 1e-12);
            EXPECT_NEAR(vx[static_cast<std::size_t>(i)], result.span(ATV::kAtom_vx)[i], 1e-12);
        }
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    else
    {
        WorkerLoop worker(MPI_COMM_WORLD);
        EXPECT_NO_THROW(worker.run());
    }
}
#endif

// ── (f) A second staged task reuses the protocol without MD erasure ────

TEST(TaskDispatcher, DispatchMinimizeTaskReturnsControlAndGatheredFrame)
{
    const TaskSpec spec = make_minimize_spec();

    if (world_rank() == 0)
    {
        TaskDispatcher dispatcher(MPI_COMM_WORLD);
        DispatchResult result = dispatcher.dispatch(spec, make_lj_frame());

        // Structural contract only: one typed loop iteration ran and the DD
        // owner rows were gathered through the same result envelope as MD.
        EXPECT_EQ(result.control.iterations, 1);
        ASSERT_EQ(result.frame.nlocal(), kNAtoms);
        for (int i = 0; i < kNAtoms; ++i)
            EXPECT_EQ(result.frame.span(ATV::kAtom_tag)[i], TagInt(i));

        dispatcher.shutdown();
    }
    else
    {
        WorkerLoop worker(MPI_COMM_WORLD);
        EXPECT_NO_THROW(worker.run());
    }
}

// ── (c) Two sequential tasks in one session ─────────────────────────
//
// Workers must loop back to the blocking Bcast after the first RUN_TASK.
// Each dispatch starts from a fresh copy of the same initial frame with the
// same seed, so both must match the direct reference — and, having executed
// the identical code path twice in one process (OpenMP pinned to 1 thread,
// fixed MPI reduction topology), they must also agree with each other
// bitwise.

TEST(TaskDispatcher, DispatchTwiceInOneSessionMatchesBitwise)
{
    const TaskSpec spec = make_lj_spec();

    const cpu::Frame direct = direct_reference_run(spec);
    ASSERT_NE(direct.meta.get(ATV::kEnergy), 0.0);

    if (world_rank() == 0)
    {
        TaskDispatcher dispatcher(MPI_COMM_WORLD);
        DispatchResult first_result = dispatcher.dispatch(spec, make_lj_frame());
        DispatchResult second_result = dispatcher.dispatch(spec, make_lj_frame());
        const cpu::Frame& first = first_result.frame;
        const cpu::Frame& second = second_result.frame;

        expect_result_frame_contract(first, direct);
        expect_result_frame_contract(second, direct);

        // Same-process determinism: dispatch #2 is dispatch #1 replayed.
        EXPECT_EQ(first.meta.get(ATV::kEnergy), second.meta.get(ATV::kEnergy));
        ASSERT_EQ(first.nlocal(), second.nlocal());
        for (int i = 0; i < first.nlocal(); ++i)
        {
            SCOPED_TRACE("atom " + std::to_string(i));
            EXPECT_EQ(first.span(ATV::kAtom_x)[i], second.span(ATV::kAtom_x)[i]);
            EXPECT_EQ(first.span(ATV::kAtom_y)[i], second.span(ATV::kAtom_y)[i]);
            EXPECT_EQ(first.span(ATV::kAtom_z)[i], second.span(ATV::kAtom_z)[i]);
            EXPECT_EQ(first.span(ATV::kAtom_vx)[i], second.span(ATV::kAtom_vx)[i]);
            EXPECT_EQ(first.span(ATV::kAtom_vy)[i], second.span(ATV::kAtom_vy)[i]);
            EXPECT_EQ(first.span(ATV::kAtom_vz)[i], second.span(ATV::kAtom_vz)[i]);
        }

        dispatcher.shutdown();
    }
    else
    {
        WorkerLoop worker(MPI_COMM_WORLD);
        EXPECT_NO_THROW(worker.run()); // two RUN_TASKs, then SHUTDOWN
    }
}

// ── (e) Bad TaskSpec propagates, session survives ───────────────────
//
// The bad spec is VALID at TaskSpec construction (integrator only, n_steps
// fine) but fails materialization deterministically on every rank:
// MD::build's validate_components rejects a pipeline with no
// Capability::Force component. The setup-status allreduce must convert
// every rank's local failure into a synchronized skip of run/gather:
// dispatch() throws on rank 0, workers absorb the task-level failure and
// loop back, and the SAME session then executes a valid task correctly.

TEST(TaskDispatcher, DispatchPropagatesMaterializeFailureAndSessionSurvives)
{
    std::vector<MDComponentEntry> bad_entries;
    bad_entries.push_back(MDComponentEntry{VelocityVerletParams{kDt}, std::nullopt});
    const TaskSpec bad_spec(make_md_task(std::move(bad_entries)));

    // Determinism prerequisite, same point on every rank: this spec fails
    // to materialize locally (the failure dispatch() must propagate).
    EXPECT_THROW(TaskMaterializer{bad_spec}, std::runtime_error);

    const TaskSpec good_spec = make_lj_spec();
    const cpu::Frame direct = direct_reference_run(good_spec);
    ASSERT_NE(direct.meta.get(ATV::kEnergy), 0.0);

    if (world_rank() == 0)
    {
        TaskDispatcher dispatcher(MPI_COMM_WORLD);

        EXPECT_THROW(dispatcher.dispatch(bad_spec, make_lj_frame()), std::runtime_error);

        // The session survives the task-level failure: the very next
        // dispatch must produce the correct physics.
        DispatchResult result = dispatcher.dispatch(good_spec, make_lj_frame());
        expect_result_frame_contract(result.frame, direct);
        EXPECT_EQ(result.control.iterations, kNSteps);

        dispatcher.shutdown();
    }
    else
    {
        WorkerLoop worker(MPI_COMM_WORLD);
        // run() must NOT throw on the bad task (task-level failures loop
        // back; only protocol-level corruption is fatal) and must return
        // cleanly on SHUTDOWN after serving the valid task.
        EXPECT_NO_THROW(worker.run());
    }
}
