/// @file tests/mpi/communication/test_comm_brick.cpp
/// @brief Multi-rank tests of `cpu::comm::CommBrick` (borders / reverse_comm /
///        forward_comm / exchange).
///
/// Run at N=1, 2 and 8. The ATV_FORCE_DIMS=2,1,1 goldens need exactly two
/// ranks; the plugin-column wire, ghost-image and reverse-conservation tests
/// run on any N > 1 (a 4x4x4 grid in a 10 Å box, 2 Å shell); the exchange
/// no-op test is the world-size-1 degrade; the serial-on-replica test runs at
/// every count (with N > 1 the replica has MPI peers but must not use them).
/// No MD.run.
///
/// Plugin columns reach the wire through a published `GhostContract`
/// (comm-maint-09-schema), declared here by `publish_wire` in place of a
/// mounted component.
///
/// Serial (mpi_size==1) ghost counts for the 8-atom cube live in
/// tests/cpu/communication/test_comm_brick.cpp.

#include <gtest/gtest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/communication/comm_brick.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace {

int world_size() {
    int s = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

int world_rank() {
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

struct ForcedDims {
    explicit ForcedDims(const char* grid) {
        ::setenv("ATV_FORCE_DIMS", grid, 1);
    }
    ~ForcedDims() { ::unsetenv("ATV_FORCE_DIMS"); }
};

cpu::Frame make_8_atom_cube() {
    cpu::Frame frame(8);
    int idx = 0;
    for (int ix = 0; ix < 2; ++ix)
        for (int iy = 0; iy < 2; ++iy)
            for (int iz = 0; iz < 2; ++iz) {
                frame.span(kAtom_x)[idx] =
                    (static_cast<double>(ix) + 0.5) * 10.0;
                frame.span(kAtom_y)[idx] =
                    (static_cast<double>(iy) + 0.5) * 10.0;
                frame.span(kAtom_z)[idx] =
                    (static_cast<double>(iz) + 0.5) * 10.0;
                frame.span(kAtom_mass)[idx] = 1.0;
                ++idx;
            }
    frame.box = cpu::Box::cubic(20.0);
    return frame;
}

/// 4 atoms in a triclinic 20 Å cell, two per fractional-x half, placed near
/// the fractional y faces so that a 2 Å shell builds only local y images.
cpu::Frame make_triclinic_pairs() {
    cpu::Frame frame(4);
    Mat3 cell = Mat3::diagonal(20.0, 20.0, 20.0);
    cell(0, 1) = 6.0;
    cell(1, 0) = 2.0;
    cell(2, 1) = -3.0;
    frame.box.set_cell(cell);
    for (int i = 0; i < 4; ++i) {
        const Vec3 point = frame.box.to_cartesian(
            {(i / 2) == 0 ? 0.25 : 0.75, (i % 2) == 0 ? 0.05 : 0.95, 0.5});
        frame.span(kAtom_x)[i] = point[0];
        frame.span(kAtom_y)[i] = point[1];
        frame.span(kAtom_z)[i] = point[2];
        frame.span(kAtom_tag)[i] = i + 1;
    }
    return frame;
}

/// Borders of the triclinic pairs on a 2,1,1 brick with a 2 Å shell.
/// Asserts the partition preconditions (two owners per rank, fractional cut).
void triclinic_borders(cpu::Runtime& backend, cpu::Frame& frame) {
    const int rank = world_rank();
    backend.init();
    backend.set_frame(frame);
    auto* dd = backend.context().md.dd;
    auto* comm = backend.context().md.comm;
    ASSERT_EQ(frame.nlocal(), 2);
    EXPECT_NEAR(dd->sublo[0], 0.5 * rank, 1e-15);
    for (int i = 0; i < frame.nlocal(); ++i)
        EXPECT_EQ(dd->owner_of(frame.span(kAtom_x)[i], frame.span(kAtom_y)[i],
                               frame.span(kAtom_z)[i], frame.box),
                  rank);
    cpu::LaunchContext ctx{backend.context(), frame, 0, 0};
    comm->set_ghost_cutoff(2.0);
    comm->setup(ctx);
    comm->borders(ctx);
}

const ColKey<StorageReal> kMigrationAux{"atoms", "migration_aux",
                                        kDynamicFieldId, ColDType::Storage};

// 8 atoms uniformly spaced along x for a 1D-like setup with 2 ranks
// along x. The y, z positions are arbitrary but all in [0, box_len).
cpu::Frame make_chain_frame(double box_len, int n_atoms) {
    cpu::Frame frame(n_atoms);
    const double dx = box_len / static_cast<double>(n_atoms);
    for (int i = 0; i < n_atoms; ++i) {
        frame.span(ATV::kAtom_x)[i] = (i + 0.5) * dx;
        frame.span(ATV::kAtom_y)[i] = box_len * 0.5;
        frame.span(ATV::kAtom_z)[i] = box_len * 0.5;
        frame.span(ATV::kAtom_mass)[i] = 1.0;
        frame.span(ATV::kAtom_type)[i] = 0;
        frame.span(ATV::kAtom_vx)[i] = 0.0;
        frame.span(ATV::kAtom_vy)[i] = 0.0;
        frame.span(ATV::kAtom_vz)[i] = 0.0;
    }
    frame.box = ATV::cpu::Box::cubic(box_len);
    return frame;
}

/// @brief Publish a border/reverse schema naming a plugin runtime column.
///
/// Under the schema-driven wire a column travels because something asked
/// for it. A test that drives `CommBrick` directly has no mounted component
/// to declare on its behalf, so it plays that part here. Declares the base
/// set plus whichever plugin columns THIS frame actually carries.
ATV::GhostContract publish_wire(const cpu::Frame& frame) {
    ATV::GhostContract out;
    out.declare(ATV::base_fields::kEngine);
    if (frame.has("atoms", "halo_aux")) {
        // Mutated between `forward_comm` calls, so it must be current every
        // step. One declaration; the compile step decides that means border +
        // refresh.
        static constexpr std::array aux = {ATV::GhostField::read_each_step(
            "halo_aux", ColDType::Storage, 2, "test plugin")};
        out.declare(aux);
    }
    if (frame.has("atoms", "ghost_speed")) {
        // The DPD shape: one more SCALAR read at step freshness, which keeps
        // the whole wire field-major.
        static constexpr std::array speed = {ATV::GhostField::read_each_step(
            "ghost_speed", ColDType::Storage, 1, "test plugin")};
        out.declare(speed);
    }
    if (frame.has("atoms", "halo_reverse_aux")) {
        static constexpr std::array rev = {ATV::GhostField::reduce_to_owner(
            "halo_reverse_aux", ColDType::Acc, 2, "test plugin")};
        out.declare(rev);
    }
    return out;
}

const ColKey<StorageReal> kHaloAux{"atoms", "halo_aux", kDynamicFieldId,
                                   ColDType::Storage};
const ColKey<StorageReal> kHaloReverseAux{"atoms", "halo_reverse_aux",
                                          kDynamicFieldId, ColDType::Storage};
const ColKey<StorageReal> kGhostSpeed{"atoms", "ghost_speed", kDynamicFieldId,
                                      ColDType::Storage};

cpu::Frame make_uniform_grid(int n_per_side, double box_len) {
    const int n = n_per_side * n_per_side * n_per_side;
    cpu::Frame frame(n);
    const double step = box_len / static_cast<double>(n_per_side);
    int idx = 0;
    for (int ix = 0; ix < n_per_side; ++ix)
        for (int iy = 0; iy < n_per_side; ++iy)
            for (int iz = 0; iz < n_per_side; ++iz) {
                frame.span(ATV::kAtom_x)[idx] =
                    (static_cast<double>(ix) + 0.5) * step;
                frame.span(ATV::kAtom_y)[idx] =
                    (static_cast<double>(iy) + 0.5) * step;
                frame.span(ATV::kAtom_z)[idx] =
                    (static_cast<double>(iz) + 0.5) * step;
                frame.span(ATV::kAtom_mass)[idx] = 1.0;
                ++idx;
            }
    frame.box = ATV::cpu::Box::cubic(box_len);
    return frame;
}

/// @brief 64 atoms on a 4x4x4 grid in a 10 Å box carrying one plugin
///        exchange column `column` of width `cols`, tags `tag_base + i`.
///        The test seeds owner values, then `borders()` binds the frame,
///        publishes the wire and runs setup + borders at a 2 Å shell.
class PluginColumnHalo {
  public:
    PluginColumnHalo(const char* column, int cols, TagInt tag_base)
        : frame(make_uniform_grid(4, 10.0)), tag_base_(tag_base) {
        frame.block("atoms").insert(
            column,
            cpu::ColumnSpec{ColDType::Storage, cols, ColGroup::Core, 0,
                            kColMigrate | kColExchange, kDynamicFieldId});
        for (int i = 0; i < frame.nlocal(); ++i)
            frame.span(kAtom_tag)[i] = tag_base_ + TagInt(i);
    }
    ~PluginColumnHalo() { backend.shutdown(); }

    void borders() {
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, frame.nlocal());
        backend.init();
        backend.set_frame(frame);
        backend.context().md.comm->set_ghost_cutoff(2.0);
        wires = publish_wire(frame);
        backend.context().md.ghost = &wires;
        cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
        backend.context().md.comm->setup(lctx);
        backend.context().md.comm->borders(lctx);
    }

    void forward_comm() {
        cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
        backend.context().md.comm->forward_comm(lctx);
    }

    /// Owner index (0..63) a ghost row was copied from.
    int source(int row) const {
        return static_cast<int>(frame.span(kAtom_tag)[row] - tag_base_);
    }

    cpu::Frame frame;
    cpu::Runtime backend;
    ATV::GhostContract wires;

  private:
    TagInt tag_base_;
};

#if defined(ATV_ID_BIGBIG)
constexpr TagInt kWideTagBase = TagInt{9007199254740993LL};
#else
constexpr TagInt kWideTagBase = TagInt{700000003};
#endif

/// Seed `halo_aux` (2 components, row-major wire arm) on the owners.
void seed_halo_aux(cpu::Frame& frame) {
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(kHaloAux)(i, 0) = StorageReal(100 + i);
        frame.span(kHaloAux)(i, 1) = StorageReal(-200 - i);
    }
}

/// Seed `ghost_speed` (scalar, field-major wire arm) on the owners.
void seed_ghost_speed(cpu::Frame& frame) {
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(kGhostSpeed)[i] = StorageReal(7 + i);
}

} // namespace

// ── borders ────────────────────────────────────────────────────────────────

TEST(CommBrick, BordersBuildsTwoRankBrickGhosts) {
    if (world_size() != 2)
        GTEST_SKIP() << "n2 ATV_FORCE_DIMS=2,1,1 golden";

    ForcedDims dims("2,1,1");
    auto frame = make_8_atom_cube();
    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);
    cpu::Comm* comm = backend.context().md.comm;
    ASSERT_NE(comm, nullptr);
    auto* dd = backend.context().md.dd;
    ASSERT_NE(dd, nullptr);
    EXPECT_EQ(dd->dims[0], 2);
    EXPECT_EQ(dd->dims[1], 1);
    EXPECT_EQ(dd->dims[2], 1);

    comm->set_ghost_cutoff(6.0);
    cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
    comm->setup(lctx);
    comm->borders(lctx);
    EXPECT_EQ(frame.nghost(), 44);

    backend.shutdown();
}

TEST(CommBrick, BordersBuildsTriclinicPeriodicSelfImages) {
    if (world_size() != 2)
        GTEST_SKIP() << "two-rank brick";
    const int rank = world_rank();
    ForcedDims dims("2,1,1");
    cpu::Frame frame = make_triclinic_pairs();
    cpu::Runtime backend;
    ASSERT_NO_FATAL_FAILURE(triclinic_borders(backend, frame));
    EXPECT_EQ(frame.nghost(), 2); // local y images, no x/z ghosts
    for (int g = frame.nlocal(); g < frame.nlocal() + frame.nghost(); ++g) {
        const Vec3 point = frame.box.to_fractional({frame.span(kAtom_x)[g],
                                                    frame.span(kAtom_y)[g],
                                                    frame.span(kAtom_z)[g]});
        EXPECT_NEAR(point[0], rank == 0 ? 0.25 : 0.75, 1e-13);
        EXPECT_TRUE(point[1] < 0.0 || point[1] > 1.0);
        EXPECT_NEAR(point[2], 0.5, 1e-13);
    }
    backend.shutdown();
}

// A replica driver (set_serial_on_replica) has no spatial communicator even
// when MPI peers exist: borders builds every periodic image locally, and
// forward / reverse replay them without MPI.
TEST(CommBrick, BordersBuildsLocalImagesOnSerialReplica) {
    cpu::Frame frame(1);
    Mat3 cell = Mat3::diagonal(20.0, 20.0, 20.0);
    cell(0, 1) = 4.0;
    cell(1, 0) = 2.0;
    frame.box.set_cell(cell);
    const Vec3 position = frame.box.to_cartesian({0.05, 0.05, 0.05});
    frame.span(kAtom_x)[0] = position[0];
    frame.span(kAtom_y)[0] = position[1];
    frame.span(kAtom_z)[0] = position[2];
    cpu::Runtime backend;
    backend.set_serial_on_replica();
    backend.init();
    backend.set_frame(frame);
    auto* dd = backend.context().md.dd;
    ASSERT_EQ(dd->cart_comm, MPI_COMM_NULL);
    auto* comm = backend.context().md.comm;
    comm->set_ghost_cutoff(2.0);
    cpu::LaunchContext ctx{backend.context(), frame, 0, 0};
    comm->setup(ctx);
    comm->borders(ctx);
    ASSERT_EQ(frame.nlocal(), 1);
    ASSERT_EQ(frame.nghost(), 7);
    frame.span(kAtom_x)[0] += 0.125;
    comm->forward_comm(ctx);
    for (int i = 1; i <= frame.nghost(); ++i) {
        const Vec3 image = frame.box.to_fractional(
            {frame.span(kAtom_x)[i] - frame.span(kAtom_x)[0],
             frame.span(kAtom_y)[i] - frame.span(kAtom_y)[0],
             frame.span(kAtom_z)[i] - frame.span(kAtom_z)[0]});
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(image[d], std::nearbyint(image[d]), 1e-13);
        frame.span(kAtom_fx)[i] = 1.0;
    }
    frame.span(kAtom_fx)[0] = 0.0;
    comm->reverse_comm(ctx);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 7.0);
    backend.shutdown();
}

// A ghost shell built from a uniform grid: after wrapping back into
// [0, L), every ghost coincides with one of the 64 grid points (positions
// k * 2.5 + 1.25), i.e. the PBC shift of each swap is a lattice vector.
TEST(CommBrick, BordersShiftsGhostsOntoPeriodicImagesOfOwners) {
    if (world_size() <= 1)
        GTEST_SKIP();

    auto frame = make_uniform_grid(4, 10.0);
    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);
    cpu::Comm* comm = backend.context().md.comm;
    comm->set_ghost_cutoff(2.0);
    cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
    ATV::GhostContract wires = publish_wire(frame);
    backend.context().md.ghost = &wires;
    comm->setup(lctx);
    comm->borders(lctx);

    const double Lx = frame.box.cell()(0, 0);
    const double Ly = frame.box.cell()(1, 1);
    const double Lz = frame.box.cell()(2, 2);
    auto wrap = [](double q, double L) {
        double w = q - std::floor(q / L) * L;
        if (w < 0)
            w += L;
        if (w >= L)
            w -= L;
        return w;
    };
    const double dx = 10.0 / 4; // 2.5

    for (int g = 0; g < frame.nghost(); ++g) {
        const int row = frame.nlocal() + g;
        const double xw = wrap(frame.span(ATV::kAtom_x)[row], Lx);
        const double yw = wrap(frame.span(ATV::kAtom_y)[row], Ly);
        const double zw = wrap(frame.span(ATV::kAtom_z)[row], Lz);
        const double rx = std::round((xw - 0.5 * dx) / dx);
        const double ry = std::round((yw - 0.5 * dx) / dx);
        const double rz = std::round((zw - 0.5 * dx) / dx);
        EXPECT_NEAR(xw, rx * dx + 0.5 * dx, 1e-9)
            << "ghost " << g << " x mismatch";
        EXPECT_NEAR(yw, ry * dx + 0.5 * dx, 1e-9)
            << "ghost " << g << " y mismatch";
        EXPECT_NEAR(zw, rz * dx + 0.5 * dx, 1e-9)
            << "ghost " << g << " z mismatch";
    }

    backend.shutdown();
}

// A declared 2-component plugin column (row-major wire arm) arrives on every
// ghost with its owner's values.
TEST(CommBrick, BordersCarriesRowMajorPluginColumn) {
    if (world_size() <= 1) {
        GTEST_SKIP() << "single-rank: no cross-rank symmetry to check";
    }

    PluginColumnHalo halo("halo_aux", 2, kWideTagBase);
    seed_halo_aux(halo.frame);
    halo.borders();
    const cpu::Frame& frame = halo.frame;
    ASSERT_NE(halo.backend.context().md.comm, nullptr);
    EXPECT_GT(frame.nghost(), 0);

    for (int g = 0; g < frame.nghost(); ++g) {
        const int row = frame.nlocal() + g;
        const int source = halo.source(row);
        ASSERT_GE(source, 0);
        ASSERT_LT(source, 64);
        EXPECT_EQ(frame.span(kHaloAux)(row, 0), StorageReal(100 + source));
        EXPECT_EQ(frame.span(kHaloAux)(row, 1), StorageReal(-200 - source));
    }
}

// On the steady comm plan (same ghost slots) forward_comm refreshes the
// row-major plugin column from the owners' new values.
TEST(CommBrick, ForwardCommRefreshesRowMajorPluginColumn) {
    if (world_size() <= 1) {
        GTEST_SKIP() << "single-rank: no cross-rank symmetry to check";
    }

    PluginColumnHalo halo("halo_aux", 2, kWideTagBase);
    seed_halo_aux(halo.frame);
    halo.borders();
    cpu::Frame& frame = halo.frame;
    ASSERT_GT(frame.nghost(), 0);

    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(kHaloAux)(i, 0) += StorageReal(1000);
        frame.span(kHaloAux)(i, 1) -= StorageReal(1000);
    }
    halo.forward_comm();
    for (int g = 0; g < frame.nghost(); ++g) {
        const int row = frame.nlocal() + g;
        const int source = halo.source(row);
        EXPECT_EQ(frame.span(kHaloAux)(row, 0), StorageReal(1100 + source));
        EXPECT_EQ(frame.span(kHaloAux)(row, 1), StorageReal(-1200 - source));
    }
}

/// The shape `PairDpd` produces: a scalar read at `each_step` freshness
/// alongside x/y/z, so the wire is four scalars and stays field-major.
/// Presence is implied by the requirement, not declared separately: the
/// value is checked on the ghosts straight out of `borders()`, before any
/// `forward_comm` has run.
TEST(CommBrick, BordersCarriesFieldMajorScalarColumn) {
    if (world_size() <= 1)
        GTEST_SKIP() << "single-rank: no ghosts to refresh";

    PluginColumnHalo halo("ghost_speed", 1, TagInt{1000});
    seed_ghost_speed(halo.frame);
    halo.borders();
    const cpu::Frame& frame = halo.frame;
    ASSERT_TRUE(halo.wires.contains("ghost_speed"));
    ASSERT_EQ(halo.wires.find("ghost_speed")->freshness, ATV::Freshness::step);
    ASSERT_GT(frame.nghost(), 0);

    for (int g = 0; g < frame.nghost(); ++g) {
        const int row = frame.nlocal() + g;
        const int src = halo.source(row);
        ASSERT_GE(src, 0);
        ASSERT_LT(src, 64);
        EXPECT_EQ(frame.span(kGhostSpeed)[row], StorageReal(7 + src));
    }
}

// Owners move on; the refresh pass carries the new scalar values without a
// rebuild — the guarantee a `stable` declaration would not give.
TEST(CommBrick, ForwardCommRefreshesFieldMajorScalarColumn) {
    if (world_size() <= 1)
        GTEST_SKIP() << "single-rank: no ghosts to refresh";

    PluginColumnHalo halo("ghost_speed", 1, TagInt{1000});
    seed_ghost_speed(halo.frame);
    halo.borders();
    cpu::Frame& frame = halo.frame;
    ASSERT_GT(frame.nghost(), 0);

    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(kGhostSpeed)[i] += StorageReal(500);
    halo.forward_comm();
    for (int g = 0; g < frame.nghost(); ++g) {
        const int row = frame.nlocal() + g;
        const int src = halo.source(row);
        EXPECT_EQ(frame.span(kGhostSpeed)[row], StorageReal(507 + src));
    }
}

// ── reverse_comm ───────────────────────────────────────────────────────────

// Reverse sums every ghost copy's force back to its owner. The forward halo
// is a 3-axis cascade (x→y→z), so an owner near a corner is ghosted on up to
// 7 neighbours at 2×2×2 (3 face + 3 edge + 1 corner) — a count this rank's
// own swap send lists do NOT capture (the edge/corner copies are forwarded
// by *other* ranks). The robust, topology-independent invariant is global
// conservation: every ghost's planted force lands on exactly one owner, so
//   Σ owner fx = base_x·N_owners + 10·N_ghosts   (likewise fy, fz),
// with base = (1,2,3) on owners and 10 on every ghost; the runtime reverse
// column (4 on owners, 7 on ghosts) is conserved the same way.
TEST(CommBrick, ReverseCommConservesGhostForcesOnOwners) {
    if (world_size() <= 1)
        GTEST_SKIP();

    auto frame = make_uniform_grid(4, 10.0);
    frame.block("atoms").insert(
        "halo_reverse_aux",
        cpu::ColumnSpec{ColDType::Storage, 1, ColGroup::Core, 0,
                        kColMigrate | kColExchange, kDynamicFieldId});
    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);
    auto* dd = backend.context().md.dd;
    cpu::Comm* comm = backend.context().md.comm;
    comm->set_ghost_cutoff(2.0);
    cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
    ATV::GhostContract wires = publish_wire(frame);
    backend.context().md.ghost = &wires;
    comm->setup(lctx);
    comm->borders(lctx);

    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(ATV::kAtom_fx)[i] = 1.0;
        frame.span(ATV::kAtom_fy)[i] = 2.0;
        frame.span(ATV::kAtom_fz)[i] = 3.0;
        frame.span(kHaloReverseAux)[i] = StorageReal(4.0);
    }
    for (int g = 0; g < frame.nghost(); ++g) {
        frame.span(ATV::kAtom_fx)[frame.nlocal() + g] = 10.0;
        frame.span(ATV::kAtom_fy)[frame.nlocal() + g] = 10.0;
        frame.span(ATV::kAtom_fz)[frame.nlocal() + g] = 10.0;
        frame.span(kHaloReverseAux)[frame.nlocal() + g] = StorageReal(7.0);
    }

    comm->reverse_comm(lctx);

    double local_f[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < frame.nlocal(); ++i) {
        local_f[0] += frame.span(ATV::kAtom_fx)[i];
        local_f[1] += frame.span(ATV::kAtom_fy)[i];
        local_f[2] += frame.span(ATV::kAtom_fz)[i];
        local_f[3] += frame.span(kHaloReverseAux)[i];
        // Per-owner sanity: the returned offset is a non-negative integer
        // multiple of 10 on every axis (no partial/duplicated ghost force).
        const double off = frame.span(ATV::kAtom_fx)[i] - 1.0;
        EXPECT_GE(off, -1e-9) << "owner " << i << " lost its base force";
        EXPECT_NEAR(off / 10.0, std::round(off / 10.0), 1e-9)
            << "owner " << i << " fx offset " << off
            << " is not a clean multiple of the 10.0 ghost force";
    }
    long long local_counts[2] = {frame.nlocal(), frame.nghost()};
    double global_f[4] = {0.0, 0.0, 0.0, 0.0};
    long long global_counts[2] = {0, 0};
    MPI_Allreduce(local_f, global_f, 4, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
    MPI_Allreduce(local_counts, global_counts, 2, MPI_LONG_LONG, MPI_SUM,
                  dd->cart_comm);
    const double no = static_cast<double>(global_counts[0]);
    const double ng = static_cast<double>(global_counts[1]);
    EXPECT_NEAR(global_f[0], 1.0 * no + 10.0 * ng, 1e-6) << "fx not conserved";
    EXPECT_NEAR(global_f[1], 2.0 * no + 10.0 * ng, 1e-6) << "fy not conserved";
    EXPECT_NEAR(global_f[2], 3.0 * no + 10.0 * ng, 1e-6) << "fz not conserved";
    EXPECT_NEAR(global_f[3], 4.0 * no + 7.0 * ng, 1e-6)
        << "runtime reverse column not conserved";

    backend.shutdown();
}

// ── exchange ───────────────────────────────────────────────────────────────
//
// An owner whose post-integration position falls outside its rank's slab is
// transferred to the rank whose slab contains the new position: it leaves
// the sender's owner range, arrives on the receiver with every exchanged
// per-atom field, and `dd->neighbor_generation` bumps.

TEST(CommBrick, ExchangeMigratesAtomAcrossPosXBoundary) {
    if (world_size() != 2) {
        GTEST_SKIP() << "2-rank-specific test; world_size=" << world_size();
    }

    auto frame = make_chain_frame(20.0, 8); // 8 atoms in a 20 Å box
    frame.block("atoms").insert(
        "migration_aux",
        cpu::ColumnSpec{ColDType::Storage, 2, ColGroup::Core, 0,
                        kColMigrate | kColExchange, kDynamicFieldId});
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(kMigrationAux)(i, 0) = StorageReal(100 + i);
        frame.span(kMigrationAux)(i, 1) = StorageReal(-200 - i);
    }
    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);
    auto* dd = backend.context().md.dd;
    ASSERT_NE(dd, nullptr);

    const int my_rank = world_rank();

    // Single-direction migration: only rank 0 displaces one of its owners
    // past its +x slab boundary so the net flow is rank 0 -> rank 1. Rank 1
    // is the pure receiver. (If both ranks pushed, the net n_local change
    // would be zero on each rank and the test would be trivial.)
    TagInt moved_tag = TagInt(-1);
    StorageReal moved_aux[2]{};
    if (my_rank == 0) {
        // Take the rightmost owner and shove it 1 Å past subhi[0].
        int rightmost = 0;
        for (int i = 1; i < frame.nlocal(); ++i) {
            if (frame.span(ATV::kAtom_x)[i]
                > frame.span(ATV::kAtom_x)[rightmost])
                rightmost = i;
        }
#if defined(ATV_ID_BIGBIG)
        frame.span(ATV::kAtom_tag)[rightmost] = TagInt{9007199254740993LL};
#else
        frame.span(ATV::kAtom_tag)[rightmost] = TagInt{700000003};
#endif
        moved_tag = frame.span(ATV::kAtom_tag)[rightmost];
        moved_aux[0] = frame.span(kMigrationAux)(rightmost, 0);
        moved_aux[1] = frame.span(kMigrationAux)(rightmost, 1);
        const double Lx = frame.box.cell()(0, 0);
        const double new_x = dd->subhi[0] * frame.box.length(0) + 1.0;
        frame.span(ATV::kAtom_x)[rightmost] =
            new_x - Lx * std::floor(new_x / Lx);
    }
    const int n_local_before = frame.nlocal();
    const std::uint64_t gen_before = dd->neighbor_generation;

    // Broadcast the moved tag from rank 0 so all ranks can probe their
    // owned rows for it post-migration.
    const MPI_Datatype tag_mpi =
        std::is_same_v<TagInt, std::int32_t> ? MPI_INT32_T : MPI_INT64_T;
    const MPI_Datatype storage_mpi =
        std::is_same_v<StorageReal, float> ? MPI_FLOAT : MPI_DOUBLE;
    MPI_Bcast(&moved_tag, 1, tag_mpi, 0, MPI_COMM_WORLD);
    MPI_Bcast(moved_aux, 2, storage_mpi, 0, MPI_COMM_WORLD);

    ASSERT_NE(backend.context().md.comm, nullptr);
    cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
    backend.context().md.comm->exchange(lctx);

    const int n_local_after = frame.nlocal();
    if (my_rank == 0) {
        EXPECT_EQ(n_local_after, n_local_before - 1)
            << "sender rank 0 did not lose its migrating atom";
    } else {
        EXPECT_EQ(n_local_after, n_local_before + 1)
            << "receiver rank 1 did not gain the migrated atom";
    }

    EXPECT_GT(dd->neighbor_generation, gen_before)
        << "neighbor_generation must bump on a successful migration";

    // Globally the atom count must be conserved.
    int local_count = frame.nlocal();
    int global_count = 0;
    MPI_Allreduce(&local_count, &global_count, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    EXPECT_EQ(global_count, 8) << "atom count must be globally conserved";

    // The migrated tag must now be OWNED by exactly one rank. Scan the
    // owned rows directly: `tag_to_local` is maintained only for frames
    // with bonded topology (it exists solely for bonded-tuple
    // resolution), and this frame has none — assert that contract too.
    EXPECT_TRUE(dd->tag_to_local.empty())
        << "tag_to_local must stay empty for a frame without bonded topology";
    int i_have_it = 0;
    for (int i = 0; i < frame.nlocal(); ++i) {
        if (frame.span(ATV::kAtom_tag)[i] == moved_tag) {
            i_have_it = 1;
            break;
        }
    }
    int total_owners_of_tag = 0;
    MPI_Allreduce(&i_have_it, &total_owners_of_tag, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    EXPECT_EQ(total_owners_of_tag, 1)
        << "tag " << moved_tag
        << " must have exactly one owner across all ranks";

    // The tag must now belong to the receiver (rank 1).
    if (my_rank == 1) {
        EXPECT_EQ(i_have_it, 1) << "rank 1 did not receive the migrating tag";
        for (int i = 0; i < frame.nlocal(); ++i) {
            if (frame.span(ATV::kAtom_tag)[i] != moved_tag)
                continue;
            EXPECT_EQ(frame.span(kMigrationAux)(i, 0), moved_aux[0]);
            EXPECT_EQ(frame.span(kMigrationAux)(i, 1), moved_aux[1]);
        }
    }

    backend.shutdown();
}

// Cross the fractional x cut of a triclinic cell while Cartesian y changes
// with lattice vector a: ownership follows the fractional coordinate.
TEST(CommBrick, ExchangeMigratesAcrossTriclinicFractionalCut) {
    if (world_size() != 2)
        GTEST_SKIP() << "two-rank brick";
    const int rank = world_rank();
    ForcedDims dims("2,1,1");
    cpu::Frame frame = make_triclinic_pairs();
    cpu::Runtime backend;
    ASSERT_NO_FATAL_FAILURE(triclinic_borders(backend, frame));
    auto* dd = backend.context().md.dd;
    auto* comm = backend.context().md.comm;
    cpu::LaunchContext ctx{backend.context(), frame, 0, 0};

    const Vec3 move =
        frame.box.to_cartesian({rank == 0 ? 0.5 : -0.5, 0.0, 0.0});
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(kAtom_x)[i] += move[0];
        frame.span(kAtom_y)[i] += move[1];
        frame.span(kAtom_z)[i] += move[2];
    }
    comm->exchange(ctx);
    ASSERT_EQ(frame.nlocal(), 2);
    for (int i = 0; i < frame.nlocal(); ++i) {
        EXPECT_EQ(dd->owner_of(frame.span(kAtom_x)[i], frame.span(kAtom_y)[i],
                               frame.span(kAtom_z)[i], frame.box),
                  rank);
        const auto tag = frame.span(kAtom_tag)[i];
        EXPECT_EQ(static_cast<int>((tag - 1) / 2), 1 - rank);
    }
    backend.shutdown();
}

// Single-rank degrade: exchange must leave the frame untouched.
TEST(CommBrick, ExchangeIsNoOpOnSingleRank) {
    if (world_size() != 1) {
        GTEST_SKIP() << "single-rank guard";
    }

    auto frame = make_chain_frame(20.0, 8);
    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);

    auto* dd = backend.context().md.dd;
    const int n_before = frame.nlocal();
    const std::uint64_t gen_before = dd->neighbor_generation;

    // Move atom 0 past where the slab boundary would be (box edge in single-rank).
    frame.span(ATV::kAtom_x)[0] = 19.5;

    ASSERT_NE(backend.context().md.comm, nullptr);
    cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
    backend.context().md.comm->exchange(lctx);

    EXPECT_EQ(frame.nlocal(), n_before)
        << "single-rank migration must not change n_local";
    EXPECT_EQ(dd->neighbor_generation, gen_before)
        << "single-rank migration must not bump neighbor_generation";
    EXPECT_DOUBLE_EQ(frame.span(ATV::kAtom_x)[0], 19.5)
        << "single-rank migration must not move atoms";

    backend.shutdown();
}
