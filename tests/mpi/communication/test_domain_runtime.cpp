/// @file tests/mpi/communication/test_domain_runtime.cpp
/// @brief Multi-rank tests of `cpu::communication::DomainRuntime`
///        (`allocate`, `bind_frame`, `adopt`), driven through `cpu::Runtime`.
///
/// Launched under `mpirun -n N`. Runs at N=1, 2, 4, 8. Covers the
/// serial-on-replica seam (mpi-launcher-embedded-python-04): with the flag
/// set, `allocate` skips `init_topology` (cart_comm stays MPI_COMM_NULL), so
/// `bind_frame` never partitions and every rank keeps the full replica.

#include <gtest/gtest.h>

#include <mpi.h>

#include "mpi/world_size.h"

#include <array>
#include <stdexcept>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/domain_runtime.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace {

// Deterministic uniformly-distributed positions in [0, box_len)^3.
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

/// @brief Fixed-geometry H2 (0.74 Å, 20 Å box); literals only, so every rank
///        constructs a bitwise-identical full replica.
cpu::Frame make_h2_frame() {
    cpu::Frame frame(2);
    frame.span(ATV::kAtom_atomic_number)[0] = 1; // Z = 1 (hydrogen)
    frame.span(ATV::kAtom_atomic_number)[1] = 1;
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = -0.1;
    frame.span(ATV::kAtom_x)[1] = 0.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.64;
    frame.box = ATV::cpu::Box::cubic(20.0);
    return frame;
}

} // namespace

// ── allocate ───────────────────────────────────────────────────────────────

// The serial-on-replica flag skips DD topology, so set_frame never splits:
// no Cartesian topology means the partition condition can never fire, at
// any world size.
TEST(DomainRuntime, AllocateSkipsTopologyOnSerialReplica) {
    auto frame = make_h2_frame();

    cpu::Runtime backend;
    backend.set_serial_on_replica();
    backend.init();
    backend.set_frame(frame);

    auto* dd = backend.context().md.dd;
    ASSERT_NE(dd, nullptr);
    EXPECT_EQ(dd->cart_comm, MPI_COMM_NULL)
        << "serial-on-replica must leave cart_comm MPI_COMM_NULL so "
           "partition_atoms is unreachable";
    EXPECT_EQ(frame.nlocal(), 2)
        << "rank " << backend.context().mpi_rank
        << " lost part of its replica to decomposition";

    backend.shutdown();
}

// ── adopt ──────────────────────────────────────────────────────────────────

// A decomposition handed to the next Runtime keeps the box-aware process
// grid its first binding chose (40 x 8 x 8 box: ranks along x).
TEST(DomainRuntime, AdoptPreservesBoxAwareProcessGrid) {
    auto frame = make_uniform_grid(2, 8.0);
    frame.box = cpu::Box::orthorhombic(40.0, 8.0, 8.0);
    cpu::Runtime first;
    first.init();
    first.set_frame(frame);
    const auto* before = first.context().md.dd;
    const std::array<int, 3> dims{before->dims[0], before->dims[1],
                                  before->dims[2]};
    cpu::Runtime next;
    next.adopt_dd(first.release_dd());
    next.init();
    next.set_frame(frame);
    const auto* after = next.context().md.dd;
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(after->dims[d], dims[d]);
}

// ── bind_frame ─────────────────────────────────────────────────────────────

TEST(DomainRuntime, BindFramePartitionsReplacementFrame) {
    auto original = make_uniform_grid(2, 8.0);
    auto replacement = make_uniform_grid(3, 12.0);
    cpu::Runtime runtime;
    runtime.init();
    runtime.set_frame(original);
    runtime.set_frame(replacement);
    int local = replacement.nlocal(), total = 0;
    MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(total, 27);
    EXPECT_EQ(replacement.nlocal(), local);
}

// Switching a spatial session to replica mode rejects the retained shard
// before mutating it, and accepts a new complete Frame, which then stays
// whole on a 1 x 1 x 1 grid.
TEST(DomainRuntime,
     BindFrameRejectsRetainedShardInReplicaModeOnTwoOrFourOrEightRanks) {
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    ASSERT_TRUE(atv_test::world_size_is({2, 4, 8}));
    auto shard = make_uniform_grid(2, 8.0);
    auto replica = make_uniform_grid(3, 12.0);
    cpu::Runtime runtime;
    runtime.init();
    runtime.set_frame(shard);
    const int owned = shard.nlocal();
    runtime.shutdown();
    runtime.set_serial_on_replica();
    runtime.init();
    EXPECT_THROW(runtime.set_frame(shard), std::runtime_error);
    EXPECT_EQ(shard.nlocal(), owned);
    ASSERT_NE(runtime.context().md.dd->cart_comm, MPI_COMM_NULL);
    ASSERT_NO_THROW(runtime.set_frame(replica));
    EXPECT_EQ(replica.nlocal(), 27);
    EXPECT_EQ(runtime.context().md.dd->cart_comm, MPI_COMM_NULL);
    for (int d = 0; d < 3; ++d) {
        EXPECT_EQ(runtime.context().md.dd->dims[d], 1);
        EXPECT_EQ(runtime.context().md.dd->coords[d], 0);
    }
    runtime.shutdown();
}
