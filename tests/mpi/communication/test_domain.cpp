/// @file tests/mpi/communication/test_domain.cpp
/// @brief Multi-rank tests of `cpu::md::mpi::DomainDecomposition`:
///        `init_topology` (Cartesian grid, periodic face neighbours) and
///        `partition_atoms` (every atom on exactly one rank, inside its slab).
///
/// Launched under `mpirun -n N`. Runs at N=1, 2, 4, 8. Both functions are
/// driven through `cpu::Runtime::init` / `set_frame`, which call them on a
/// multi-rank world.

#include <gtest/gtest.h>

#include <mpi.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

// Deterministic uniformly-distributed positions in [0, box_len)^3.
cpu::Frame make_uniform_grid(int n_per_side, double box_len)
{
    const int n = n_per_side * n_per_side * n_per_side;
    cpu::Frame frame(n);
    const double step = box_len / static_cast<double>(n_per_side);
    int idx = 0;
    for (int ix = 0; ix < n_per_side; ++ix)
        for (int iy = 0; iy < n_per_side; ++iy)
            for (int iz = 0; iz < n_per_side; ++iz)
            {
                frame.span(ATV::kAtom_x)[idx] = (static_cast<double>(ix) + 0.5) * step;
                frame.span(ATV::kAtom_y)[idx] = (static_cast<double>(iy) + 0.5) * step;
                frame.span(ATV::kAtom_z)[idx] = (static_cast<double>(iz) + 0.5) * step;
                frame.span(ATV::kAtom_mass)[idx] = 1.0;
                ++idx;
            }
    frame.box = ATV::cpu::Box::cubic(box_len);
    return frame;
}

} // namespace

// ── choose_dims ──

TEST(DomainDecomposition, ChooseDimsRejectsAForcedGridThatDoesNotFit)
{
    const char* before = std::getenv("ATV_FORCE_DIMS");
    const std::string saved = before ? before : "";
    int dims[3];
    for (const char* grid : {"2,2", "2,2,1x", "-2,-2,1", "3,1,1", "auto"})
    {
        ::setenv("ATV_FORCE_DIMS", grid, 1);
        EXPECT_THROW(ATV::cpu::md::mpi::DomainDecomposition::choose_dims(4, 1, 1, 1, dims), std::invalid_argument)
            << grid;
    }
    ::setenv("ATV_FORCE_DIMS", "1,4,1", 1);
    ATV::cpu::md::mpi::DomainDecomposition::choose_dims(4, 1, 1, 1, dims);
    EXPECT_EQ(dims[1], 4);
    if (before)
        ::setenv("ATV_FORCE_DIMS", saved.c_str(), 1);
    else
        ::unsetenv("ATV_FORCE_DIMS");
}

// ── init_topology ──────────────────────────────────────────────────────────

// dims factorizes the world size; cart_comm is non-null and coords lie in
// [0, dims[d]) on N > 1.
TEST(DomainDecomposition, InitTopologyFactorsWorldIntoDims)
{
    cpu::Runtime backend;
    backend.init();

    auto& ctx = backend.context();
    auto* dd = ctx.md.dd;
    ASSERT_NE(dd, nullptr);

    const int world_size = ctx.mpi_size;
    const int product = dd->dims[0] * dd->dims[1] * dd->dims[2];
    EXPECT_EQ(product, world_size);

    if (world_size > 1)
    {
        EXPECT_NE(dd->cart_comm, MPI_COMM_NULL);
        for (int d = 0; d < 3; ++d)
        {
            EXPECT_GE(dd->coords[d], 0);
            EXPECT_LT(dd->coords[d], dd->dims[d]);
        }
    }

    backend.shutdown();
}

// With periodic topology on all axes, every face neighbour must be a live
// rank; MPI_PROC_NULL would indicate a non-periodic gap.
TEST(DomainDecomposition, InitTopologyGivesPeriodicFaceNeighbors)
{
    cpu::Runtime backend;
    backend.init();

    auto* dd = backend.context().md.dd;
    ASSERT_NE(dd, nullptr);

    if (backend.context().mpi_size > 1)
    {
        for (int f = 0; f < 6; ++f)
        {
            EXPECT_NE(dd->face_neighbors[f], MPI_PROC_NULL) << "face " << f << " has MPI_PROC_NULL under periodic PBC";
            EXPECT_GE(dd->face_neighbors[f], 0);
            EXPECT_LT(dd->face_neighbors[f], backend.context().mpi_size);
        }
    }

    backend.shutdown();
}

// ── partition_atoms ────────────────────────────────────────────────────────

// n_local sums to the global atom count and every tag is owned by exactly
// one rank (no double-count, no drop).
TEST(DomainDecomposition, PartitionAtomsAssignsEveryAtomExactlyOnce)
{
    auto frame = make_uniform_grid(4, 10.0); // 64 atoms, box 10x10x10
    const int n_total = frame.nlocal();

    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame); // runs partition_atoms on multi-rank

    const int n_local = frame.nlocal();
    int global_n = 0;
    MPI_Allreduce(&n_local, &global_n, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(global_n, n_total) << "sum of n_local across ranks (" << global_n << ") does not match total atom count ("
                                 << n_total << ")";

    // Each rank reports which tags it owns.
    std::vector<int> tag_counts(static_cast<std::size_t>(n_total), 0);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const std::int64_t t = frame.span(ATV::kAtom_tag)[i];
        if (t >= 0 && t < n_total)
        {
            tag_counts[static_cast<std::size_t>(t)] = 1;
        }
    }
    std::vector<int> global_counts(static_cast<std::size_t>(n_total), 0);
    MPI_Allreduce(tag_counts.data(), global_counts.data(), n_total, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    for (int t = 0; t < n_total; ++t)
    {
        EXPECT_EQ(global_counts[static_cast<std::size_t>(t)], 1)
            << "tag " << t << " is owned by " << global_counts[static_cast<std::size_t>(t)] << " ranks (expected 1)";
    }

    backend.shutdown();
}

// Owned atoms lie in this rank's [sublo, subhi) slab. For a uniform-grid
// initial placement all positions are in [0, box_len); no PBC wrap needed.
TEST(DomainDecomposition, PartitionAtomsKeepsOwnedAtomsInSlab)
{
    auto frame = make_uniform_grid(4, 10.0);

    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);

    auto* dd = backend.context().md.dd;

    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const double x = frame.span(ATV::kAtom_x)[i];
        const double y = frame.span(ATV::kAtom_y)[i];
        const double z = frame.span(ATV::kAtom_z)[i];
        EXPECT_GE(x, dd->sublo[0] * frame.box.length(0)) << "atom " << i << " x out of slab";
        EXPECT_LT(x, dd->subhi[0] * frame.box.length(0)) << "atom " << i << " x out of slab";
        EXPECT_GE(y, dd->sublo[1] * frame.box.length(1)) << "atom " << i << " y out of slab";
        EXPECT_LT(y, dd->subhi[1] * frame.box.length(1)) << "atom " << i << " y out of slab";
        EXPECT_GE(z, dd->sublo[2] * frame.box.length(2)) << "atom " << i << " z out of slab";
        EXPECT_LT(z, dd->subhi[2] * frame.box.length(2)) << "atom " << i << " z out of slab";
    }

    backend.shutdown();
}
