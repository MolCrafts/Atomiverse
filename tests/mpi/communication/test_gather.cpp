/// @file tests/mpi/communication/test_gather.cpp
/// @brief Multi-rank tests of `gather_to_root` and `to_frame`.
///
/// Runs at N=1, 2, 8. Verifies that:
///   - Single-rank gather copies the local owner range verbatim.
///   - Multi-rank gather collects every owner exactly once and sorts the
///     result by global tag (so I/O is decomposition-independent).
///   - `to_frame` on the root restores runtime exchanged columns in tag
///     order and leaves out identity columns that were not gathered.

#include <gtest/gtest.h>

#include <mpi.h>

#include "mpi/world_size.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/gather.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

const ColKey<StorageReal> kGatherAux{"atoms", "gather_aux", kDynamicFieldId, ColDType::Storage};

// Lay 27 atoms on a 3x3x3 grid in a cubic box. Each atom gets a deterministic
// position so we can assert the gathered field values match exactly.
cpu::Frame make_grid_frame(double box_len, int per_axis)
{
    const int n = per_axis * per_axis * per_axis;
    cpu::Frame frame(n);
    frame.block("atoms").insert("gather_aux", cpu::ColumnSpec{ColDType::Storage, 2, ColGroup::Core, 0,
                                                              kColMigrate | kColExchange, kDynamicFieldId});
    const double dx = box_len / per_axis;
    int idx = 0;
    for (int ix = 0; ix < per_axis; ++ix)
    {
        for (int iy = 0; iy < per_axis; ++iy)
        {
            for (int iz = 0; iz < per_axis; ++iz)
            {
                frame.span(ATV::kAtom_x)[idx] = (ix + 0.5) * dx;
                frame.span(ATV::kAtom_y)[idx] = (iy + 0.5) * dx;
                frame.span(ATV::kAtom_z)[idx] = (iz + 0.5) * dx;
                frame.span(ATV::kAtom_vx)[idx] = idx * 0.01;
                frame.span(ATV::kAtom_vy)[idx] = idx * 0.02;
                frame.span(ATV::kAtom_vz)[idx] = idx * 0.03;
                frame.span(ATV::kAtom_mass)[idx] = 1.0 + 0.001 * idx;
                frame.span(ATV::kAtom_type)[idx] = idx % 3;
                frame.span(kGatherAux)(idx, 0) = StorageReal(100 + idx);
                frame.span(kGatherAux)(idx, 1) = StorageReal(-200 - idx);
                ++idx;
            }
        }
    }
    frame.box = ATV::cpu::Box::cubic(box_len);
    return frame;
}

int world_size()
{
    int s = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

int world_rank()
{
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

/// Bind `frame` to a fresh Runtime (partitioning it on N > 1) and gather it
/// to rank 0.
cpu::md::mpi::GatheredFrame gather_frame(cpu::Frame& frame)
{
    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);
    auto* dd = backend.context().md.dd;
    if (dd == nullptr)
    {
        ADD_FAILURE() << "Runtime published no DomainDecomposition";
        return {};
    }
    auto g = cpu::md::mpi::gather_to_root(frame, *dd);
    backend.shutdown();
    return g;
}

} // namespace

// ── gather_to_root ─────────────────────────────────────────────────────────

TEST(Gather, GatherToRootCopiesOwnersOnOneRank)
{
    ASSERT_TRUE(atv_test::world_size_is({1}));

    auto frame = make_grid_frame(30.0, 3); // 27 atoms
    const auto g = gather_frame(frame);
    EXPECT_EQ(g.n_total, 27);
    ASSERT_EQ(static_cast<int>(g.x.size()), 27);
    ASSERT_TRUE(g.type.has_value());
    ASSERT_TRUE(g.atomic_number.has_value());
    for (int i = 0; i < 27; ++i)
    {
        EXPECT_DOUBLE_EQ(g.x[i], frame.span(ATV::kAtom_x)[i]);
        EXPECT_DOUBLE_EQ(g.vx[i], frame.span(ATV::kAtom_vx)[i]);
        EXPECT_EQ(g.tag[i], frame.span(ATV::kAtom_tag)[i]);
        EXPECT_EQ((*g.type)[i], frame.span(ATV::kAtom_type)[i]);
        EXPECT_EQ((*g.atomic_number)[i], frame.span(ATV::kAtom_atomic_number)[i]);
    }
}

TEST(Gather, GatherToRootSortsByTagOnTwoOrEightRanks)
{
    ASSERT_TRUE(atv_test::world_size_is({2, 8}));

    auto frame = make_grid_frame(30.0, 3); // 27 atoms
    const auto g = gather_frame(frame);
    EXPECT_EQ(g.n_total, 27);

    if (world_rank() == 0)
    {
        ASSERT_EQ(static_cast<int>(g.tag.size()), 27);
        // Tags must cover [0, 27) once each, in ascending order.
        for (int i = 0; i < 27; ++i)
        {
            EXPECT_EQ(g.tag[i], static_cast<std::int64_t>(i)) << "tags not sorted ascending at index " << i;
        }
        // Type field index aligns with tag (since type[i] = i % 3 was the
        // original assignment, and tags are global atom IDs == initial idx).
        ASSERT_TRUE(g.type.has_value());
        for (int i = 0; i < 27; ++i)
        {
            EXPECT_EQ((*g.type)[i], i % 3);
        }
    }
    else
    {
        // Non-root receives empty buffers but a valid n_total.
        EXPECT_TRUE(g.x.empty());
    }
}

// An identity column the Frame does not carry is not gathered.
TEST(Gather, GatherToRootSkipsAbsentIdentityColumnOnOneRank)
{
    ASSERT_TRUE(atv_test::world_size_is({1}));

    auto frame = make_grid_frame(30.0, 3);
    frame.block("atoms").erase(ATV::kAtom_atomic_number.key);
    const auto g = gather_frame(frame);
    EXPECT_TRUE(g.type.has_value());
    EXPECT_FALSE(g.atomic_number.has_value());
}

// ── to_frame ───────────────────────────────────────────────────────────────

// Runtime exchanged columns ride the gather and come back in tag order on
// the root, whether the owners were on one rank or spread over many.
TEST(Gather, ToFrameRestoresExchangedColumnInTagOrder)
{
    auto frame = make_grid_frame(30.0, 3); // 27 atoms
    const auto g = gather_frame(frame);
    if (world_rank() != 0)
        return;
    const cpu::Frame roundtrip = cpu::md::mpi::to_frame(g);
    for (int i = 0; i < 27; ++i)
    {
        EXPECT_EQ(roundtrip.span(kGatherAux)(i, 0), StorageReal(100 + i));
        EXPECT_EQ(roundtrip.span(kGatherAux)(i, 1), StorageReal(-200 - i));
    }
}

// The rebuilt Frame leaves an ungathered identity column out instead of
// zero-filling it.
TEST(Gather, ToFrameLeavesAbsentIdentityColumnOutOnOneRank)
{
    ASSERT_TRUE(atv_test::world_size_is({1}));

    auto frame = make_grid_frame(30.0, 3);
    frame.block("atoms").erase(ATV::kAtom_atomic_number.key);
    const auto g = gather_frame(frame);
    const cpu::Frame roundtrip = cpu::md::mpi::to_frame(g);
    EXPECT_TRUE(roundtrip.has("atoms", "type"));
    EXPECT_FALSE(roundtrip.has("atoms", "atomic_number"));
}

// A column stays unset only while no rank wrote it.
TEST(Gather, ToFrameKeepsColumnsUnsetThatNoRankWrote)
{
    auto frame = make_grid_frame(30.0, 3);
    cpu::Runtime backend;
    backend.init();
    backend.set_frame(frame);
    auto* dd = backend.context().md.dd;
    ASSERT_NE(dd, nullptr);
    frame.block("atoms").mark_unset("charge");
    frame.block("atoms").mark_unset("image");
    if (world_rank() == world_size() - 1)
        frame.span(ATV::kAtom_image)(0, 1) = 5;
    const auto g = cpu::md::mpi::gather_to_root(frame, *dd);
    backend.shutdown();
    if (world_rank() != 0)
        return;
    const cpu::Frame roundtrip = cpu::md::mpi::to_frame(g);
    EXPECT_TRUE(roundtrip.block("atoms").unset("charge"));
    EXPECT_FALSE(roundtrip.block("atoms").unset("image"));
}
