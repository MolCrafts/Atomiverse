/// @file tests/cpu/neighbor/test_neighbor_list.cpp
/// @brief Unit tests of `cpu::NeighborList` (cpu/neighbor/neighbor_list.h):
///        `decide_reneighbor` is LAMMPS `Neighbor::decide` plus the geometry
///        gate; `build` / `launch` / `destroy` publish the lists on the
///        context; `configure_lists` selects the half and full views.

#include <gtest/gtest.h>
#include <limits>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef ATV_HAS_MC
#include "atomiverse/cpu/montecarlo/transaction.h"
#endif
#include "atomiverse/cpu/neighbor/neighbor_list.h"

using namespace ATV;

namespace
{

cpu::Frame two_atoms()
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 1.0;
    f.span(kAtom_y)[0] = 1.0;
    f.span(kAtom_z)[0] = 1.0;
    f.span(kAtom_x)[1] = 1.5;
    f.span(kAtom_y)[1] = 1.0;
    f.span(kAtom_z)[1] = 1.0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_mass)[1] = 1.0;
    f.box = cpu::Box::cubic(10.0);
    return f;
}

/// Eight atoms on a 2 Å cube inside a 10 Å box.
cpu::Frame eight_atoms()
{
    cpu::Frame frame(8);
    for (int i = 0; i < 8; ++i)
    {
        frame.span(kAtom_x)[i] = 0.5 + 2.0 * (i % 2);
        frame.span(kAtom_y)[i] = 0.5 + 2.0 * ((i / 2) % 2);
        const int layer = i / 4;
        frame.span(kAtom_z)[i] = 0.5 + 2.0 * layer;
        frame.span(kAtom_mass)[i] = 1.0;
    }
    frame.box.set_cell(Mat3::diagonal(10.0, 10.0, 10.0));
    return frame;
}

/// Spatially SCRAMBLED lattice: consecutive rows are far apart, so a spatial
/// sort has something to do and would visibly permute the tag column.
cpu::Frame scrambled_box(int side, double spacing)
{
    const int n = side * side * side;
    cpu::Frame f(n);
    int row = 0;
    for (int k = 0; k < side; ++k)
    {
        for (int j = 0; j < side; ++j)
        {
            for (int i = 0; i < side; ++i)
            {
                // Interleave the two halves of the z stack.
                const int kk = (k % 2 == 0) ? k / 2 : side - 1 - k / 2;
                f.span(kAtom_x)[row] = (i + 0.5) * spacing;
                f.span(kAtom_y)[row] = (j + 0.5) * spacing;
                f.span(kAtom_z)[row] = (kk + 0.5) * spacing;
                f.span(kAtom_mass)[row] = 39.948;
                f.span(kAtom_type)[row] = 1;
                f.span(kAtom_tag)[row] = row + 1;
                ++row;
            }
        }
    }
    f.box = cpu::Box::cubic(side * spacing);
    f.rebuild_tag_index(0, n);
    return f;
}

std::vector<TagInt> tag_column(const cpu::Frame& f)
{
    std::vector<TagInt> t(static_cast<std::size_t>(f.nlocal()));
    for (int i = 0; i < f.nlocal(); ++i)
        t[static_cast<std::size_t>(i)] = f.span(kAtom_tag)[i];
    return t;
}

/// Rebuild once, change the cell, move owner 0 along x; decide.
bool decide_after(const Mat3& cell, double move)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 0, true);
    nl.set_atom_sort(1000, std::nullopt, false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    frame.box = cpu::Box(cell);
    frame.span(kAtom_x)[0] += move;
    return nl.decide_reneighbor(ctx, frame, true);
}

} // namespace

/// Without a skin the list takes the default of the run; a given one stays.
TEST(NeighborList, ApplyDefaultSkinKeepsAGivenSkin)
{
    cpu::NeighborList<> open(2.0);
    open.apply_default_skin(0.7);
    EXPECT_DOUBLE_EQ(open.validated_skin(), 2.0 + 0.7 - 2.0);
    cpu::NeighborList<> given(2.0, 0.0);
    given.apply_default_skin(0.7);
    EXPECT_EQ(given.validated_skin(), 0.0);
}

TEST(NeighborList, ConstructorRejectsBadSkinAndCadence)
{
    using List = cpu::NeighborList<>;
    EXPECT_THROW((List{2.0, -1.0}), std::invalid_argument);
    EXPECT_THROW((List{2.0, std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
    EXPECT_THROW((List{2.0, 0.3, 0}), std::invalid_argument);
    EXPECT_THROW((List{2.0, 0.3, 1, -1}), std::invalid_argument);
}

TEST(NeighborList, SetAtomSortRejectsBadBinEdge)
{
    cpu::NeighborList<> list(2.0);
    EXPECT_THROW(list.set_atom_sort(1, 0.0), std::invalid_argument);
}

// ── build / forbid_row_reordering / as_neighbor_provider ─────────────────────────────────

/// NeighborList publishes the existing AtomSortState; it does not flatten
/// the cadence onto DomainDecomposition.
TEST(NeighborList, BuildPublishesAtomSortState)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 1.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_mass)[1] = 1.0;
    f.box = cpu::Box::cubic(10.0);

    cpu::Context ctx;
    cpu::NeighborList<> nl(/*cutoff=*/2.0);
    nl.set_atom_sort(/*nfreq=*/7, /*binsize=*/1.5, /*enabled=*/true);
    nl.build({ctx, f});
    ASSERT_NE(ctx.md.atom_sort, nullptr);
    EXPECT_EQ(ctx.md.atom_sort->nfreq(), 7);
    EXPECT_EQ(ctx.md.atom_sort->binsize(), 1.5);
    EXPECT_TRUE(ctx.md.atom_sort->enabled());
}

/// With sorting enabled at every rebuild, `build()` only publishes the
/// policy (Runtime applies it); it does not permute rows itself.
TEST(NeighborList, BuildDoesNotReorderRows)
{
    auto f = scrambled_box(4, 4.0);
    const auto before = tag_column(f);

    cpu::NeighborList<> nl{6.0, /*skin=*/1.0, /*every=*/1, /*delay=*/0,
                           /*check=*/false};
    nl.set_atom_sort(/*nfreq=*/1);

    cpu::Context ctx;
    nl.build({ctx, f});
    ASSERT_NE(ctx.md.atom_sort, nullptr);
    ASSERT_TRUE(ctx.md.atom_sort->enabled());
    EXPECT_EQ(tag_column(f), before);
}

/// After the veto the published sort policy is disabled, however often the
/// cadence comes round, and the row order is left alone.
TEST(NeighborList, ForbidRowReorderingDisablesAtomSort)
{
    auto f = scrambled_box(4, 4.0);
    const auto before = tag_column(f);

    // `check no`, delay 0: rebuild on every launch, so the sort cadence is
    // reached immediately. Sort at EVERY rebuild.
    cpu::NeighborList<> nl{6.0, /*skin=*/1.0, /*every=*/1, /*delay=*/0,
                           /*check=*/false};
    nl.set_atom_sort(/*nfreq=*/1);
    nl.forbid_row_reordering();

    cpu::Context ctx;
    nl.build({ctx, f});
    ASSERT_NE(ctx.md.atom_sort, nullptr);
    EXPECT_FALSE(ctx.md.atom_sort->enabled());

    EXPECT_EQ(tag_column(f), before);
}

TEST(NeighborList, AsNeighborProviderReturnsSelf)
{
    // Supply side of the protocol: the driver infrastructure scan keys on
    // as_neighbor_provider(), not on name() == "neighbor_list".
    cpu::NeighborList<> nl{6.0, 0.3};
    const cpu::NeighborProvider* np = nl.as_neighbor_provider();
    ASSERT_NE(np, nullptr);
    EXPECT_EQ(np, static_cast<const cpu::NeighborProvider*>(&nl));
}

TEST(NeighborList, BuildPublishesEmptyListAndLeavesItStale)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 10, false);
    nl.build({ctx, frame});
    EXPECT_EQ(nl.n_rebuilds(), 0);
    EXPECT_EQ(ctx.md.pair_list->total_pairs, 0);
    EXPECT_TRUE(nl.decide_reneighbor(ctx, frame, true));
}

/// `launch()` rebuilds whether or not `decide_reneighbor` asked for it, and
/// every rebuild bumps the published list version.
TEST(NeighborList, LaunchAlwaysRebuilds)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 10, false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    EXPECT_EQ(nl.n_rebuilds(), 1);
    EXPECT_FALSE(nl.decide_reneighbor(ctx, frame, true));
    const auto previous_version = ctx.md.pair_list->version;
    nl.launch({ctx, frame, 0, 1});
    EXPECT_EQ(nl.n_rebuilds(), 2);
    EXPECT_GT(ctx.md.pair_list->version, previous_version);
}

#ifdef ATV_HAS_MC
TEST(NeighborList, LaunchRetainsSetupCapacityForFirstDeletion)
{
    for (bool full : {false, true})
    {
        auto frame = two_atoms();
        cpu::Context ctx;
        cpu::mc::Transaction proposal;
        ctx.mc.proposal = &proposal;
        cpu::NeighborList<> nl(2.0, 0.4);
        nl.configure_lists(!full, full);
        nl.build({ctx, frame});
        nl.launch({ctx, frame, 0, -1});
        const auto* list = full ? ctx.md.full_pair_list : ctx.md.pair_list;
        ASSERT_NE(list, nullptr);
        const auto rows = list->ilist.size();
        // The serial half list also needs space for speculative writes.
        const auto arena = list->neighbors.capacity();
        ASSERT_GT(arena, 0u);

        frame.set_nlocal(1);
        nl.launch({ctx, frame, 0, 0});
        EXPECT_EQ(list->total_pairs, 0);
        EXPECT_GE(list->ilist.capacity(), rows);
        EXPECT_GE(list->numneigh.capacity(), rows);
        EXPECT_GE(list->firstneigh.capacity(), rows);
        EXPECT_GE(list->neighbors.capacity(), arena);
    }
}

TEST(NeighborList, LaunchRestoresTrialViewsOnlyForMatchingOwnerAndImageRows)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::mc::Transaction proposal;
    ctx.mc.proposal = &proposal;
    cpu::NeighborList<> nl(2.0, 0.4);
    nl.configure_lists(true, true);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, -1});
    const auto* half = ctx.md.pair_list;
    const auto* full = ctx.md.full_pair_list;
    ASSERT_NE(half, nullptr);
    ASSERT_NE(full, nullptr);
    const auto version = half->version;

    // A trial deletion followed by rollback restores a pair at distance 0.5.
    frame.set_nlocal(1);
    nl.launch({ctx, frame, 0, 0});
    EXPECT_EQ(half->total_pairs, 0);
    frame.set_nlocal(2);
    nl.launch({ctx, frame, 0, 0});
    EXPECT_EQ(half->total_pairs, 1);
    EXPECT_EQ(full->total_pairs, 2);
    EXPECT_EQ(half->version, version + 2);
    EXPECT_EQ(full->version, version + 2);

    // Same positions with a different owner boundary require a single full
    // row. Moving just the image past the reach must remove its pair.
    frame.set_nlocal(1);
    frame.set_nghost(1);
    nl.launch({ctx, frame, 0, 1});
    nl.launch({ctx, frame, 0, 2});
    EXPECT_EQ(full->total_pairs, 1);
    frame.span(kAtom_x)[1] = 5.0;
    nl.launch({ctx, frame, 0, 3});
    EXPECT_EQ(full->total_pairs, 0);
    EXPECT_EQ(half->total_pairs, 0);
}
#endif

// Repeated single passes may change an image even with stationary owners.
// The distance test is strict at the reach, including for a new default skin.
TEST(NeighborList, LaunchRechecksImagesAndReachAcrossBuilds)
{
    auto frame = two_atoms();
    frame.set_nlocal(1);
    frame.set_nghost(1);
    cpu::Context ctx;
    cpu::NeighborList<> nl(1.0);
    nl.apply_default_skin(0.5);
    nl.configure_lists(true, true);
    const auto check = [&](int count) {
        nl.build({ctx, frame});
        EXPECT_TRUE(nl.decide_reneighbor(ctx, frame, true));
        const auto version = nl.pairs().version;
        nl.launch({ctx, frame});
        EXPECT_GT(nl.pairs().version, version);
        EXPECT_EQ(nl.pairs().total_pairs, count);
        EXPECT_EQ(ctx.md.full_pair_list->total_pairs, count);
        nl.destroy({ctx, frame});
    };
    check(1);
    check(1);
    frame.span(kAtom_x)[1] = 2.5;
    check(0);
    nl.apply_default_skin(0.75);
    check(1);
}

// For a triclinic owner-image pair of unlike tag parity, the larger tag owns it.
TEST(NeighborList, LaunchRechecksTriclinicOwnershipAcrossBuilds)
{
    auto frame = two_atoms();
    frame.set_nlocal(1);
    frame.set_nghost(1);
    auto cell = Mat3::diagonal(10, 10, 10);
    cell(0, 1) = 1;
    frame.box.set_cell(cell);
    cpu::Context ctx;
    cpu::NeighborList<> nl(1.0, 0.3);
    frame.span(kAtom_tag)[1] = 2;
    for (int tag : {1, 3, 3, 1})
    {
        frame.span(kAtom_tag)[0] = tag;
        nl.build({ctx, frame});
        nl.launch({ctx, frame});
        EXPECT_EQ(nl.pairs().total_pairs, tag > 2 ? 1 : 0);
        nl.destroy({ctx, frame});
    }
#ifdef ATV_HAS_MC
    // Start MC on the same rows, then change only the owner tag on rollback.
    cpu::mc::Transaction proposal;
    ctx.mc.proposal = &proposal;
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, -1});
    EXPECT_EQ(nl.pairs().total_pairs, 0);
    frame.set_nghost(0);
    nl.launch({ctx, frame, 0, 0});
    frame.set_nghost(1);
    frame.span(kAtom_tag)[0] = 3;
    nl.launch({ctx, frame, 0, 0});
    EXPECT_EQ(nl.pairs().total_pairs, 1);
    nl.destroy({ctx, frame});
#endif
}

TEST(NeighborList, DestroyUnpublishesListAndAtomSort)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 10, false);
    nl.set_atom_sort(1000, std::nullopt, false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    ASSERT_NE(ctx.md.pair_list, nullptr);
    nl.destroy({ctx, frame});
    EXPECT_EQ(ctx.md.pair_list, nullptr);
    EXPECT_EQ(ctx.md.atom_sort, nullptr);
}

// ── configure_lists ──────────────────────────────────────────────────────

/// Half and full views coexist as distinct lists, a changed request forces
/// a rebuild inside the delay window, and dropping the full view
/// unpublishes it.
TEST(NeighborList, ConfigureListsPublishesRequestedViews)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 10, false);
    nl.set_atom_sort(1000, std::nullopt, false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    ASSERT_NE(ctx.md.pair_list, nullptr);
    EXPECT_EQ(ctx.md.pair_list->total_pairs, 1);
    nl.configure_lists(true, true);
    EXPECT_TRUE(nl.decide_reneighbor(ctx, frame, true));
    nl.launch({ctx, frame, 0, 0});
    ASSERT_NE(ctx.md.pair_list, nullptr);
    ASSERT_NE(ctx.md.full_pair_list, nullptr);
    EXPECT_NE(ctx.md.pair_list, ctx.md.full_pair_list);
    EXPECT_EQ(ctx.md.pair_list->total_pairs, 1);
    EXPECT_EQ(ctx.md.full_pair_list->total_pairs, 2);
    EXPECT_EQ(ctx.md.full_pair_list->n_rows, 2);
    nl.configure_lists(true, false);
    nl.launch({ctx, frame, 0, 1});
    EXPECT_EQ(ctx.md.full_pair_list, nullptr);
    EXPECT_EQ(ctx.md.pair_list->total_pairs, 1);
    nl.destroy({ctx, frame});
}

TEST(NeighborList, ConfigureListsRejectsGhostRowsWithoutFullList)
{
    cpu::NeighborList<> nl(2.0, 0.4, 1, 0, false);
    EXPECT_THROW(nl.configure_lists(true, false, true), std::invalid_argument);
}

#ifdef ATV_HAS_MPI
/// Ghost-centred rows of the full list can be switched on and off again on
/// a decomposed run; the owned row is the same either way.
TEST(NeighborList, ConfigureListsTogglesFullListGhostRows)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::md::mpi::DomainDecomposition dd;
    frame.set_nlocal(1);
    frame.set_nghost(1);
    dd.dims[0] = 2;
    dd.subhi[0] = 0.5;
    dd.subhi[1] = dd.subhi[2] = 1.0;
    // A distribution predicate only: this unit does not call communication.
    dd.cart_comm = MPI_COMM_WORLD;
    ctx.mpi_size = 2;
    ctx.md.dd = &dd;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 0, false);
    nl.configure_lists(false, true);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    for (bool ghost_rows : {false, true, false})
    {
        nl.configure_lists(false, true, ghost_rows);
        ctx.md.reneighbor = true;
        nl.launch({ctx, frame, 0, 0});
        ASSERT_NE(ctx.md.full_pair_list, nullptr);
        const auto& list = *ctx.md.full_pair_list;
        EXPECT_EQ(list.inum, 1);
        EXPECT_EQ(list.n_rows, ghost_rows ? 2 : 1);
        EXPECT_EQ(list.total_pairs, ghost_rows ? 2 : 1);
        ASSERT_EQ(list.numneigh[0], 1);
        EXPECT_EQ(list.neighbors[list.firstneigh[0]], 1);
    }
    nl.destroy({ctx, frame});
}
#endif

// ── decide_reneighbor: LAMMPS cadence ────────────────────────────────────

TEST(NeighborList, DecideReneighborWithCheckNoRebuildsWhenDelayExpires)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(/*cutoff=*/2.0, /*skin=*/0.4, /*every=*/1,
                           /*delay=*/10, /*check=*/false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    ASSERT_EQ(nl.n_rebuilds(), 1);

    for (int s = 1; s <= 9; ++s)
    {
        const bool nflag = nl.decide_reneighbor(ctx, frame, true);
        EXPECT_FALSE(nflag) << "step " << s;
        ctx.md.reneighbor = nflag;
        if (nflag)
            nl.launch({ctx, frame, 0, s});
        EXPECT_EQ(nl.n_rebuilds(), 1) << "step " << s;
    }
    const bool tenth = nl.decide_reneighbor(ctx, frame, true);
    EXPECT_TRUE(tenth);
    ctx.md.reneighbor = tenth;
    nl.launch({ctx, frame, 0, 10});
    EXPECT_EQ(nl.n_rebuilds(), 2);
}

// LAMMPS e8c4c278a8 `neigh_modify` defaults (src/neighbor.cpp:122): every 1
// delay 0 check yes. A deferred check is not safe for MD: a bead that moves
// past half the skin inside the delay window meets partners the list lacks.
TEST(NeighborList, DecideReneighborChecksDisplacementFromFirstStepByDefault)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(/*cutoff=*/2.0, /*skin=*/0.4);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    EXPECT_FALSE(nl.decide_reneighbor(ctx, frame, true));
    frame.span(kAtom_x)[0] += 0.25; // > skin / 2
    EXPECT_TRUE(nl.decide_reneighbor(ctx, frame, true));
}

TEST(NeighborList, DecideReneighborChecksOnlyOwnersWithoutFoldingMotion)
{
    auto frame = two_atoms();
    frame.set_nlocal(1);
    frame.set_nghost(1);
    cpu::Context context;
    cpu::NeighborList<> neighbors(2.0, 0.4, 1, 0, true);
    neighbors.build({context, frame});
    neighbors.launch({context, frame, 0, 0});
    frame.span(kAtom_x)[1] += 0.5;
    EXPECT_FALSE(neighbors.decide_reneighbor(context, frame, true));
    // Integrators preserve continuous coordinates between rebuilds. Folding
    // this displacement by PBC would hide a real stale neighbor list.
    frame.span(kAtom_x)[0] += 10.0;
    EXPECT_TRUE(neighbors.decide_reneighbor(context, frame, true));
}

// ── decide_reneighbor: geometry gate ─────────────────────────────────────

TEST(NeighborList, DecideReneighborRebuildsOnDirtyPartitionDuringDelay)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 10, false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    cpu::md::mpi::DomainDecomposition dd;
#ifdef ATV_HAS_MPI
    // A communicator is part of the spatial-DD contract (no collective here).
    dd.cart_comm = MPI_COMM_SELF;
#endif
    ctx.md.dd = &dd;
    ctx.mpi_size = 2;
    EXPECT_FALSE(nl.decide_reneighbor(ctx, frame, true));
    dd.partition_dirty = true;
    EXPECT_TRUE(nl.decide_reneighbor(ctx, frame, true));
}

/// 0.8 Å of shear is past the 0.5 Å skin, so the list cannot be reused:
/// geometry invalidation bypasses every/delay with no atom displacement.
TEST(NeighborList, DecideReneighborRebuildsOnShearBeyondSkin)
{
    auto frame = eight_atoms();
    cpu::Context context;
    cpu::NeighborList<> neighbors(3.0, 0.5, 1000, 1000, true);
    neighbors.set_atom_sort(1000, std::nullopt, false);
    neighbors.build({context, frame});
    neighbors.launch({context, frame, 0, 0});
    Mat3 cell = frame.box.cell();
    cell(0, 1) = 0.8;
    frame.box.set_cell(cell);
    EXPECT_TRUE(neighbors.decide_reneighbor(context, frame, true));
    neighbors.destroy({context, frame});
}

TEST(NeighborList, DecideReneighborRebuildsOnScalingBeyondSkin)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 10, 20, true);
    nl.set_atom_sort(1000, std::nullopt, false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    EXPECT_FALSE(nl.decide_reneighbor(ctx, frame, true));
    // 5% of a 10 Å edge is 0.5 Å, past the 0.4 Å skin. A 0.1% Berendsen
    // step is not: see DecideReneighborKeepsCadenceUnderSubSkinScaling.
    frame.box.scale_isotropic(1.05);
    EXPECT_TRUE(nl.decide_reneighbor(ctx, frame, true));
    ctx.md.reneighbor = true;
    nl.launch({ctx, frame, 0, 0});
    EXPECT_FALSE(nl.strategy().grid_stale(frame));
    EXPECT_EQ(nl.n_rebuilds(), 2);
    EXPECT_FALSE(nl.decide_reneighbor(ctx, frame, true));
}

TEST(NeighborList, DecideReneighborKeepsCadenceUnderSubSkinScaling)
{
    auto frame = two_atoms();
    cpu::Context ctx;
    cpu::NeighborList<> nl(2.0, 0.4, 1, 10, true);
    nl.set_atom_sort(1000, std::nullopt, false);
    nl.build({ctx, frame});
    nl.launch({ctx, frame, 0, 0});
    frame.box.scale_isotropic(1.001);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[i] *= 1.001;
        frame.span(kAtom_y)[i] *= 1.001;
        frame.span(kAtom_z)[i] *= 1.001;
    }
    EXPECT_TRUE(nl.strategy().grid_stale(frame));
    EXPECT_LT(nl.strategy().lattice_drift(frame), nl.strategy().skin());
    EXPECT_FALSE(nl.decide_reneighbor(ctx, frame, true));
    EXPECT_EQ(nl.n_rebuilds(), 1);
}

TEST(NeighborList, DecideReneighborShrinksTriggerByStrainCornerMotion)
{
    // LAMMPS Neighbor::check_distance boxcheck: hi corner moves
    // |(0.1, 0.1, 0.1)| = 0.173, trigger 0.5 (0.4 - 0.173) = 0.113.
    const Mat3 strained = Mat3::diagonal(10.1, 10.1, 10.1);
    EXPECT_TRUE(decide_after(strained, 0.15));
    EXPECT_FALSE(decide_after(strained, 0.05));
    EXPECT_FALSE(decide_after(Mat3::diagonal(10, 10, 10), 0.15));
}

TEST(NeighborList, DecideReneighborShrinksTriggerByTiltCornerMotion)
{
    // An xy change of 0.15 moves four corners by 0.15: trigger
    // 0.5 (0.4 - 0.3) = 0.05.
    Mat3 tilted = Mat3::diagonal(10, 10, 10);
    tilted(0, 1) = 0.15;
    EXPECT_TRUE(decide_after(tilted, 0.08));
    EXPECT_FALSE(decide_after(tilted, 0.04));
}

TEST(NeighborList, DecideReneighborRebuildsWhenCellChangeConsumesSkin)
{
    // Every lattice vector moves 0.3 < skin (no lattice-drift rebuild), but
    // the hi corner moves 0.52 > skin.
    EXPECT_TRUE(decide_after(Mat3::diagonal(10.3, 10.3, 10.3), 0.0));
}

TEST(NeighborList, ProfileCategoryIsNeigh)
{
    EXPECT_EQ(cpu::NeighborList<>(2.0, 0.4).profile_category(), ProfileCategory::neigh);
}
