/// @file tests/cpu/dynamics/test_atom_sort.cpp
/// @brief Unit tests of cpu/dynamics/atom_sort.h: the free functions
///        `sort_owned_atoms()` (spatial reorder of owned rows; tags,
///        positions and ghost rows stay bound) and `notify_sorted()`
///        (tag maps and generations after a reorder), and the cadence of
///        `AtomSortState::due()`.
#include <cmath>
#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

TEST(AtomSort, SortOwnedAtomsReordersBySpatialBinKeepingRowData)
{
    constexpr int n = 8;
    cpu::Frame f(n);
    // Deliberately scrambled order: far atoms interleaved.
    const double coords[n][3] = {
        {9.0, 0.1, 0.1}, {0.1, 0.1, 0.1}, {9.0, 9.0, 0.1}, {0.1, 9.0, 0.1},
        {0.1, 0.1, 9.0}, {9.0, 0.1, 9.0}, {0.1, 9.0, 9.0}, {9.0, 9.0, 9.0},
    };
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_x)[i] = coords[i][0];
        f.span(kAtom_y)[i] = coords[i][1];
        f.span(kAtom_z)[i] = coords[i][2];
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_mass)[i] = 1.0 + 0.01 * i;
    }
    f.box = cpu::Box::cubic(10.0);

    // Snapshot tag→position
    std::vector<double> xref(n);
    std::vector<double> yref(n);
    std::vector<double> zref(n);
    std::vector<int> typeref(n);
    for (int i = 0; i < n; ++i)
    {
        const int tag = static_cast<int>(f.span(kAtom_tag)[i]);
        xref[tag - 1] = f.span(kAtom_x)[i];
        yref[tag - 1] = f.span(kAtom_y)[i];
        zref[tag - 1] = f.span(kAtom_z)[i];
        typeref[tag - 1] = f.span(kAtom_type)[i];
    }

    const bool moved = cpu::md::sort_owned_atoms(f, n, /*binsize=*/5.0);
    EXPECT_TRUE(moved);

    // Every tag still carries its original coordinates / type.
    for (int i = 0; i < n; ++i)
    {
        const int tag = static_cast<int>(f.span(kAtom_tag)[i]);
        EXPECT_NEAR(f.span(kAtom_x)[i], xref[tag - 1], 1e-15);
        EXPECT_NEAR(f.span(kAtom_y)[i], yref[tag - 1], 1e-15);
        EXPECT_NEAR(f.span(kAtom_z)[i], zref[tag - 1], 1e-15);
        EXPECT_EQ(f.span(kAtom_type)[i], typeref[tag - 1]);
    }

    // Idempotent on already-sorted data (same binsize).
    EXPECT_FALSE(cpu::md::sort_owned_atoms(f, n, 5.0));
}

TEST(AtomSort, NotifySortedBumpsNeighborGenerationAndRebuildsTagMap)
{
    cpu::Frame f(4);
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_x)[i] = 0.1 * i;
        f.span(kAtom_y)[i] = 0.0;
        f.span(kAtom_z)[i] = 0.0;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
    }
    f.box = cpu::Box::cubic(4.0);
    cpu::md::mpi::DomainDecomposition dd;
    dd.bind(f);
    const auto g0 = dd.neighbor_generation;
    cpu::md::notify_sorted(&dd, f, /*swaps=*/nullptr);
    EXPECT_EQ(dd.neighbor_generation, g0 + 1);
    // Owner tag map always rebuilt after sort (specials / gather / bonded).
    EXPECT_EQ(dd.tag_to_local.size(), 4u);
}

TEST(AtomSort, SortOwnedAtomsKeepsTriclinicCoordinatesAndGhostRows)
{
    cpu::Frame frame(4);
    Mat3 h = Mat3::diagonal(5, 6, 7);
    h(0, 1) = -3;
    h(2, 0) = 2;
    frame.box.set_cell(h);
    std::vector<Vec3> positions;
    for (int i = 0; i < 4; ++i)
    {
        positions.push_back(frame.box.to_cartesian({.85 - .2 * i, .1 + .2 * i, .3}));
        frame.span(kAtom_x)[i] = positions.back()[0];
        frame.span(kAtom_y)[i] = positions.back()[1];
        frame.span(kAtom_z)[i] = positions.back()[2];
        frame.span(kAtom_tag)[i] = i + 1;
    }
    frame.grow(8);
    frame.set_nghost(1);
    frame.span(kAtom_x)[4] = 123;
    cpu::md::sort_owned_atoms(frame, 4, 1.0);
    for (int i = 0; i < 4; ++i)
    {
        const auto& expected = positions.at(frame.span(kAtom_tag)[i] - 1);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[i], expected[0]);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[i], expected[1]);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_z)[i], expected[2]);
    }
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[4], 123);
    EXPECT_FALSE(cpu::md::sort_owned_atoms(frame, 4, 1.0));
}

/// The FRAME's own tag index — not just the decomposition's mirror — must name
/// the post-sort rows. On a single rank that index is the ONLY tag→row map the
/// constraint solvers have (`FixRattle`, `FixSettle`), so a stale entry means
/// they hold three unrelated atoms rigid and the molecules quietly come apart.
TEST(AtomSort, NotifySortedRepublishesFrameTagIndex)
{
    constexpr int n = 8;
    cpu::Frame f(n);
    const double coords[n][3] = {
        {9.0, 0.1, 0.1}, {0.1, 0.1, 0.1}, {9.0, 9.0, 0.1}, {0.1, 9.0, 0.1},
        {0.1, 0.1, 9.0}, {9.0, 0.1, 9.0}, {0.1, 9.0, 9.0}, {9.0, 9.0, 9.0},
    };
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_x)[i] = coords[i][0];
        f.span(kAtom_y)[i] = coords[i][1];
        f.span(kAtom_z)[i] = coords[i][2];
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_mass)[i] = 1.0;
    }
    f.box = cpu::Box::cubic(10.0);
    f.rebuild_tag_index(0, n);

    cpu::md::mpi::DomainDecomposition dd;
    dd.bind(f);
    ASSERT_TRUE(cpu::md::sort_owned_atoms(f, n, /*binsize=*/5.0));
    cpu::md::notify_sorted(&dd, f, /*swaps=*/nullptr);

    const auto& index = f.meta.get(cpu::kTagIndex);
    ASSERT_EQ(index.size(), static_cast<std::size_t>(n));
    for (int row = 0; row < n; ++row)
        EXPECT_EQ(index.at(f.span(kAtom_tag)[row]), row);
}

/// …and it must do so **without** a decomposition. `notify_sorted` used to
/// early-return on `dd == nullptr` before touching the Frame index, so a
/// pipeline with sorting on and no DD would have kept a map naming the
/// pre-sort rows: no error, no NaN, every tag silently pointing at the wrong
/// atom. Unreachable today (`DomainRuntime::allocate` always makes a `dd`) —
/// which is precisely why it needs a gate rather than a comment.
TEST(AtomSort, NotifySortedRepublishesFrameTagIndexWithoutDecomposition)
{
    constexpr int n = 8;
    cpu::Frame f(n);
    const double coords[n][3] = {
        {9.0, 0.1, 0.1}, {0.1, 0.1, 0.1}, {9.0, 9.0, 0.1}, {0.1, 9.0, 0.1},
        {0.1, 0.1, 9.0}, {9.0, 0.1, 9.0}, {0.1, 9.0, 9.0}, {9.0, 9.0, 9.0},
    };
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_x)[i] = coords[i][0];
        f.span(kAtom_y)[i] = coords[i][1];
        f.span(kAtom_z)[i] = coords[i][2];
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_mass)[i] = 1.0;
    }
    f.box = cpu::Box::cubic(10.0);
    f.rebuild_tag_index(0, n);

    ASSERT_TRUE(cpu::md::sort_owned_atoms(f, n, /*binsize=*/5.0));
    cpu::md::notify_sorted(/*dd=*/nullptr, f, /*swaps=*/nullptr);

    const auto& index = f.meta.get(cpu::kTagIndex);
    ASSERT_EQ(index.size(), static_cast<std::size_t>(n));
    for (int row = 0; row < n; ++row)
        EXPECT_EQ(index.at(f.span(kAtom_tag)[row]), row);
}

/// The clock is the Driver step, assigned not incremented. A Minimize
/// line-search re-evaluation stamps the same step twice and must not advance
/// the cadence.
TEST(AtomSortState, DueDoesNotAdvanceCadenceOnRepeatedStep)
{
    cpu::md::AtomSortState s;
    s.configure(/*nfreq=*/2);

    s.advance_to(2);
    EXPECT_TRUE(s.due());
    s.advance_to(2); // same step again — line-search trial
    EXPECT_TRUE(s.due());
    s.mark_sorted();
    for (int trial = 0; trial < 3; ++trial)
    {
        s.advance_to(2);
        EXPECT_FALSE(s.due());
    }
    s.advance_to(4);
    EXPECT_TRUE(s.due());
}

/// Sort during setup, then on the requested nfreq cadence.
TEST(AtomSortState, DueFiresAtSetupThenEveryNfreqSteps)
{
    cpu::md::AtomSortState s;
    s.configure(/*nfreq=*/3);
    s.advance_to(0);
    EXPECT_TRUE(s.due());
    s.mark_sorted();
    s.advance_to(2);
    EXPECT_FALSE(s.due());
    s.advance_to(3);
    EXPECT_TRUE(s.due());
    s.mark_sorted();
    s.advance_to(5);
    EXPECT_FALSE(s.due());
    s.advance_to(6);
    EXPECT_TRUE(s.due());
}

TEST(AtomSortState, ConfigureRejectsInvalidCadenceOrBinsize)
{
    cpu::md::AtomSortState s;
    EXPECT_THROW(s.configure(0), std::invalid_argument);
    EXPECT_THROW(s.configure(1, 0.0), std::invalid_argument);
    EXPECT_THROW(s.configure(1, std::nan("")), std::invalid_argument);
}

TEST(AtomSortState, ResolvedBinsizeIsHalfTheCutoffUnlessChosen)
{
    cpu::md::AtomSortState s;
    EXPECT_DOUBLE_EQ(s.resolved_binsize(8.0), 4.0);
    s.configure(1, 1.5);
    EXPECT_DOUBLE_EQ(s.resolved_binsize(8.0), 1.5);
}
