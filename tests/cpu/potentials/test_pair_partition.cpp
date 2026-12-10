/// @file tests/cpu/potentials/test_pair_partition.cpp
/// @brief Unit tests of `md::PairRowPartition`
///        (cpu/potentials/pair_partition.h): team size, balanced rows and the
///        touched-row bound. The threaded pair kernels it drives are checked
///        against one thread in their own tests (`force_determinism_helpers.h`).
///
/// An all-pairs half list is the case the partition exists for: row i holds
/// N-1-i partners, so a static split over rows gives the first thread most of
/// the work, and ghost rows the list never names must not be swept.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_partition.h"

using namespace ATV;

namespace {

/// All-pairs half list over rows [0, n): row i holds i+1 .. n-1.
cpu::md::PairList all_pairs(int n) {
    cpu::md::PairList p;
    p.inum = n;
    p.n_rows = n;
    p.ilist.resize(n);
    p.numneigh.resize(n);
    p.firstneigh.resize(n);
    for (int i = 0; i < n; ++i) {
        p.ilist[i] = i;
        p.firstneigh[i] = static_cast<int>(p.neighbors.size());
        for (int j = i + 1; j < n; ++j)
            p.neighbors.push_back(j);
        p.numneigh[i] = n - 1 - i;
    }
    p.total_pairs = static_cast<int>(p.neighbors.size());
    p.version = 1;
    return p;
}

std::int64_t pairs_in(const cpu::md::PairList& p, int begin, int end) {
    std::int64_t s = 0;
    for (int ii = begin; ii < end; ++ii)
        s += p.numneigh[p.ilist[ii]];
    return s;
}

} // namespace

TEST(PairRowPartition, RangeTilesRowsAndBalancesPairs) {
    const auto p = all_pairs(700);
    cpu::md::PairRowPartition part;
    part.rebuild(p.inum, p.ilist.data(), p.numneigh.data(), p.firstneigh.data(),
                 p.neighbors.data());
    ASSERT_EQ(part.total(), p.total_pairs);
    for (int team : {1, 2, 3, 4, 7}) {
        int next = 0;
        const double share = static_cast<double>(part.total()) / team;
        for (int t = 0; t < team; ++t) {
            const auto [b, e] = part.range(t, team);
            EXPECT_EQ(b, next) << "rows must tile without gap or overlap";
            EXPECT_LE(b, e);
            next = e;
            // Each share is within one row (the longest, N-1 pairs) of equal.
            EXPECT_NEAR(static_cast<double>(pairs_in(p, b, e)), share,
                        static_cast<double>(p.inum));
        }
        EXPECT_EQ(next, p.inum);
    }
}

TEST(PairRowPartition, TeamIsEveryThreadOrOne) {
    // A list opens every thread or runs serially, never a count in between:
    // libgomp ends the surplus threads of a smaller team and starts new ones
    // for the next larger one (`device::team_for`).
    using Part = cpu::md::PairRowPartition;
    cpu::md::PairRowPartition part;
    const auto small = all_pairs(40); // 780 pairs
    part.rebuild(small.inum, small.ilist.data(), small.numneigh.data(),
                 small.firstneigh.data(), small.neighbors.data());
    EXPECT_EQ(part.team(10), 1) << "a small list runs on one thread";

    auto big = all_pairs(700); // 244,650 pairs over 700 rows
    part.rebuild(big.inum, big.ilist.data(), big.numneigh.data(),
                 big.firstneigh.data(), big.neighbors.data());
    for (int threads : {2, 3, 16, 64, 1000})
        EXPECT_EQ(part.team(threads), threads)
            << "the whole team, however few pairs each thread gets";
    EXPECT_EQ(part.team(0), 1);
    EXPECT_EQ(part.chunks(1), 1);
    EXPECT_EQ(part.chunks(4) % 4, 0) << "whole chunks per thread";

    // The same pairs scattering into far more rows (one partner moved to a
    // distant ghost) cost every thread a larger buffer: one chunk each, and
    // once two threads' buffers outweigh the pairs, one thread.
    big.neighbors[big.firstneigh[0]] = 60000;
    part.rebuild(big.inum, big.ilist.data(), big.numneigh.data(),
                 big.firstneigh.data(), big.neighbors.data());
    ASSERT_EQ(part.n_touch(), 60001);
    ASSERT_GE(part.total(),
              2 * (Part::kForkEntries + 60001 * Part::kEntriesPerBufferRow));
    EXPECT_EQ(part.team(64), 64);
    EXPECT_EQ(part.chunks(4), 4);
    big.neighbors[big.firstneigh[0]] = 130000;
    part.rebuild(big.inum, big.ilist.data(), big.numneigh.data(),
                 big.firstneigh.data(), big.neighbors.data());
    ASSERT_LT(part.total(),
              2 * (Part::kForkEntries + 130001 * Part::kEntriesPerBufferRow));
    EXPECT_EQ(part.team(64), 1);
}

TEST(PairRowPartition, NTouchIsOnePastHighestNamedRow) {
    // Rows 0..2 name partners up to 5; rows past that (ghosts) are untouched.
    cpu::md::PairList p;
    p.inum = 3;
    p.ilist = {0, 1, 2};
    p.numneigh = {2, 1, 0, 0, 0, 0, 0, 0};
    p.firstneigh = {0, 2, 3, 3, 3, 3, 3, 3};
    p.neighbors = {1, 5, 2};
    p.total_pairs = 3;
    cpu::md::PairRowPartition part;
    part.rebuild(p.inum, p.ilist.data(), p.numneigh.data(), p.firstneigh.data(),
                 p.neighbors.data());
    EXPECT_EQ(part.n_touch(), 6);
}
