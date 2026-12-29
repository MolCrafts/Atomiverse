/// @file tests/cpu/neighbor/all_pairs_list.h
/// @brief A half list of every pair, for kernels tested without a driver.
#pragma once

#include <limits>

#include "atomiverse/cpu/neighbor/pair_list.h"

namespace atv_test
{

/// @param n Number of owned rows. Row i lists i+1 .. n-1; no periodic images.
/// @return List that covers any cutoff.
inline ATV::cpu::PairList all_pairs_half(int n)
{
    ATV::cpu::PairList p;
    p.cutoff = std::numeric_limits<double>::infinity();
    p.inum = n;
    p.n_rows = n;
    for (int i = 0; i < n; ++i)
    {
        p.ilist.push_back(i);
        p.firstneigh.push_back(static_cast<int>(p.neighbors.size()));
        p.numneigh.push_back(n - 1 - i);
        for (int j = i + 1; j < n; ++j)
            p.neighbors.push_back(j);
    }
    p.total_pairs = static_cast<int>(p.neighbors.size());
    p.version = 1;
    return p;
}

} // namespace atv_test
