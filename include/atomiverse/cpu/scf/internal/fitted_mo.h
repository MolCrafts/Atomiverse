#pragma once
#include "atomiverse/cpu/scf/dense_matrix.h"
#include <algorithm>

namespace ATV::cpu::scf::internal
{
/// Lower triangle in row order, with symmetric addressing.
inline int symmetric_pair(int p, int q)
{
    const int hi = std::max(p, q);
    return hi * (hi + 1) / 2 + std::min(p, q);
}

/// Transform Cartesian (nao², naux) factors into (naux, packed MO pairs).
RealMatrix fitted_mo(const RealMatrix& c, const RealMatrix& pairs);
} // namespace ATV::cpu::scf::internal
