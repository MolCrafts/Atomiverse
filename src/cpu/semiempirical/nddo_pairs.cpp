/// @file src/cpu/semiempirical/nddo_pairs.cpp
#include "nddo_pairs.h"

#include <algorithm>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical::internal
{
NddoPairs::NddoPairs(const NDDOSystem& system, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                     std::span<const int> retained)
    : rows_(retained.empty() ? system.neighbors.pairs() : retained)
{
    const auto n = system.atoms.size();
    if (rows_.size() == n * (n - 1) / 2)
        return;
    if (!x || !y || !z || !rows_.empty())
        throw std::runtime_error("NDDO requires complete molecular NeighborList rows");
    Frame positions(static_cast<LocalInt>(n));
    std::copy_n(x, n, positions.span(kAtom_x).data());
    std::copy_n(y, n, positions.span(kAtom_y).data());
    std::copy_n(z, n, positions.span(kAtom_z).data());
    NddoNeighbors neighbors;
    neighbors.prepare(positions);
    local_ = std::move(neighbors).take_pairs();
    rows_ = local_;
}
} // namespace ATV::cpu::semiempirical::internal
