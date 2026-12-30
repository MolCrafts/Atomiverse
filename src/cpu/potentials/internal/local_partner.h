#pragma once

#include "atomiverse/cpu/potentials/resolve_view.h"

#include <utility>

namespace ATV::cpu::internal
{
// On one rank, periodic images repeat owned tags. Probe only the owned
// prefix and verify each candidate, even when a halo follows it. Gaps,
// permutations, incomplete indices and distributed layouts use the map.
inline auto local_partner(const LaunchContext& ctx, const md::ResolveView& rv)
{
    const auto tags = std::as_const(ctx.frame).span(kAtom_tag);
    const auto n = rv.n_local();
    const bool local =
        !multi_rank_dd(ctx.runtime) && ctx.frame.meta.get(kTagIndex).size() == static_cast<std::size_t>(n);
    const std::uint64_t extent = local ? n : 0;
    const std::uint64_t first = n ? tags[0] : 0;
    return [tags, extent, first, &rv](TagInt partner) {
        const std::uint64_t row = static_cast<std::uint64_t>(partner) - first;
        return row < extent && tags[row] == partner ? static_cast<int>(row) : rv.resolve(partner);
    };
}
} // namespace ATV::cpu::internal
