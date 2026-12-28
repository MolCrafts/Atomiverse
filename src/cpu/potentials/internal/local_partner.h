#pragma once

#include "atomiverse/cpu/potentials/resolve_view.h"

#include <utility>

namespace ATV::cpu::internal {
// Rebuilding tuples after a topology edit often leaves consecutive local
// tags in row order. Verify each candidate, keeping the map authoritative
// for gaps, permutations, incomplete indices and ghost layouts.
inline auto local_partner(const LaunchContext& ctx, const md::ResolveView& rv) {
    const auto tags = std::as_const(ctx.frame).span(kAtom_tag);
    const auto n = rv.n_local();
    const bool local =
        !multi_rank_dd(ctx.runtime) && n == rv.n_force()
        && ctx.frame.meta.get(kTagIndex).size() == static_cast<std::size_t>(n);
    const std::uint64_t extent = local ? n : 0;
    const std::uint64_t first = n ? tags[0] : 0;
    return [tags, extent, first, &rv](TagInt partner) {
        const std::uint64_t row = static_cast<std::uint64_t>(partner) - first;
        return row < extent && tags[row] == partner ? static_cast<int>(row)
                                                    : rv.resolve(partner);
    };
}
} // namespace ATV::cpu::internal
