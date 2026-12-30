#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "local_partner.h"

#include <algorithm>
#include <span>
#include <string_view>
#include <utility>

namespace ATV::cpu::internal
{
// Resolve the three partners of each j-owned tuple once per row revision.
// Leave the cache unbound if any rank fails, even on a retry with the old Frame.
inline void resolve_dihedrals(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types,
                              const char* style, std::string_view issue = {}, std::span<const std::size_t> offsets = {})
{
    if (!issue.empty() || !cache.stale(ctx))
    {
        cache.require_complete(ctx, style, issue);
        return;
    }
    md::BondedTupleCache fresh;
    fresh.flat.swap(cache.flat);
    cache = std::move(fresh);
    cache.flat.clear();
    const auto& f = ctx.frame;
    const auto count = f.span(kAtom_num_dihedral);
    const auto atom = f.span(kAtom_dihedral_atom);
    const auto type = f.span(kAtom_dihedral_type);
    const auto width = f.meta.get(kDihedralPerAtom);
    const md::ResolveView view(ctx);
    const auto resolve = local_partner(ctx, view);
    if (width < 0 || width > atom.cols() / 3 || width > type.cols())
        issue = "reserve the declared dihedral slots on the Frame";
    for (int j = 0; j < view.n_local() && issue.empty(); ++j)
    {
        if (count[j] < 0 || count[j] > width ||
            static_cast<std::size_t>(count[j]) > (cache.flat.capacity() - cache.flat.size()) / 5)
        {
            issue = "invalid tuple count or topology exceeds setup capacity";
            break;
        }
        for (int m = 0; m < count[j]; ++m)
        {
            const int t = type(j, m);
            if (t < 0 || static_cast<std::size_t>(t) >= types || (!offsets.empty() && offsets[t] == offsets[t + 1]))
            {
                issue = "supply coefficients for every zero-based dihedral type";
                break;
            }
            const int i = resolve(atom(j, 3 * m));
            const int k = resolve(atom(j, 3 * m + 1));
            const int l = resolve(atom(j, 3 * m + 2));
            if (i < 0 || k < 0 || l < 0)
            {
                ++cache.dropped_at_build;
                continue;
            }
            cache.flat.insert(cache.flat.end(), {i, j, k, l, t});
            cache.rows = std::max({cache.rows, i + 1, j + 1, k + 1, l + 1});
        }
    }
    cache.require_complete(ctx, style, issue);
    cache.mark_built(ctx);
}
} // namespace ATV::cpu::internal
