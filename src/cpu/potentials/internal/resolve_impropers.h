#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "local_partner.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string_view>
#include <utility>

namespace ATV::cpu::internal
{
// J owns each tuple and stores the I,K,L tags in that order. All ranks
// must check completeness even if only one rank rebuilt its local cache.
inline void resolve_impropers(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t type_count,
                              const char* kernel)
{
    const bool rebuild = cache.stale(ctx);
    const auto resolve = [&]() -> std::string_view {
        // Invalidate the old identity even on failure, keeping the reserved storage.
        md::BondedTupleCache fresh;
        fresh.flat.swap(cache.flat);
        cache = std::move(fresh);
        cache.flat.clear();
        const auto& f = ctx.frame;
        const auto count = f.span(kAtom_num_improper);
        const auto partners = f.span(kAtom_improper_atom);
        const auto types = f.span(kAtom_improper_type);
        const md::ResolveView view(ctx);
        const auto partner = local_partner(ctx, view);
        const auto slots = f.meta.get(kImproperPerAtom);
        if (slots < 0 || slots > types.cols() || slots > partners.cols() / 3)
            return "reserve the declared improper slots on the Frame";
        const auto limit = std::min<std::size_t>(cache.flat.capacity() / 5, std::numeric_limits<int>::max());
        for (int j = 0; j < view.n_local(); ++j)
        {
            if (count[j] < 0 || count[j] > slots)
                return "invalid improper count, reserve topology on the Frame";
            if (cache.flat.size() / 5 + count[j] > limit)
                return "improper topology exceeds reserved storage, start a new run after expanding the Frame";
            for (int m = 0; m < count[j]; ++m)
            {
                const int type = types(j, m);
                if (type < 0 || static_cast<std::size_t>(type) >= type_count)
                    return "supply coefficients for every zero-based improper type";
                const int i = partner(partners(j, 3 * m));
                const int k = partner(partners(j, 3 * m + 1));
                const int l = partner(partners(j, 3 * m + 2));
                if (i < 0 || k < 0 || l < 0)
                {
                    ++cache.dropped_at_build;
                    continue;
                }
                cache.flat.insert(cache.flat.end(), {i, j, k, l, type});
                cache.rows = std::max({cache.rows, i + 1, j + 1, k + 1, l + 1});
            }
        }
        return {};
    };
    cache.require_complete(ctx, kernel, rebuild ? resolve() : std::string_view{});
    if (rebuild)
        cache.mark_built(ctx);
}
} // namespace ATV::cpu::internal
