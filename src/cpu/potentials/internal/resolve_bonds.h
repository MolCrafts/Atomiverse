#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "local_partner.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace ATV::cpu::internal
{
// Resolve each owned bond once. The caller validates completeness before
// committing the cache revision, including after a failed rebind.
inline std::string_view resolve_bonds(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t type_count,
                                      std::string_view type_error)
{
    const auto& f = ctx.frame;
    const md::ResolveView view(ctx);
    const auto counts = f.span(kAtom_num_bond);
    const auto slots = f.meta.get(kBondPerAtom);
    std::size_t total = 0;
    for (int i = 0; i < view.n_local(); ++i)
    {
        if (counts[i] < 0 || counts[i] > slots)
            return "invalid bond count, keep num_bond in [0, bond_per_atom]";
        total += counts[i];
    }
    if (total > cache.flat.capacity() / 3 || total > std::numeric_limits<int>::max())
        return "bond topology exceeds reserved storage, start a new run after expanding the Frame";

    // Keep the allocation but discard the old Frame identity before writing
    // any tuples. A failed rebind must not publish a partial cache on return.
    md::BondedTupleCache fresh;
    fresh.flat.swap(cache.flat);
    cache = std::move(fresh);
    cache.flat.clear();
    if (!total)
        return {};
    const auto partners = f.span(kAtom_bond_atom);
    const auto types = f.span(kAtom_bond_type);
    if (slots > partners.cols() || slots > types.cols())
        return "bond_per_atom exceeds the topology column width, reserve bond storage on the Frame";
    const auto resolve = internal::local_partner(ctx, view);
    for (int i = 0; i < view.n_local(); ++i)
    {
        for (int m = 0; m < counts[i]; ++m)
        {
            const int type = types(i, m);
            if (type < 0 || static_cast<std::size_t>(type) >= type_count)
                return type_error;
            const int j = resolve(partners(i, m));
            if (j < 0)
            {
                ++cache.dropped_at_build;
                continue;
            }
            cache.flat.insert(cache.flat.end(), {i, j, type});
            cache.rows = std::max({cache.rows, i + 1, j + 1});
        }
    }
    return {};
}

} // namespace ATV::cpu::internal
