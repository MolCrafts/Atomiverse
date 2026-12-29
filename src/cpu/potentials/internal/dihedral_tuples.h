#pragma once

#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "local_partner.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ATV::cpu::internal
{
inline void reserve_dihedrals(const BuildContext& ctx, md::BondedTupleCache& cache, const char* kernel)
{
    const std::size_t width = ctx.frame.meta.get(kDihedralPerAtom);
    const std::size_t capacity = ctx.frame.capacity();
    if (capacity && width > std::numeric_limits<int>::max() / 5 / capacity)
        throw std::length_error(std::string(kernel) + ": too many tuples");
    cache.flat.reserve(5 * capacity * width);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// The second atom owns each tuple. Check all ranks before publishing a new identity.
inline void resolve_dihedrals(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types,
                              const char* kernel, std::string_view missing_type)
{
    const auto& f = ctx.frame;
    const bool rebuild = cache.stale(ctx);
    std::string_view issue;
    if (rebuild)
    {
        const auto count = f.span(kAtom_num_dihedral);
        const auto atom = f.span(kAtom_dihedral_atom);
        const auto type = f.span(kAtom_dihedral_type);
        const md::ResolveView rv(ctx);
        const auto partner = local_partner(ctx, rv);
        cache.invalidate();
        cache.flat.clear();
        cache.dropped_at_build = 0;
        cache.rows = 0;
        for (int j = 0; j < rv.n_local(); ++j)
        {
            if (count[j] < 0 || count[j] > f.meta.get(kDihedralPerAtom) ||
                static_cast<std::size_t>(count[j]) > (cache.flat.capacity() - cache.flat.size()) / 5)
            {
                issue = "invalid tuple count or topology exceeds setup capacity";
                continue;
            }
            for (int m = 0; m < count[j]; ++m)
            {
                const int t = type(j, m);
                if (t < 0 || static_cast<std::size_t>(t) >= types)
                {
                    issue = missing_type;
                    continue;
                }
                const int i = partner(atom(j, 3 * m));
                const int k = partner(atom(j, 3 * m + 1));
                const int l = partner(atom(j, 3 * m + 2));
                if (i < 0 || k < 0 || l < 0)
                {
                    ++cache.dropped_at_build;
                    continue;
                }
                cache.flat.insert(cache.flat.end(), {i, j, k, l, t});
                cache.rows = std::max({cache.rows, i + 1, j + 1, k + 1, l + 1});
            }
        }
    }
    cache.require_complete(ctx, kernel, issue);
    if (rebuild)
        cache.mark_built(ctx);
}

inline void tally_dihedral(const LaunchContext& ctx, const dihedral_geom::Geometry& g, double derivative,
                           md::ForceRows tf, md::Voigt6& vir_local, const int* tuple, bool cosine = false)
{
    const int i1 = tuple[0];
    const int i2 = tuple[1];
    const int i3 = tuple[2];
    const int i4 = tuple[3];
    const auto project = cosine ? dihedral_geom::forces_from_dV_dcos : dihedral_geom::forces_from_dE_dphi;
    double f1x = 0;
    double f1y = 0;
    double f1z = 0;
    double f2x = 0;
    double f2y = 0;
    double f2z = 0;
    double f3x = 0;
    double f3y = 0;
    double f3z = 0;
    double f4x = 0;
    double f4y = 0;
    double f4z = 0;
    project(g, derivative, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z);

    if (ctx.forces_requested)
    {
        tf.fx[i1] += f1x;
        tf.fy[i1] += f1y;
        tf.fz[i1] += f1z;
        tf.fx[i2] += f2x;
        tf.fy[i2] += f2y;
        tf.fz[i2] += f2z;
        tf.fx[i3] += f3x;
        tf.fy[i3] += f3y;
        tf.fz[i3] += f3z;
        tf.fx[i4] += f4x;
        tf.fy[i4] += f4y;
        tf.fz[i4] += f4z;
    }

    if (ctx.stress_requested)
    {
        // Virial: (-b1)⊗F1 + b2⊗(F3+F4) + b3⊗F4.
        vir_local.add_pair(-g.b1x, -g.b1y, -g.b1z, f1x, f1y, f1z);
        vir_local.add_pair(g.b2x, g.b2y, g.b2z, f3x + f4x, f3y + f4y, f3z + f4z);
        vir_local.add_pair(g.b3x, g.b3y, g.b3z, f4x, f4y, f4z);
    }
}

} // namespace ATV::cpu::internal
