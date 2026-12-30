/// @file cpu/potentials/bond_harmonic.cpp
/// @brief CPU BondHarmonic — V = K(r − r₀)² implementation.

#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/device/team.h"
#include "internal/harmonic_stretch.h"
#include "internal/local_partner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ATV::cpu
{

BondHarmonic::BondHarmonic(std::vector<double> K, std::vector<double> r0) : K_(std::move(K)), r0_(std::move(r0))
{
    if (K_.size() != r0_.size())
        throw std::invalid_argument("BondHarmonic: K and r0 must have the same length");
}

void BondHarmonic::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    // Chunk accumulators are sized to the full backing-store capacity
    // (`nmax`); only the live `[0, n_force)` rows are touched per step (a
    // partner row may be a ghost, so the range must span owners + ghosts).
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void BondHarmonic::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const auto num_bond = f.span(kAtom_num_bond);
    const auto bond_atom = f.span(kAtom_bond_atom);
    const auto bond_type = f.span(kAtom_bond_type);

    // Single source of truth for owned/ghost counts + bounded tag→local
    // resolution. `n_local` = owners to iterate; `n_force` = owners + ghosts,
    // the extent the chunk force buffers and the reduction touch (NOT
    // `Frame::n_total()`, which is the global atom count in multi-rank).
    // `resolve()` returns -1 for any tag that is absent or maps outside
    // `[0, n_force)`; incomplete topology fails collectively before evaluation.
    const md::ResolveView rv(ctx);
    const int nlocal = rv.n_local();

    // Tuple cache: tag→local hash resolution happens only when row
    // indices may have moved (migration / halo full rebuild), not every
    // step. Layout: {i, j, type} per bond.
    std::string_view issue;
    int invalid_type = 0;
    const bool rebuild = cache_.stale(ctx);
    if (rebuild)
    {
        const auto slots = f.meta.get(kBondPerAtom);
        const auto resolve = internal::local_partner(ctx, rv);
        cache_.invalidate();
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        for (int i = 0; i < nlocal; ++i)
        {
            const int nb = num_bond[i];
            if (nb < 0 || nb > slots)
            {
                issue = "num_bond must lie between zero and bond_per_atom";
                break;
            }
            for (int m = 0; m < nb; ++m)
            {
                const auto key = cache_.coefficient(bond_type(i, m));
                if (!key)
                    continue;
                const int type = *key;
                if (type < 0 || static_cast<std::size_t>(type) >= K_.size())
                {
                    invalid_type = 1;
                    continue;
                }
                const int j = resolve(bond_atom(i, m));
                if (j < 0)
                {
                    ++cache_.dropped_at_build;
                    continue;
                }
                cache_.flat.push_back(i);
                cache_.flat.push_back(j);
                cache_.flat.push_back(type);
            }
        }
    }
#ifdef ATV_HAS_MPI
    // A peer may be rebuilding even when our own cache is current.
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &invalid_type, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (invalid_type)
    {
        cache_.clear();
        throw std::invalid_argument(
            "Harmonic stretch: supply a coefficient row for each raw bond type starting at zero");
    }
    cache_.require_complete(ctx, "Harmonic stretch", issue);
    if (rebuild)
    {
        cache_.mark_built(ctx);
    }
    internal::harmonic_stretch(ctx, cache_, rv.n_force(), K_, [&](std::ptrdiff_t, int type) { return r0_[type]; });
}

void BondHarmonic::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }

} // namespace ATV::cpu
