#pragma once

#include "atomiverse/cpu/device/team.h"
#include "bond_loop.h"
#include "resolve_bonds.h"

#include <cstddef>
#include <string_view>

namespace ATV::cpu::internal
{
inline void reserve_bonds(const BuildContext& ctx, md::BondedTupleCache& cache)
{
    cache.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// The radial law returns (energy, -U'(r)/r) given the raw type and squared distance.
// The engine halo provides positions and tags and reduces the partner forces.
template <class Law, class Batches = std::nullptr_t>
void radial_bonds(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types, const char* name, Law law,
                  std::string_view type_error = "supply K and r0 for every zero-based bond type",
                  Batches batches = nullptr)
{
    const bool rebuild = cache.stale(ctx);
    const auto invalid = rebuild ? internal::resolve_bonds(ctx, cache, types, type_error) : std::string_view{};
    // All ranks check together. A failed revision remains stale for retry.
    cache.require_complete(ctx, name, invalid);
    if (rebuild)
        cache.mark_built(ctx);
    bond_loop(ctx, cache, law, batches);
}
} // namespace ATV::cpu::internal
