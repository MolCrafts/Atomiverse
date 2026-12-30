#pragma once

#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "resolve_bonds.h"

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>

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
// A batch kernel may consume a prefix of each chunk and return the first
// remaining tuple. The scalar law handles the rest, including partial batches.
template <class Law, class Batches = std::nullptr_t>
void radial_bonds(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types, const char* name, Law law,
                  Batches batches = nullptr)
{
    const bool rebuild = cache.stale(ctx);
    const auto invalid =
        rebuild ? internal::resolve_bonds(ctx, cache, types, "supply a coefficient row for every zero-based bond type")
                : std::string_view{};
    // All ranks check together. A failed revision remains stale for retry.
    cache.require_complete(ctx, name, invalid);
    if (rebuild)
        cache.mark_built(ctx);
    if (cache.flat.empty())
        return;

    auto& f = ctx.frame;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const int* tuples = cache.flat.data();
    const int n = static_cast<int>(cache.flat.size() / 3);
    // Below half the shortest face height no lattice translation can shorten d.
    const double interior = 0.49 * std::min({f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});
    md::ForcePass pass(ctx);
    pass.for_each_chunk(
        n, cache.rows, md::ForcePass::kMinTermsPerThread,
        [&](int begin, int end) {
            if (begin == end || !ctx.forces_requested)
                return std::pair{0, 0};
            // Owners are sorted. A partner may lie outside the owner interval.
            int lo = tuples[3 * std::ptrdiff_t{begin}];
            int hi = tuples[3 * (std::ptrdiff_t{end} - 1)];
            for (std::ptrdiff_t t = begin; t < end; ++t)
            {
                lo = std::min(lo, tuples[3 * t + 1]);
                hi = std::max(hi, tuples[3 * t + 1]);
            }
            return std::pair{lo, hi + 1};
        },
        [&](int chunk, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 virial;
            if constexpr (!std::is_same_v<Batches, std::nullptr_t>)
                begin = batches(tuples, x, y, z, begin, end, rows, energy, virial);
            for (std::ptrdiff_t t = begin; t < end; ++t)
            {
                const int i = tuples[3 * t];
                const int j = tuples[3 * t + 1];
                const int type = tuples[3 * t + 2];
                double dx = static_cast<double>(x[i]) - x[j];
                double dy = static_cast<double>(y[i]) - y[j];
                double dz = static_cast<double>(z[i]) - z[j];
                double rsq = dx * dx + dy * dy + dz * dz;
                if (!(rsq < interior * interior))
                {
                    f.box.min_image(dx, dy, dz);
                    rsq = dx * dx + dy * dy + dz * dz;
                }
                const auto [value, g] = law(type, rsq);
                energy += value;
                if (g == 0) // A rejected geometry must not multiply zero by nonfinite displacements.
                    continue;
                const double fx = g * dx;
                const double fy = g * dy;
                const double fz = g * dz;
                if (ctx.forces_requested)
                {
                    rows.fx[i] += fx;
                    rows.fx[j] -= fx;
                    rows.fy[i] += fy;
                    rows.fy[j] -= fy;
                    rows.fz[i] += fz;
                    rows.fz[j] -= fz;
                }
                if (ctx.stress_requested)
                    virial.add_pair(dx, dy, dz, fx, fy, fz);
            }
            pass.store(chunk, energy, virial);
        });
    const double energy = pass.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyBond) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu::internal
