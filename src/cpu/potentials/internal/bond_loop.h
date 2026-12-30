#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace ATV::cpu::internal
{
// Each owned tuple contributes once. The radial law takes (type, r²) and
// returns (energy, force multiplier on the minimum-image displacement).
// An inactive bond returns nullopt and stays in the cache for the next step.
// A batch kernel can consume a prefix of each chunk and return the first
// remaining tuple. The scalar law handles the rest, including partial batches.
template <class RadialLaw, class Batches>
void bond_loop(const LaunchContext& ctx, const md::BondedTuples& cache, RadialLaw evaluate, const Batches& batches)
{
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
                double dx = static_cast<double>(x[i]) - x[j];
                double dy = static_cast<double>(y[i]) - y[j];
                double dz = static_cast<double>(z[i]) - z[j];
                double rsq = dx * dx + dy * dy + dz * dz;
                if (!(rsq < interior * interior))
                {
                    f.box.min_image(dx, dy, dz);
                    rsq = dx * dx + dy * dy + dz * dz;
                }
                const std::optional<std::pair<double, double>> result = evaluate(tuples[3 * t + 2], rsq);
                if (!result)
                    continue;
                const auto [value, scale] = *result;
                energy += value;
                if (scale == 0) // A rejected geometry must not multiply zero by nonfinite displacements.
                    continue;
                const double fx = scale * dx;
                const double fy = scale * dy;
                const double fz = scale * dz;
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
