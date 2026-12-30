#pragma once

#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/box_simd.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "resolve_bonds.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

// Gather by row and type, then scatter in tuple order because either
// endpoint can occur more than once per batch. Triclinic cells and
// incomplete batches retain the scalar walk.
template <class Law>
int radial_batches(const LaunchContext& ctx, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                   const int* tuples, int begin, int end, md::ForceRows rows, double& energy, md::Voigt6& virial,
                   const Law& law)
{
    using B = xsimd::batch<double>;
    using Id = xsimd::batch<std::int64_t>;
    constexpr int width = B::size;
    const auto& f = ctx.frame;
    if (!f.box.is_orthorhombic() || end - begin < width)
        return begin;
    B sum(0.);
    B stress[6] = {B(0.), B(0.), B(0.), B(0.), B(0.), B(0.)};
    int t = begin;
    for (; end - t >= width; t += width)
    {
        const int* batch = tuples + 3 * std::ptrdiff_t{t};
        alignas(Id) std::int64_t owners[width];
        alignas(Id) std::int64_t partners[width];
        alignas(Id) std::int64_t types[width];
        for (std::ptrdiff_t k = 0; k < width; ++k)
        {
            owners[k] = batch[3 * k];
            partners[k] = batch[3 * k + 1];
            types[k] = batch[3 * k + 2];
        }
        const Id i = Id::load_aligned(owners);
        const Id j = Id::load_aligned(partners);
        B dx = B::gather(x, i) - B::gather(x, j);
        B dy = B::gather(y, i) - B::gather(y, j);
        B dz = B::gather(z, i) - B::gather(z, j);
        f.box.min_image_batch(dx, dy, dz);
        const auto [value, g] = law(Id::load_aligned(types), dx * dx + dy * dy + dz * dz);
        sum += value;
        if (xsimd::all(g == B(0.))) // Rejected geometry can have nonfinite displacements.
            continue;
        const B fx = g * dx;
        const B fy = g * dy;
        const B fz = g * dz;
        if (ctx.forces_requested)
        {
            alignas(B) double ax[width];
            alignas(B) double ay[width];
            alignas(B) double az[width];
            fx.store_aligned(ax);
            fy.store_aligned(ay);
            fz.store_aligned(az);
            for (std::ptrdiff_t k = 0; k < width; ++k)
            {
                const int a = batch[3 * k];
                const int b = batch[3 * k + 1];
                rows.fx[a] += ax[k];
                rows.fx[b] -= ax[k];
                rows.fy[a] += ay[k];
                rows.fy[b] -= ay[k];
                rows.fz[a] += az[k];
                rows.fz[b] -= az[k];
            }
        }
        stress[0] += dx * fx;
        stress[1] += dy * fy;
        stress[2] += dz * fz;
        stress[3] += dx * fy;
        stress[4] += dx * fz;
        stress[5] += dy * fz;
    }
    // Reduce lanes within each chunk, then combine chunks in the usual order.
    // Energy and virial are checked to 1e-8 relative to the reference.
    energy = xsimd::reduce_add(sum);
    if (ctx.stress_requested)
    {
        for (int k = 0; k < 6; ++k)
            virial.v[k] = xsimd::reduce_add(stress[k]);
    }
    return t;
}

// The radial law returns (energy, -U'(r)/r) given the raw type and squared distance.
// The engine halo provides positions and tags and reduces the partner forces.
template <class Law>
void radial_bonds(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types, const char* name, Law law)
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
            if constexpr (std::is_invocable_v<Law, xsimd::batch<std::int64_t>, xsimd::batch<double>>)
                begin = radial_batches(ctx, x, y, z, tuples, begin, end, rows, energy, virial, law);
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
