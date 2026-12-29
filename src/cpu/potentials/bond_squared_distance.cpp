#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/resolve_bonds.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
BondSquaredDistance::BondSquaredDistance(const std::vector<double>& K, const std::vector<double>& r0) : r0_(r0)
{
    if (K.empty() || K.size() != r0.size())
        throw std::invalid_argument("BondSquaredDistance: supply matching nonempty K and r0 tables");
    coeffs_.reserve(K.size());
    for (std::size_t t = 0; t < K.size(); ++t)
    {
        const double squared = r0[t] * r0[t];
        if (!std::isfinite(K[t]) || !std::isfinite(squared) || r0[t] < 0)
            throw std::invalid_argument("BondSquaredDistance: K and r0² must be finite and r0 nonnegative");
        coeffs_.push_back({K[t], squared});
    }
}

std::vector<double> BondSquaredDistance::K() const
{
    std::vector<double> values(coeffs_.size());
    std::ranges::transform(coeffs_, values.begin(), &Coeff::k);
    return values;
}

void BondSquaredDistance::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void BondSquaredDistance::compute(const LaunchContext& ctx)
{
    const bool rebuild = cache_.stale(ctx);
    const auto invalid =
        rebuild ? internal::resolve_bonds(ctx, cache_, coeffs_.size(), "supply K and r0 for every zero-based bond type")
                : std::string_view{};
    // All ranks check together. A failed revision remains stale for retry.
    cache_.require_complete(ctx, "BondSquaredDistance", invalid);
    if (rebuild)
        cache_.mark_built(ctx);
    if (cache_.flat.empty())
        return;

    auto& f = ctx.frame;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const int* tuples = cache_.flat.data();
    const int n = static_cast<int>(cache_.flat.size() / 3);
    // Below half the shortest face height no lattice translation can shorten d.
    const double interior = 0.49 * std::min({f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});
    md::ForcePass pass(ctx);
    pass.for_each_chunk(
        n, cache_.rows, md::ForcePass::kMinTermsPerThread,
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
            for (std::ptrdiff_t t = begin; t < end; ++t)
            {
                const int i = tuples[3 * t];
                const int j = tuples[3 * t + 1];
                const auto& coeff = coeffs_[tuples[3 * t + 2]];
                double dx = static_cast<double>(x[i]) - x[j];
                double dy = static_cast<double>(y[i]) - y[j];
                double dz = static_cast<double>(z[i]) - z[j];
                double rsq = dx * dx + dy * dy + dz * dz;
                if (!(rsq < interior * interior))
                {
                    f.box.min_image(dx, dy, dz);
                    rsq = dx * dx + dy * dy + dz * dz;
                }
                const double q = rsq - coeff.r0_squared;
                const double p = coeff.k * q;
                energy += p * q;
                // -dE/dd = -4 K q d, including at zero separation.
                const double fx = -4 * p * dx;
                const double fy = -4 * p * dy;
                const double fz = -4 * p * dz;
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

void BondSquaredDistance::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
