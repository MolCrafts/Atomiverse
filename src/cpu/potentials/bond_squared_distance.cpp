#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/local_partner.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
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

std::string_view BondSquaredDistance::resolve_bonds(const LaunchContext& ctx)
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
    if (total > cache_.flat.capacity() / 3 || total > std::numeric_limits<int>::max())
        return "bond topology exceeds reserved storage, start a new run after expanding the Frame";

    // Keep the allocation but discard the old Frame identity before writing
    // any tuples. A failed rebind must not publish a partial cache on return.
    md::BondedTupleCache fresh;
    fresh.flat.swap(cache_.flat);
    cache_ = std::move(fresh);
    cache_.flat.clear();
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
            if (type < 0 || static_cast<std::size_t>(type) >= coeffs_.size())
                return "supply K and r0 for every zero-based bond type";
            const int j = resolve(partners(i, m));
            if (j < 0)
            {
                ++cache_.dropped_at_build;
                continue;
            }
            cache_.flat.insert(cache_.flat.end(), {i, j, type});
            cache_.rows = std::max({cache_.rows, i + 1, j + 1});
        }
    }
    return {};
}

void BondSquaredDistance::compute(const LaunchContext& ctx)
{
    const bool rebuild = cache_.stale(ctx);
    const auto invalid = rebuild ? resolve_bonds(ctx) : std::string_view{};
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
