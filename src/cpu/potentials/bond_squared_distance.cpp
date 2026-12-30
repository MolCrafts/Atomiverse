#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "atomiverse/cpu/device/team.h"
#include "internal/bond_loop.h"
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
    internal::bond_loop(ctx, cache_, [&](int type, double rsq) {
        const auto& coeff = coeffs_[type];
        const double q = rsq - coeff.r0_squared;
        const double p = coeff.k * q;
        // -dE/dd = -4 K q d, including at zero separation.
        return std::pair{p * q, -4 * p};
    });
}

void BondSquaredDistance::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
