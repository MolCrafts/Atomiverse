#include "atomiverse/cpu/potentials/bond_squared_distance.h"
#include "internal/radial_bonds.h"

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

void BondSquaredDistance::build(const BuildContext& ctx) { internal::reserve_bonds(ctx, cache_); }

void BondSquaredDistance::compute(const LaunchContext& ctx)
{
    internal::radial_bonds(ctx, cache_, coeffs_.size(), "BondSquaredDistance", [&](int type, double rsq) {
        const auto& coeff = coeffs_[type];
        const double q = rsq - coeff.r0_squared;
        const double p = coeff.k * q;
        // -dE/dd = -4 K q d, including at zero separation.
        return std::pair{p * q, -4 * p};
    });
}

void BondSquaredDistance::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
