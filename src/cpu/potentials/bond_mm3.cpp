#include "atomiverse/cpu/potentials/bond_mm3.h"
#include "internal/radial_bonds.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
BondMM3::BondMM3(std::vector<double> K, std::vector<double> r0) : K_(std::move(K)), r0_(std::move(r0))
{
    if (K_.empty() || K_.size() != r0_.size())
        throw std::invalid_argument("BondMM3: supply matching nonempty K and r0 tables");
    for (std::size_t t = 0; t < K_.size(); ++t)
    {
        if (!std::isfinite(K_[t]) || !std::isfinite(r0_[t]) || r0_[t] < 0)
            throw std::invalid_argument("BondMM3: K and r0 must be finite and r0 nonnegative");
    }
}

void BondMM3::build(const BuildContext& ctx)
{
    const auto& units = ctx.runtime.units;
    (void)units.physical();
    a_ = 2.55 / units.length_from_angstrom(1.);
    internal::reserve_bonds(ctx, cache_);
}

void BondMM3::compute(const LaunchContext& ctx)
{
    const bool gradient = ctx.forces_requested || ctx.stress_requested;
    internal::radial_bonds(ctx, cache_, K_.size(), "BondMM3", [&](int type, double rsq) {
        const double r = std::sqrt(rsq);
        const double d = r - r0_[type];
        const double u = a_ * d;
        const double p = K_[type] * d;
        const double energy = p * d * (1 + u * (-1 + (7. / 12) * u));
        const double g = gradient && r > 0 ? -p * (2 + u * (-3 + (7. / 3) * u)) / r : 0;
        return std::pair{energy, g};
    });
}

void BondMM3::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
