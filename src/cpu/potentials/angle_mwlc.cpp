#include "atomiverse/cpu/potentials/angle_mwlc.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
AngleMWLC::AngleMWLC(std::vector<double> K1, std::vector<double> K2, std::vector<double> mu,
                     std::vector<double> temperature)
    : k1_(std::move(K1)), k2_(std::move(K2)), mu_(std::move(mu)), temperature_(std::move(temperature))
{
    const auto n = k1_.size();
    if (!n || k2_.size() != n || mu_.size() != n || temperature_.size() != n)
        throw std::invalid_argument("AngleMWLC: supply four nonempty tables of equal length");
    for (std::size_t t = 0; t < n; ++t)
    {
        if (!std::isfinite(k1_[t]) || !std::isfinite(k2_[t]) || !std::isfinite(mu_[t]) ||
            !std::isfinite(temperature_[t]) || temperature_[t] <= 0)
            throw std::invalid_argument("AngleMWLC: supply finite coefficients and positive finite temperatures");
    }
}

void AngleMWLC::build(const BuildContext& ctx)
{
    rows_.resize(k1_.size());
    for (std::size_t t = 0; t < rows_.size(); ++t)
    {
        const double tau = ctx.runtime.units.thermal_energy(temperature_[t]);
        if (!std::isfinite(tau) || tau <= 0)
            throw std::invalid_argument("AngleMWLC: kB times temperature must be positive and finite in run units");
        rows_[t] = {k1_[t],
                    k2_[t],
                    std::max(0., -mu_[t]),
                    std::max(0., mu_[t]),
                    tau,
                    std::log1p(std::exp(-std::abs(mu_[t]) / tau))};
    }
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleMWLC::compute(const LaunchContext& ctx)
{
    // Farrell et al., Phys. Rev. Lett. 133, 148101 (2024). Subtract min(0, mu)
    // from both states at every bend. Factoring out the lower shifted energy
    // leaves one bounded weight z per angle, also used for dU/dcos(theta).
    internal::angle_loop(ctx, cache_, rows_.size(), "AngleMWLC", [&]<bool Gradient>(int type, double cosine) {
        const auto& p = rows_[type];
        const double s = 1 + cosine;
        const double b1 = p.k1 * s + p.offset1;
        const double b2 = p.k2 * s + p.offset2;
        const double z = std::exp(-std::abs(b2 - b1) / p.tau);
        const double energy = std::min(b1, b2) + p.tau * (p.log_partition0 - std::log1p(z));
        double slope = 0;
        if constexpr (Gradient)
            slope = (b1 <= b2 ? p.k1 + z * p.k2 : p.k2 + z * p.k1) / (1 + z);
        return std::pair{energy, slope};
    });
}

void AngleMWLC::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
