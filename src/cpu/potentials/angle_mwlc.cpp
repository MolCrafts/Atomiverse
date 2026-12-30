#include "atomiverse/cpu/potentials/angle_mwlc.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
namespace
{
// For a nonnegative gap x in thermal units compute L = log(1 + exp(-x))
// and the upper-state probability q = -L'. Tabulate Taylor coefficients once
// using q' = q² - q. On a complex circle of radius 2 around any real knot,
// |q| <= 1/sin(2). At distance <= 1/32 the omitted tail of q is therefore
// bounded by (1/64)^10 / ((1 - 1/64) sin(2)) < 1e-18 before rounding.
[[gnu::always_inline]] inline std::pair<double, double> partition(double x)
{
    constexpr int scale = 16;
    constexpr int limit = 38;
    constexpr int degree = 10;
    if (!(x < limit))
    {
        // exp(-38) < 2^-54, so both corrections are below double precision.
        const double z = std::exp(-x);
        return {z, z};
    }
    static const auto table = [] {
        std::array<std::array<double, degree + 1>, limit * scale + 1> coefficients{};
        for (int i = 0; i <= limit * scale; ++i)
        {
            const double z = std::exp(-static_cast<double>(i) / scale);
            auto& c = coefficients[i];
            c[0] = std::log1p(z);
            std::array<double, degree> q{};
            q[0] = z / (1 + z);
            for (int n = 1; n < degree; ++n)
            {
                double sum = -q[n - 1];
                for (int k = 0; k < n; ++k)
                    sum += q[k] * q[n - 1 - k];
                q[n] = sum / n;
            }
            for (int n = 0; n < degree; ++n)
                c[n + 1] = -q[n] / (n + 1);
        }
        return coefficients;
    }();

    const int i = static_cast<int>(std::floor(x * scale + 0.5));
    const double d = x - static_cast<double>(i) / scale;
    const auto& c = table[i];
    double value = c[degree];
    double derivative = degree * c[degree];
    for (int n = degree - 1; n > 0; --n)
    {
        value = value * d + c[n];
        derivative = derivative * d + n * c[n];
    }
    return {value * d + c[0], -derivative};
}
} // namespace

AngleWormLikeChain::AngleWormLikeChain(std::vector<double> K1, std::vector<double> K2, std::vector<double> mu,
                                       std::vector<double> temperature)
    : k1_(std::move(K1)), k2_(std::move(K2)), mu_(std::move(mu)), temperature_(std::move(temperature))
{
    const auto n = k1_.size();
    if (!n || k2_.size() != n || mu_.size() != n || temperature_.size() != n)
        throw std::invalid_argument("AngleWormLikeChain: supply four nonempty tables of equal length");
    for (std::size_t t = 0; t < n; ++t)
    {
        if (!std::isfinite(k1_[t]) || !std::isfinite(k2_[t]) || !std::isfinite(mu_[t]) ||
            !std::isfinite(temperature_[t]) || temperature_[t] <= 0)
        {
            throw std::invalid_argument(
                "AngleWormLikeChain: supply finite coefficients and positive finite temperatures");
        }
    }
}

void AngleWormLikeChain::build(const BuildContext& ctx)
{
    rows_.resize(k1_.size());
    for (std::size_t t = 0; t < rows_.size(); ++t)
    {
        const double tau = ctx.runtime.units.thermal_energy(temperature_[t]);
        if (!std::isfinite(tau) || tau <= 0)
        {
            throw std::invalid_argument(
                "AngleWormLikeChain: kB times temperature must be positive and finite in run units");
        }
        rows_[t] = {
            k1_[t], k2_[t], std::max(0., -mu_[t]), std::max(0., mu_[t]), tau, partition(std::abs(mu_[t]) / tau).first};
    }
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleWormLikeChain::compute(const LaunchContext& ctx)
{
    // Farrell et al., Phys. Rev. Lett. 133, 148101 (2024). Subtract min(0, mu)
    // from both states at every bend. Factoring out the lower shifted energy
    // leaves a nonnegative gap for the log partition and its derivative.
    internal::angle_loop(ctx, cache_, rows_.size(), "AngleWormLikeChain", [&]<bool Gradient>(int type, double cosine) {
        const auto& p = rows_[type];
        const double s = 1 + cosine;
        const double b1 = p.k1 * s + p.offset1;
        const double b2 = p.k2 * s + p.offset2;
        const auto [log_partition, upper] = partition(std::abs(b2 - b1) / p.tau);
        const double energy = std::min(b1, b2) + p.tau * (p.log_partition0 - log_partition);
        double slope = 0;
        if constexpr (Gradient)
        {
            const std::array stiffness{p.k1, p.k2};
            const int lower = static_cast<int>(b2 < b1);
            slope = (1 - upper) * stiffness[lower] + upper * stiffness[1 - lower];
        }
        return std::pair{energy, slope};
    });
}

void AngleWormLikeChain::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
