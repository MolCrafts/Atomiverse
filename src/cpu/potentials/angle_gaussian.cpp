#include "atomiverse/cpu/potentials/angle_gaussian.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
AngleGaussian::AngleGaussian(std::vector<double> temperature, std::vector<std::vector<std::array<double, 3>>> peaks)
    : temperature_(std::move(temperature)), peaks_(std::move(peaks))
{
    if (peaks_.empty() || peaks_.size() != temperature_.size())
        throw std::invalid_argument("AngleGaussian: supply nonempty temperature and peaks tables of equal length");
    const double log_norm = 0.5 * std::log(std::numbers::pi / 2);
    for (std::size_t t = 0; t < peaks_.size(); ++t)
    {
        if (peaks_[t].empty() || !std::isfinite(temperature_[t]) || temperature_[t] <= 0)
            throw std::invalid_argument("AngleGaussian: each type needs a positive finite temperature and peaks");
        const auto begin = coefficients_.size();
        for (const auto& [area, width, center] : peaks_[t])
        {
            if (!std::isfinite(area) || area <= 0 || !std::isfinite(width) || width <= 0 || !std::isfinite(center))
                throw std::invalid_argument(
                    "AngleGaussian: supply finite centers and positive finite areas and widths");
            const double inverse = 1 / width;
            const double limit = std::max(std::abs(center), std::abs(std::numbers::pi - center)) * inverse;
            if (!std::isfinite(2 * limit * limit) || !std::isfinite(limit * inverse))
                throw std::invalid_argument("AngleGaussian: peak exponent or slope exceeds double precision");
            coefficients_.push_back({std::log(area) - std::log(width) - log_norm, inverse, center});
        }
        rows_.push_back({begin, coefficients_.size(), 0.});
    }
}

void AngleGaussian::build(const BuildContext& ctx)
{
    for (std::size_t t = 0; t < rows_.size(); ++t)
    {
        const double tau = ctx.runtime.units.thermal_energy(temperature_[t]);
        if (!std::isfinite(tau) || tau <= 0)
            throw std::invalid_argument("AngleGaussian: kB times temperature must be positive and finite in run units");
        rows_[t].tau = tau;
    }
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleGaussian::compute(const LaunchContext& ctx)
{
    // Milano, Goudeau and Müller-Plathe, J. Polym. Sci. B 43, 871 (2005).
    // Factor out exp(m), where m is the largest log density so far. The two
    // scaled sums are S and -S'/4 in the same units. Updating both costs one
    // exponential per additional peak, even when every absolute weight underflows.
    std::atomic<bool> overflow{false};
    internal::angle_loop(ctx, cache_, rows_.size(), "AngleGaussian", [&]<bool Gradient>(int type, double c) {
        const auto& row = rows_[type];
        const double theta = std::acos(c);
        const auto& first = coefficients_[row.begin];
        const double x = (theta - first.center) * first.inverse_width;
        double m = first.log_height - 2 * x * x;
        double sum = 1;
        double moment = Gradient ? x * first.inverse_width : 0.;
        for (auto i = row.begin + 1; i < row.end; ++i)
        {
            const auto& peak = coefficients_[i];
            const double d = (theta - peak.center) * peak.inverse_width;
            const double log_weight = peak.log_height - 2 * d * d;
            const double z = std::exp(-std::abs(log_weight - m));
            const bool larger = log_weight > m;
            sum = larger ? sum * z + 1 : sum + z;
            if constexpr (Gradient)
            {
                const double q = d * peak.inverse_width;
                moment = larger ? moment * z + q : moment + z * q;
            }
            m = std::max(m, log_weight);
        }
        const double energy = -row.tau * (m + std::log(sum));
        double slope = 0;
        if constexpr (Gradient)
            slope = -row.tau * (moment / sum) * 4 / std::max(0.001, std::sqrt(1 - c * c));
        if (!std::isfinite(energy) || !std::isfinite(slope))
            overflow.store(true, std::memory_order_relaxed);
        return std::pair{energy, slope};
    });
    if (overflow.load(std::memory_order_relaxed))
        throw std::overflow_error("AngleGaussian: energy or angular derivative exceeds double precision");
}

void AngleGaussian::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
