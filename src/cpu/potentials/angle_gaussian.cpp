#include "atomiverse/cpu/potentials/angle_gaussian.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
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
            {
                throw std::invalid_argument(
                    "AngleGaussian: supply finite centers and positive finite areas and widths");
            }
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
    auto law = [&]<bool Gradient, class T>(auto type, T c) {
        using std::abs;
        using std::acos;
        using std::exp;
        using std::log;
        using std::max;
        using std::sqrt;
        const T theta = acos(c);
        std::size_t count = 0;
        const T tau = [&] {
            if constexpr (std::is_same_v<T, double>)
            {
                const auto& row = rows_[type];
                count = row.end - row.begin;
                return row.tau;
            }
            else
            {
                alignas(T) double values[T::size];
                for (std::size_t lane = 0; lane < T::size; ++lane)
                {
                    const auto& row = rows_[type[lane]];
                    count = std::max(count, row.end - row.begin);
                    values[lane] = row.tau;
                }
                return T::load_aligned(values);
            }
        }();
        auto contribution = [&](std::size_t i) {
            T height;
            T inverse;
            T center;
            if constexpr (std::is_same_v<T, double>)
            {
                const auto& peak = coefficients_[rows_[type].begin + i];
                height = peak.log_height;
                inverse = peak.inverse_width;
                center = peak.center;
            }
            else
            {
                // Short rows contribute exactly zero beyond their last peak.
                alignas(T) double h[T::size];
                alignas(T) double w[T::size];
                alignas(T) double x[T::size];
                for (std::size_t lane = 0; lane < T::size; ++lane)
                {
                    const auto& row = rows_[type[lane]];
                    const Peak peak = i < row.end - row.begin ? coefficients_[row.begin + i]
                                                              : Peak{-std::numeric_limits<double>::infinity(), 0., 0.};
                    h[lane] = peak.log_height;
                    w[lane] = peak.inverse_width;
                    x[lane] = peak.center;
                }
                height = T::load_aligned(h);
                inverse = T::load_aligned(w);
                center = T::load_aligned(x);
            }
            const T d = (theta - center) * inverse;
            return std::pair{height - 2. * d * d, Gradient ? d * inverse : T(0.)};
        };
        auto [m, moment] = contribution(0);
        T sum(1.);
        for (std::size_t i = 1; i < count; ++i)
        {
            const auto [weight, q] = contribution(i);
            const T z = exp(-abs(weight - m));
            const auto larger = weight > m;
            sum = xsimd::select(larger, sum * z + 1., sum + z);
            if constexpr (Gradient)
                moment = xsimd::select(larger, moment * z + q, moment + z * q);
            m = max(m, weight);
        }
        const T energy = -tau * (m + log(sum));
        T slope(0.);
        if constexpr (Gradient)
            slope = -tau * (moment / sum) * 4. / max(T(0.001), sqrt(1. - c * c));
        if (!xsimd::all(xsimd::isfinite(energy)) || !xsimd::all(xsimd::isfinite(slope)))
            overflow.store(true, std::memory_order_relaxed);
        return std::pair{energy, slope};
    };
    internal::angle_loop(ctx, cache_, rows_.size(), "AngleGaussian", law);
    if (overflow.load(std::memory_order_relaxed))
        throw std::overflow_error("AngleGaussian: energy or angular derivative exceeds double precision");
}

void AngleGaussian::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
