#include "atomiverse/cpu/potentials/bond_gaussian.h"
#include "atomiverse/cpu/device/team.h"
#include "internal/bond_loop.h"
#include "internal/resolve_bonds.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <tuple>

namespace ATV::cpu
{
BondGaussian::BondGaussian(std::vector<Row> rows) : rows_(std::move(rows)), mixtures_(rows_.size())
{
    if (rows_.empty())
        throw std::invalid_argument("BondGaussian: supply one row for each zero-based bond type");
    const double norm = std::sqrt(std::numbers::pi / 2);
    for (std::size_t t = 0; t < rows_.size(); ++t)
    {
        const auto& [temperature, terms] = rows_[t];
        if (terms.empty() || !std::isfinite(temperature) || temperature <= 0)
            throw std::invalid_argument("BondGaussian: supply a positive finite temperature and at least one peak");
        auto& peaks = mixtures_[t].peaks;
        peaks.reserve(terms.size());
        for (const auto& [area, width, center] : terms)
        {
            if (!std::isfinite(area) || !std::isfinite(width) || !std::isfinite(center) || area <= 0 || width <= 0 ||
                center <= 0)
                throw std::invalid_argument("BondGaussian: A, w and r0 must be positive and finite");
            peaks.push_back(
                {center, 1 / width / width, area / width / norm, std::log(area) - std::log(width) - std::log(norm)});
        }
    }
}

void BondGaussian::build(const BuildContext& ctx)
{
    for (std::size_t t = 0; t < rows_.size(); ++t)
    {
        const double thermal = ctx.runtime.units.thermal_energy(rows_[t].first);
        if (!std::isfinite(thermal) || thermal <= 0)
            throw std::invalid_argument("BondGaussian: kBT must be finite and positive in run units");
        mixtures_[t].thermal_energy = thermal;
    }
    cache_.flat.reserve(std::size_t{3} * ctx.frame.capacity() * ctx.frame.meta.get(kBondPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// In a tail, factor out exp(max log g). It cancels in N/S and contributes
// additively to log S. Use the original widths when their squares overflow.
std::pair<double, double> BondGaussian::scaled_sum(int type, double r, bool derivative) const
{
    const auto& peaks = mixtures_[type].peaks;
    const auto& terms = rows_[type].second;
    const auto log_weight = [&](std::size_t k) {
        const long double z = (static_cast<long double>(r) - peaks[k].center) / terms[k][1];
        return peaks[k].log_height - 2 * z * z;
    };
    long double largest = log_weight(0);
    for (std::size_t k = 1; k < peaks.size(); ++k)
        largest = std::max(largest, log_weight(k));
    long double sum = 0, moment = 0;
    for (std::size_t k = 0; k < peaks.size(); ++k)
    {
        const long double h = std::exp(log_weight(k) - largest);
        sum += h;
        if (derivative)
            moment += h * (static_cast<long double>(r) - peaks[k].center) / terms[k][1] / terms[k][1];
    }
    return {static_cast<double>(largest + std::log(sum)), static_cast<double>(moment / sum)};
}

void BondGaussian::compute(const LaunchContext& ctx)
{
    const bool rebuild = cache_.stale(ctx);
    const auto invalid =
        rebuild ? internal::resolve_bonds(ctx, cache_, rows_.size(), "supply a mixture for every zero-based bond type")
                : std::string_view{};
    cache_.require_complete(ctx, "BondGaussian", invalid);
    if (rebuild)
        cache_.mark_built(ctx);

    // Milano, Goudeau & Müller-Plathe, J. Polym. Sci. B 43, 871 (2005).
    // S' = -4 N. One exponential per peak supplies both S and its derivative.
    const bool derivative = ctx.forces_requested || ctx.stress_requested;
    internal::bond_loop(ctx, cache_, [&](int type, double rsq) {
        const auto& mixture = mixtures_[type];
        const double r = std::sqrt(rsq);
        double sum = 0, moment = 0;
        for (const auto& peak : mixture.peaks)
        {
            const double delta = r - peak.center;
            const double slope = delta * peak.inverse_square;
            const double weight = std::exp(-2 * delta * slope);
            const double g = peak.height * weight;
            // Even a normal total can hide a lost peak if the height is large.
            if (!std::isnormal(weight) || !std::isnormal(g) || !std::isnormal(peak.inverse_square))
            {
                sum = 0;
                break;
            }
            sum += g;
            if (derivative)
                moment += g * slope;
        }
        double log_sum, ratio;
        if (std::isnormal(sum) && std::isfinite(moment / sum))
        {
            log_sum = std::log(sum);
            ratio = moment / sum;
        }
        else
            std::tie(log_sum, ratio) = scaled_sum(type, r, derivative);
        const double tau = mixture.thermal_energy;
        return std::pair{-tau * log_sum, r > 0 ? -4 * tau * ratio / r : 0.0};
    });
}

void BondGaussian::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
