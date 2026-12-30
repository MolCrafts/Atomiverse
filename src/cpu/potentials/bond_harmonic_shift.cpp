#include "atomiverse/cpu/potentials/bond_harmonic_shift.h"
#include "internal/radial_bonds.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
BondHarmonicShift::BondHarmonicShift(std::vector<double> Umin, std::vector<double> r0, std::vector<double> rc,
                                     bool truncate)
    : umin_(std::move(Umin)), r0_(std::move(r0)), rc_(std::move(rc)), truncate_(truncate)
{
    if (umin_.empty() || umin_.size() != r0_.size() || umin_.size() != rc_.size())
        throw std::invalid_argument("BondHarmonicShift: supply matching nonempty Umin, r0 and rc tables");
    coeffs_.reserve(umin_.size());
    for (std::size_t t = 0; t < umin_.size(); ++t)
    {
        const double gap = r0_[t] - rc_[t];
        const double squared = gap * gap;
        if (!std::isfinite(squared) || squared == 0 || !std::isfinite(umin_[t]))
            throw std::invalid_argument("BondHarmonicShift: supply finite Umin and finite nonzero (r0 - rc)^2");
        const double k = umin_[t] / squared;
        if (!std::isfinite(k))
            throw std::invalid_argument("BondHarmonicShift: Umin / (r0 - rc)^2 must be finite");
        coeffs_.push_back({k, squared});
    }
}

void BondHarmonicShift::build(const BuildContext& ctx) { internal::reserve_bonds(ctx, cache_); }

void BondHarmonicShift::compute(const LaunchContext& ctx)
{
    const bool gradient = ctx.forces_requested || ctx.stress_requested;
    const auto evaluate = [&]<bool Cut> {
        internal::radial_bonds(ctx, cache_, coeffs_.size(), "BondHarmonicShift",
                               [&](int type, double rsq) -> std::optional<std::pair<double, double>> {
                                   const double r = std::sqrt(rsq);
                                   if constexpr (Cut)
                                   {
                                       if (r > rc_[type])
                                           return std::nullopt;
                                   }
                                   const auto [k, squared] = coeffs_[type];
                                   const double q = r - r0_[type];
                                   // Preserve the exact zero even when the compiler contracts q*q - squared.
                                   const double energy = r == rc_[type] ? 0. : k * (q * q - squared);
                                   return std::pair{energy, gradient && r > 0 ? -2 * k * q / r : 0.};
                               });
    };
    if (truncate_)
    {
        evaluate.operator()<true>();
    }
    else
    {
        evaluate.operator()<false>();
    }
}

void BondHarmonicShift::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
