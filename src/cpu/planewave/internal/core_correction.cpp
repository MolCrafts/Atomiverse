/// @file cpu/planewave/internal/core_correction.cpp
/// @brief Nonlinear core correction on the PW density sphere.

#include "atomiverse/cpu/planewave/internal/core_correction.h"

#include "atomiverse/cpu/planewave/internal/radial_table.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu::pw::internal {

void CoreCorrection::prepare(
    const GVectorList& modes,
    std::span<const std::shared_ptr<const NcPotentialData>> species,
    AccReal volume) {
    *this = {};
    if (std::none_of(species.begin(), species.end(),
                     [](const auto& nc) { return !nc->rho_core.empty(); }))
        return;
    if (modes.g.empty() || !std::isfinite(volume) || !(volume > 0))
        throw std::invalid_argument(
            "PW NLCC: invalid density sphere or volume");
    const auto count = modes.g.size();
    density_.assign(count, {});
    slope_over_g_.assign(count, {});
    form_factor_.assign(species.size(), std::vector<AccReal>(count, 0));
    slope_.resize(species.size());
    for (std::size_t kind = 0; kind < species.size(); ++kind) {
        const auto& nc = *species[kind];
        if (nc.rho_core.empty())
            continue;
        if (nc.rho_core.size() != nc.r.size() || nc.r.size() < 3)
            throw std::invalid_argument("PW NLCC: inconsistent core mesh");
        // QE msh: through the first point beyond kCoreCutoffRadius, odd.
        const auto beyond =
            std::upper_bound(nc.r.begin(), nc.r.end(), kCoreCutoffRadius);
        auto points = std::min(
            nc.r.size(), static_cast<std::size_t>(beyond - nc.r.begin()) + 1);
        if (points % 2 == 0)
            --points;
        std::vector<AccReal> integrand(points);
        RadialTable table([&](AccReal q) {
            for (std::size_t i = 0; i < points; ++i) {
                const AccReal r = nc.r[i], x = q * r;
                const AccReal j0 = x < AccReal(1e-8) ? AccReal(1) - x * x / 6
                                                     : std::sin(x) / x;
                integrand[i] = nc.rho_core[i] * r * r * j0;
            }
            return 4 * std::numbers::pi_v<AccReal>
                   * nc.integrate_radial(integrand) / volume;
        });
        auto& value = form_factor_[kind];
        auto& slope = slope_[kind];
        slope.resize(count);
        for (std::size_t mode = 0; mode < count; ++mode) {
            const AccReal q = modes.g[mode].norm();
            value[mode] = table(q);
            slope[mode] = q > 0 ? table.slope(q) / q : AccReal(0);
        }
    }
}

void CoreCorrection::add(std::size_t kind, std::size_t mode,
                         std::complex<AccReal> phase) {
    if (empty() || slope_.at(kind).empty())
        return;
    density_[mode] += phase * form_factor_[kind][mode];
    slope_over_g_[mode] += phase * slope_[kind][mode];
}

void CoreCorrection::add_virial(
    const GVectorList& modes, AccReal volume,
    std::span<const std::complex<AccReal>> potential,
    std::array<AccReal, 6>& virial) const {
    if (empty())
        return;
    if (potential.size() != slope_over_g_.size()
        || modes.g.size() != slope_over_g_.size())
        throw std::invalid_argument("PW NLCC: core virial shape mismatch");
    constexpr int first[] = {0, 1, 2, 0, 0, 1}, second[] = {0, 1, 2, 1, 2, 2};
    for (std::size_t mode = 0; mode < slope_over_g_.size(); ++mode) {
        const AccReal scale =
            volume
            * std::real(std::conj(potential[mode]) * slope_over_g_[mode]);
        const auto& g = modes.g[mode];
        for (int lane = 0; lane < 6; ++lane)
            virial[lane] += scale * g[first[lane]] * g[second[lane]];
    }
}

} // namespace ATV::cpu::pw::internal
