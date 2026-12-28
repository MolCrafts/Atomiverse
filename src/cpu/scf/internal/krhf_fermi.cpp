#include "atomiverse/cpu/scf/internal/krhf_fermi.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::scf::internal {

void require_krhf_width(double sigma_ha) {
    if (!std::isfinite(sigma_ha) || sigma_ha < 0)
        throw std::invalid_argument(
            "KRHF: sigma_ha must be finite and nonnegative");
}

// Fermi–Dirac occupation, chemical potential and entropy over all k-points.
// scf/smearing.py _fermi_smearing_occ, _smearing_optimize, _get_entropy.
void krhf_fermi(const std::vector<std::vector<double>>& eps, int pairs,
                double sigma, std::vector<double>& spectrum,
                KrhfFilling& result) {
    if (!(sigma > 0) || !std::isfinite(sigma))
        throw std::invalid_argument(
            "KRHF: Fermi width must be finite and positive");
    spectrum.clear();
    for (const auto& block : eps)
        spectrum.insert(spectrum.end(), block.begin(), block.end());
    if (pairs <= 0 || static_cast<std::size_t>(pairs) > spectrum.size())
        throw std::invalid_argument(
            "KRHF: invalid pair count for retained bands");
    for (double e : spectrum)
        if (!std::isfinite(e))
            throw std::runtime_error("KRHF: nonfinite band energy");

    auto fraction = [sigma](double e, double mu) {
        const double x = (e - mu) / sigma;
        return x >= 40 ? 0.0 : 1.0 / (1.0 + std::exp(x));
    };
    result.mu.reset();
    if (static_cast<std::size_t>(pairs) < spectrum.size()) {
        const auto [low, high] =
            std::minmax_element(spectrum.begin(), spectrum.end());
        // At least a 10 Ha margin. For very hot spectra bound both tails by
        // 1/(2*nbands), even when almost all bands are occupied.
        const double margin =
            std::max(10.0, sigma * std::log(2.0 * spectrum.size()));
        double lo = *low - margin, hi = *high + margin;
        if (!std::isfinite(lo) || !std::isfinite(hi))
            throw std::overflow_error(
                "KRHF: chemical potential bracket overflow");
        auto residual = [&](double mu) {
            // Match the electron count in FP64 even on a gapped plateau.
            // Independently verify the final count in extended precision.
            return std::transform_reduce(
                       spectrum.begin(), spectrum.end(), 0.0, std::plus<>{},
                       [&](double e) { return fraction(e, mu); })
                   - pairs;
        };
        // Terminate on exact filling or adjacent representable potentials.
        for (;;) {
            const double mid = std::midpoint(lo, hi);
            if (mid == lo || mid == hi) {
                result.mu =
                    std::abs(residual(lo)) <= std::abs(residual(hi)) ? lo : hi;
                break;
            }
            const auto error = residual(mid);
            if (error == 0) {
                result.mu = mid;
                break;
            }
            if (error < 0)
                lo = mid;
            else
                hi = mid;
        }
    }

    result.occupations.resize(eps.size());
    long double electrons = 0;
    double entropy = 0;
    for (std::size_t k = 0; k < eps.size(); ++k) {
        auto& occ = result.occupations[k];
        occ.resize(eps[k].size());
        for (std::size_t a = 0; a < occ.size(); ++a) {
            const double f = result.mu ? fraction(eps[k][a], *result.mu) : 1.0;
            occ[a] = 2 * f;
            electrons += occ[a];
            if (f > 0 && f < 1)
                entropy -= f * std::log(f) + (1 - f) * std::log1p(-f);
        }
    }
    result.entropy = 2 * entropy / eps.size();
    result.electrons = static_cast<double>(electrons / eps.size());
    if (std::abs(electrons - 2.0 * pairs) > 1e-12 * eps.size())
        throw std::runtime_error(
            "KRHF: chemical potential cannot resolve electron count");
}

} // namespace ATV::cpu::scf::internal
