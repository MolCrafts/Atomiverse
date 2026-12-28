#include "atomiverse/cpu/planewave/internal/metallic_response.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/electronic/internal/smearing_derivative.h"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::pw::internal {

AccReal ChargeConstraint::shift() const {
    if (magnitude < 1e-16)
        return 0; // Insulating limit: every Fermi-surface weight vanishes.
    if (std::abs(denominator)
        <= std::sqrt(std::numeric_limits<AccReal>::epsilon()) * magnitude)
        throw std::runtime_error(
            "DFPT: signed Fermi weights cancel; change width or k mesh");
    return numerator / denominator;
}

MetallicResponse::MetallicResponse(std::span<const AccReal> eps,
                                   std::span<const AccReal> occ, AccReal mu,
                                   AccReal width, electronic::Smearing kind,
                                   int mp_order)
    : bands(static_cast<int>(eps.size())), slope(eps.size() * eps.size()) {
    // Spin-inclusive df/dε at x = (ε − μ)/width.
    const auto derivative = [&](AccReal x) {
        if (kind == electronic::Smearing::fermi_dirac) {
            const auto f = electronic::smear_f_spinless(x, kind);
            return -2 * f * (1 - f) / width;
        }
        return -electronic::internal::gaussian_band_derivative(
            x, width, kind == electronic::Smearing::gaussian ? 0 : mp_order);
    };
    // The midpoint limit incurs O((gap/width)^2) error and avoids
    // subtracting nearly equal occupations within a degenerate multiplet.
    const auto limit =
        std::cbrt(std::numeric_limits<AccReal>::epsilon()) * width;
    for (int i = 0; i < bands; ++i)
        for (int j = 0; j <= i; ++j) {
            const auto gap = eps[i] - eps[j];
            slope[i * bands + j] = slope[j * bands + i] =
                std::abs(gap) <= limit
                    ? derivative(((eps[i] - mu) + (eps[j] - mu)) / (2 * width))
                    : (occ[i] - occ[j]) / gap;
        }
}

void MetallicResponse::project(int ng, const Cx* u, const Cx* vu, Cx* matrix,
                               AccReal weight, ChargeConstraint& charge) const {
    constexpr double one[] = {1, 0}, zero[] = {0, 0};
    zgemm_("C", "N", &bands, &bands, &ng, one,
           reinterpret_cast<const double*>(u), &ng,
           reinterpret_cast<const double*>(vu), &ng, zero,
           reinterpret_cast<double*>(matrix), &bands);
    for (int i = 0; i < bands; ++i) {
        const int ii = i * (bands + 1);
        const auto df = -weight * slope[ii];
        charge.numerator += df * matrix[ii].real();
        charge.denominator += df;
        charge.magnitude += std::abs(df);
    }
}

void MetallicResponse::apply(int ng, const Cx* u, Cx* matrix, AccReal shift,
                             Cx* out) const {
    for (int i = 0; i < bands; ++i)
        matrix[i * (bands + 1)] -= shift;
    for (std::size_t i = 0; i < slope.size(); ++i)
        matrix[i] *= slope[i];
    constexpr double half[] = {0.5, 0}, zero[] = {0, 0};
    zgemm_("N", "N", &ng, &bands, &bands, half,
           reinterpret_cast<const double*>(u), &ng,
           reinterpret_cast<const double*>(matrix), &bands, zero,
           reinterpret_cast<double*>(out), &ng);
}
} // namespace ATV::cpu::pw::internal
