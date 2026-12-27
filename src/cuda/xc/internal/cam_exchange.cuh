/// @file cuda/xc/internal/cam_exchange.cuh
/// @brief One spin of the CAM semilocal exchange.
#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/ityh_attenuation.h"
#include "atomiverse/electronic/vwn5_endpoint.h"

namespace ATV::cuda::xc::internal {
struct Exchange {
    double energy, rho, sigma;
};

// Combine B88 and ITYH before writing any spin channel. The derivative
// multiplier G = A + a A'/2 starts at a^-4, so form it independently.
__device__ inline Exchange exchange(double r, double sigma,
                                    cpu::xc::RshExchangeParams cam) {
    if (r <= electronic::internal::kSpinDensityFloor)
        return {};
    constexpr double beta = 0.0042, c = 0.9305257363491000;
    const double root = cbrt(r), r43 = r * root;
    const double x =
        sqrt(fmax(sigma, electronic::internal::kSpinSigmaFloor)) / r43;
    const double h = asinh(x);
    const double d = 1 + 6 * beta * x * h;
    const double f = c + beta * x * x / d;
    const double slope =
        beta * (2 + 6 * beta * x * (h - x / sqrt(1 + x * x))) / (d * d);
    const double e = -r43 * f;
    if (cam.beta == 0)
        return {(1 - cam.alpha) * e,
                -(1 - cam.alpha) * (4. / 3) * root * (f - x * x * slope),
                -(1 - cam.alpha) * slope / (2 * r43)};
    const double a = cam.mu * sqrt(-e / (18 * units::pi)) / r;
    double attenuation, g;
    if (a >= electronic::internal::kItyhSeriesStart) {
        const auto series = electronic::internal::ityh_series(a);
        attenuation = series.value;
        g = series.g;
    } else {
        const double u = a * a;
        const double m = expm1(-0.25 / u);
        const double erf_part = a * sqrt(units::pi) * erf(0.5 / a);
        attenuation =
            1 - (8. / 3) * (erf_part + 2 * u * ((1 - 2 * u) * m - 0.5));
        g = 1 - 4 * erf_part + (8. / 3) * u * (3 + (12 * u - 3) * m);
    }
    const double full = 1 - cam.alpha - cam.beta;
    const double weight = full + cam.beta * g;
    return {e * (full + cam.beta * attenuation),
            -weight * (4. / 3) * root * (f - x * x * slope)
                - 2 * cam.beta * (g - attenuation) * e / r,
            -weight * slope / (2 * r43)};
}

} // namespace ATV::cuda::xc::internal
