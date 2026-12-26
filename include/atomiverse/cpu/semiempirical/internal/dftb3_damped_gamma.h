#pragma once
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical::internal {

// Off-site molecular kernel in Hartree and Bohr. u and ur differentiate
// with respect to the first site's Hubbard U, before multiplication by dU/dq.
struct DampedGamma {
    double value, radial, u, ur;

    DampedGamma(double r, double a, double b, bool hydrogen) {
        const double inv = 1 / r;
        value = inv;
        radial = -inv * inv;
        u = ur = 0;
        // For 3ob CHNO, min(tau)>1.16. Even the closest unequal pair's
        // differentiated exponential is below 1e-25 at 80 Bohr.
        if (r > 80)
            return;
        const double g = dftb_gamma::exp_gamma_au(r, a, b);
        const double gr = dftb_gamma::exp_gamma_prime_au(r, a, b);
        double gu = 0, gur = 0;
        const double mean = (a + b) * 0.5;
        if (std::abs(a - b) < dftb_gamma::kMinHubDiff) {
            // DFTB+ 26.1 shortpT_2 differentiates the common exponent.
            // Only the damping factor uses the single-site mean derivative.
            const double x = 3.2 * mean * r;
            const double f = -3.2 * std::exp(-x) / 48;
            gu = f * (15 + 15 * x + 6 * x * x + x * x * x);
            gur = -f * 3.2 * mean * x * (3 + 3 * x + x * x);
        } else {
            // Each exponential has form exp(-t r)(A+B/r).
            // Differentiate its two coefficients before differentiating R.
            auto term = [&](double t, double s, double dt, double ds) {
                const double x = t * t, y = s * s, dx = 2 * t * dt,
                             dy = 2 * s * ds;
                const double d = x - y, dd = dx - dy;
                const double c = y * y / (d * d);
                const double dc = 2 * c * (dy / y - dd / d);
                const double A = 0.5 * c * t, B = c * (3 * x - y) / d;
                const double da = 0.5 * (dc * t + c * dt);
                const double db =
                    (dc * (3 * x - y) + c * (3 * dx - dy) - B * dd) / d;
                const double f = da + db * inv - dt * (r * A + B);
                const double e = std::exp(-t * r);
                gu += e * f;
                gur -= e * (t * f + db * inv * inv + dt * A);
            };
            term(3.2 * a, 3.2 * b, 3.2, 0);
            term(3.2 * b, 3.2 * a, 0, 3.2);
        }
        const double m3 = hydrogen ? mean * mean * mean : 0;
        const double h = std::exp(-m3 * mean * r * r);
        const double hr = -2 * m3 * mean * r * h;
        const double hu = -2 * m3 * r * r * h;
        const double hur = -2 * m3 * r * (2 * h + r * hr);
        value -= g * h;
        radial -= gr * h + g * hr;
        u = -(gu * h + g * hu);
        ur = -(gur * h + gu * hr + gr * hu + g * hur);
    }
};
} // namespace ATV::cpu::semiempirical::internal
