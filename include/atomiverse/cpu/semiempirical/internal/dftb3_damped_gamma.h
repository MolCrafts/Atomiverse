#pragma once
#include <optional>

#include "atomiverse/cpu/semiempirical/internal/dftb3_scc.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical::internal
{

// Gaus et al. (2011): k = mean(U)^zeta and c = dk/dU_A = dk/dU_B.
// Both directions and all periodic images share these coefficients.
struct HydrogenDamping
{
    double k, c;

    HydrogenDamping(double mean, double exponent)
        : k(exponent == 4.0 ? mean * mean * mean * mean : std::pow(mean, exponent)), c(exponent * k / (2 * mean))
    {
    }
};

struct GammaScreening
{
    double cutoff = 0;
    std::optional<HydrogenDamping> damping;

    GammaScreening() = default;
    GammaScreening(int za, int zb, double ua, double ub, std::optional<double> exponent)
        : cutoff(Dftb3Scc::screening_cutoff(ua, ub))
    {
        if (exponent && (za == 1 || zb == 1))
            damping.emplace((ua + ub) * 0.5, *exponent);
    }
};

// Off-site molecular kernel in Hartree and Bohr. u and ur differentiate
// with respect to the first site's Hubbard U, before multiplication by dU/dq.
struct DampedGamma
{
    double value, radial, u, ur;

    DampedGamma(double r, double a, double b, const std::optional<HydrogenDamping>& damping, bool diagonal = false)
    {
        const double inv = 1 / r;
        value = inv;
        radial = -inv * inv;
        u = ur = 0;
        const double g = dftb_gamma::exp_gamma_au(r, a, b);
        const double gr = dftb_gamma::exp_gamma_prime_au(r, a, b);
        // Diagonal SCC keeps the screened interaction and its radial
        // derivative, even between an atom and its own translated images.
        const double h = damping ? std::exp(-damping->k * r * r) : 1.;
        const double hr = damping ? -2 * damping->k * r * h : 0.;
        value -= g * h;
        radial -= gr * h + g * hr;
        if (diagonal)
            return;
        double gu = 0;
        double gur = 0;
        const double mean = (a + b) * 0.5;
        if (std::abs(a - b) < dftb_gamma::kMinHubDiff)
        {
            // The common exponent is differentiated. Only the damping factor
            // uses the single-site mean derivative.
            const double x = 3.2 * mean * r;
            const double f = -3.2 * std::exp(-x) / 48;
            gu = f * (15 + 15 * x + 6 * x * x + x * x * x);
            gur = -f * 3.2 * mean * x * (3 + 3 * x + x * x);
        }
        else
        {
            // Each exponential has form exp(-t r)(A+B/r).
            // Differentiate its two coefficients before differentiating R.
            auto term = [&](double t, double s, double dt, double ds) {
                const double x = t * t;
                const double y = s * s;
                const double dx = 2 * t * dt;
                const double dy = 2 * s * ds;
                const double d = x - y;
                const double dd = dx - dy;
                const double c = y * y / (d * d);
                const double dc = 2 * c * (dy / y - dd / d);
                const double A = 0.5 * c * t;
                const double B = c * (3 * x - y) / d;
                const double da = 0.5 * (dc * t + c * dt);
                const double db = (dc * (3 * x - y) + c * (3 * dx - dy) - B * dd) / d;
                const double f = da + db * inv - dt * (r * A + B);
                const double e = std::exp(-t * r);
                gu += e * f;
                gur -= e * (t * f + db * inv * inv + dt * A);
            };
            term(3.2 * a, 3.2 * b, 3.2, 0);
            term(3.2 * b, 3.2 * a, 0, 3.2);
        }
        if (!damping)
        {
            u = -gu;
            ur = -gur;
            return;
        }
        const double c = damping->c;
        const double hu = -c * r * r * h;
        const double hur = -c * r * (2 * h + r * hr);
        u = -(gu * h + g * hu);
        ur = -(gur * h + gu * hr + gr * hu + g * hur);
    }
};
} // namespace ATV::cpu::semiempirical::internal
