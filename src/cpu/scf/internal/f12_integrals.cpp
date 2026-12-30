#include "atomiverse/cpu/scf/internal/f12_integrals.h"
#include "atomiverse/core/units.h"
#include <cmath>

namespace ATV::cpu::scf::internal
{
namespace
{
// exp(-t) erfcx(x), x = a ± b. Use the original exponential when x < 0
// and the asymptotic expansion before exp(x*x) can overflow.
double scaled_erfc(double x, double exponent, double endpoint)
{
    if (x < 24.)
        return std::exp(exponent) * std::erfc(x);
    const double r = -0.5 / (x * x);
    double sum = 1.;
    for (int i = 7; i > 0; --i)
        sum = 1. + (2 * i - 1) * r * sum;
    return endpoint * sum / (std::sqrt(units::pi) * x);
}

// For strong damping the differences F_{m-1}-F_m lose precision. Substitute
// y=U(x^-2-1) and integrate both positive weights directly. Beyond y=64
// the omitted moments are bounded by exp(-64)/(2U) and 65 exp(-64)/(U*zeta).
// Bisect panels until successive 8-point Gauss rules agree for every moment.
F12Seeds panel(int order, double t, double inv_u, double zeta, double lo, double hi)
{
    constexpr double nodes[] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
    constexpr double weights[] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    F12Seeds result{};
    const double half = (hi - lo) * 0.5;
    for (int i = 0; i < 4; ++i)
    {
        for (double sign : {-1., 1.})
        {
            const double y = lo + half * (1. + sign * nodes[i]);
            const double x2 = 1. / (1. + y * inv_u);
            double w = 0.5 * inv_u * half * weights[i] * x2 * std::sqrt(x2) * std::exp(-t * x2 - y);
            for (int m = 0; m <= order; ++m)
            {
                result[m].yukawa += w;
                result[m].slater += w * (2. * y / zeta);
                w *= x2;
            }
        }
    }
    return result;
}

void refine(int order, double t, double inv_u, double zeta, double lo, double hi, const F12Seeds& coarse, F12Seeds& sum)
{
    const double mid = (lo + hi) * 0.5;
    const auto left = panel(order, t, inv_u, zeta, lo, mid);
    const auto right = panel(order, t, inv_u, zeta, mid, hi);
    for (int m = 0; m <= order; ++m)
    {
        const double y = left[m].yukawa + right[m].yukawa;
        const double r = left[m].slater + right[m].slater;
        if (hi - lo > 0.015625 &&
            (std::abs(coarse[m].yukawa - y) > 5e-14 * y || std::abs(coarse[m].slater - r) > 5e-14 * r))
        {
            refine(order, t, inv_u, zeta, lo, mid, left, sum);
            refine(order, t, inv_u, zeta, mid, hi, right, sum);
            return;
        }
    }
    for (int m = 0; m <= order; ++m)
    {
        sum[m].yukawa += left[m].yukawa + right[m].yukawa;
        sum[m].slater += left[m].slater + right[m].slater;
    }
}
} // namespace

// F_m = integral_0^1 x^(2m) exp[-T x² - U(x^-2-1)] dx from the Gaussian
// representation of exp(-zeta r)/r. Differentiating in -zeta gives Slater.
// Integrating the derivative of x^(2m+1) times the exponential gives the
// three-term recurrence. Work is linear in total shell angular momentum.
void f12_seeds(int order, double rho, double t, double zeta, F12Seeds& seeds)
{
    const double a = 0.5 * zeta / std::sqrt(rho);
    const double u = a * a;
    const double scale = 0.5 * zeta / rho;
    const double root = 0.5 * std::sqrt(units::pi);
    if (u > 2. && t < 2. * u + order + 1.)
    {
        seeds = {};
        const auto whole = panel(order, t, 1. / u, zeta, 0., 64.);
        refine(order, t, 1. / u, zeta, 0., 64., whole, seeds);
        return;
    }
    if (t < 2. + 0.25 * order)
    {
        // Expand exp(-T x²) at coincidence. H_m=F_m(0,U). Carry a H_-1
        // instead of H_-1 so the zero-damping limit stays finite.
        const double h = root * std::exp(u) * std::erfc(a);
        constexpr int terms = 44; // 6^44/44! < 1e-20
        long double moments[4 * kMaxLOrbital + terms]{};
        moments[0] = 1.L - 2.L * a * h;
        const int count = t == 0. ? 1 : terms;
        for (int m = 1; m < order + count; ++m)
            moments[m] = (1.L - 2.L * u * moments[m - 1]) / (2 * m + 1);
        for (int m = 0; m <= order; ++m)
        {
            long double f = moments[m];
            long double r = m ? scale * moments[m - 1] : h / std::sqrt(rho);
            long double weight = 1.;
            for (int k = 1; k < count; ++k)
            {
                weight *= -t / k;
                f += weight * moments[m + k];
                r += weight * scale * moments[m + k - 1];
                if (std::abs(weight) < 1e-19L)
                    break;
            }
            seeds[m] = {static_cast<double>(r - scale * f), static_cast<double>(f)};
        }
        return;
    }
    const double b = std::sqrt(t);
    const double endpoint = std::exp(-t);
    const double minus = scaled_erfc(a - b, u - 2. * a * b, endpoint);
    const double plus = scaled_erfc(a + b, u + 2. * a * b, endpoint);
    const double initial = 0.5 * root * (minus + plus);
    double f = 0.5 * root * (minus - plus) / b;
    seeds[0] = {initial / std::sqrt(rho) - scale * f, f};
    double previous = 2. * a * initial;
    for (int m = 0; m < order; ++m)
    {
        const double next = ((2 * m + 1) * f + previous - endpoint) / (2. * t);
        seeds[m + 1] = {scale * (f - next), next};
        previous = 2. * u * f;
        f = next;
    }
}
} // namespace ATV::cpu::scf::internal
