/// @brief Multipole parameters for the original PDDG fits.
#pragma once

#include "atomiverse/semiempirical/am1_parameters.h"
#include <cmath>
#include <numbers>

namespace ATV::semiempirical::internal
{
// Match the one-center integrals with the screened multipoles using the
// five secant updates of the NDDO parametrization.
inline double screening_root(double start, double target, auto integral)
{
    double x = start;
    double y = start + 0.04;
    for (int step = 0; step < 5; ++step)
    {
        const double fx = integral(x);
        const double delta = integral(y) - fx;
        if (std::abs(delta) < 1.e-25)
            break;
        const double next = x + (y - x) * (target - fx) / delta;
        x = y;
        y = next;
    }
    return y;
}

// The PDDG free-atom energies are independent fit parameters. Only the
// multipoles are derived from the Slater exponents and one-center integrals.
inline void pddg_multipoles(AM1Parameter& p)
{
    p.sto6g = true;
    p.am = p.gss / p.hartree_ev();
    if (p.n_orbitals == 1)
    {
        p.ad = p.aq = p.am;
        return;
    }
    const double n = p.principal_p;
    p.dd = (2 * n + 1) * std::pow(4 * p.zs * p.zp, n + 0.5) / (std::numbers::sqrt3 * std::pow(p.zs + p.zp, 2 * n + 2));
    p.qq = std::sqrt((4 * n * n + 6 * n + 2) / 20) / p.zp;
    const double dd2 = p.dd * p.dd;
    const double qq2 = p.qq * p.qq;
    const double hsp = p.hsp / p.hartree_ev();
    const double hpp = 0.5 * (p.gpp - p.gp2) / p.hartree_ev();
    p.ad = screening_root(std::cbrt(hsp / dd2), hsp,
                          [dd2](double x) { return 0.5 * (x - 1 / std::sqrt(4 * dd2 + 1 / (x * x))); });
    p.aq = screening_root(std::pow(hpp / (3 * qq2 * qq2), 0.2), hpp, [qq2](double x) {
        return 0.25 * x - 0.5 / std::sqrt(4 * qq2 + 1 / (x * x)) + 0.25 / std::sqrt(8 * qq2 + 1 / (x * x));
    });
}
} // namespace ATV::semiempirical::internal
