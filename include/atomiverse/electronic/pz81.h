/// @file
/// @brief Slater exchange and original Perdew–Zunger correlation (PRB 23,
/// 5048, 1981), as in QE 7.6 XClib/qe_funct_corr_lda_lsda.f90, iflag=1.
#pragma once

#include "atomiverse/electronic/vwn5_endpoint.h"

#include <cmath>
#include <numbers>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_PZ_HD __host__ __device__
#else
#define ATV_PZ_HD
#endif

namespace ATV::electronic::internal {

/// @brief Correlation per electron and its derivatives under D = r_s d/dr_s.
struct PzChannel {
    double energy, radial, curvature;

    /// @brief Evaluate one polarization fit. Only a signed tail needs D²ε.
    /// @param r Wigner–Seitz radius in Bohr.
    /// @param x Shared ln(r) below one, sqrt(r) otherwise.
    /// @param polarized Select the fully polarized fit.
    /// @param second Compute curvature for the empty-channel continuation.
    /// @return ε, Dε, D²ε in Ha.
    ATV_PZ_HD static PzChannel evaluate(double r, double x, bool polarized,
                                        bool second) {
        if (r < 1) {
            const double a = polarized ? .01555 : .0311;
            const double b = polarized ? -.0269 : -.048;
            const double c = polarized ? .0007 : .002;
            const double d = polarized ? -.0048 : -.0116;
            const double tail = r * (c * x + d);
            return {a * x + b + tail, a + tail + c * r,
                    second ? tail + 2 * c * r : 0};
        }
        const double u = (polarized ? 1.3981 : 1.0529) * x;
        const double v = (polarized ? .2611 : .3334) * r;
        const double inv = 1 / (1 + u + v);
        const double e = (polarized ? -.0843 : -.1423) * inv;
        const double slope = (.5 * u + v) * inv;
        return {e, -e * slope,
                second ? e * (2 * slope * slope - (.25 * u + v) * inv) : 0};
    }
};

/// @brief PZ81 with linear continuation in a negative minority density.
/// @param alpha Signed alpha density [Bohr^-3].
/// @param beta Signed beta density [Bohr^-3].
/// @return Energy per volume and both variational potentials.
ATV_PZ_HD inline LsdaPoint pz81_point(double alpha, double beta) {
    const ProjectedSpinDensity density(alpha, beta);
    if (density.vacuum())
        return {};
    const double n = density.total();
    const double r = std::cbrt((.75 / std::numbers::pi) / n);
    const double x = r < 1 ? std::log(r) : std::sqrt(r);
    const auto p = PzChannel::evaluate(r, x, false, false);
    const double ex = -kSlaterExchange * std::cbrt(n);
    if (alpha == beta) {
        const double v = (4 * ex - p.radial) / 3 + p.energy;
        return {n * (ex + p.energy), v, v};
    }
    const bool swap = alpha < beta;
    const double minority = swap ? alpha : beta;
    const auto q = PzChannel::evaluate(r, x, true, minority < 0);
    const double a = 2 * (swap ? density.beta : density.alpha) / n;
    const double b = 2 * (swap ? density.alpha : density.beta) / n;
    const double ra = std::cbrt(a), rb = std::cbrt(b);
    double f, df;
    spin_interpolation(a, b, ra, rb, f, df);
    const double ec = p.energy + f * (q.energy - p.energy);
    const double vc = ec - (p.radial + f * (q.radial - p.radial)) / 3;
    const double angular = df * (q.energy - p.energy);
    double energy = n * (ec + .5 * ex * (a * ra + b * rb));
    double va = (4.0 / 3) * ex * ra + vc + b * angular;
    const double vb = (4.0 / 3) * ex * rb + vc - a * angular;
    if (minority < 0) {
        // At ζ=1, v_b = ε₁ − Dε₁/3 − 2f'(1)(ε₁−ε₀).
        // Differentiate e(a,0)+b v_b(a,0) using d/da = −D/(3a).
        energy += minority * vb;
        va -= minority / (3 * n)
              * (q.radial - q.curvature / 3 - 2 * df * (q.radial - p.radial));
    }
    return {energy, swap ? vb : va, swap ? va : vb};
}
} // namespace ATV::electronic::internal

#undef ATV_PZ_HD
