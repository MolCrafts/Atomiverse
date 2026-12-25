// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2015 Narbe Mardirossian and Susi Lehtola
// Screening adapted from libxc 7.1.2 src/work_mgga_inc.c (M.A.L. Marques,
// 2006–2018; X. Andrade, 2019) and src/functionals.c. See MPL-2.0.txt.
#include "kernel.h"

#include "double_double.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>

namespace ATV::cpu::xc::internal::wb97m {

namespace {

constexpr double M_PI_VALUE = std::numbers::pi_v<double>;
struct hyb_mgga_xc_wb97_mv_params {
    double c_x[3], c_ss[5], c_os[6];
};

// libxc 7.1.2 src/hyb_mgga_xc_wb97mv.c, par_wb97m_v.
// VV10 is a separate nonlocal contribution and is not invoked here.
inline constexpr hyb_mgga_xc_wb97_mv_params coefficients{
    {0.85, 1.007, 0.259},
    {0.443, -1.437, -4.535, -3.39, 4.278},
    {1.0, 1.358, 2.924, -8.812, -1.39, 9.142}};
inline constexpr struct xc_func_type {
    const hyb_mgga_xc_wb97_mv_params* params = &coefficients;
    double cam_omega = 0.3;
    double dens_threshold = 1e-13;
    double zeta_threshold = std::numeric_limits<double>::epsilon();
} functional;

template <class Real>
struct mgga_out {
    Real* zk;
    Real* vrho;
    Real* vsigma;
    Real* vtau;
};

namespace binary64 {
using real_t = double;
using xc_mgga_out_params = mgga_out<real_t>;
using std::cbrt, std::erf, std::exp, std::expm1, std::hypot, std::log,
    std::log1p, std::pow, std::sqrt;
#include "kernels.inc"
} // namespace binary64

namespace extended {
using real_t = double_double::dd;
using xc_mgga_out_params = mgga_out<real_t>;
using double_double::cbrt, double_double::erf, double_double::exp,
    double_double::expm1, double_double::hypot, double_double::log,
    double_double::log1p, double_double::pow, double_double::sqrt;
static inline real_t libxc_cbrt(real_t x) { return cbrt(x); }
#include "kernels.inc"
} // namespace extended

// libxc work_mgga screening: density, sigma and tau floors, then the
// Fermi-hole-curvature cap. The kernels are evaluated at these ingredients.
struct Screened {
    double rho[2]{}, sigma[3]{}, tau[2]{};
};
Screened screen(bool restricted, double ra, double rb, double saa, double sab,
                double sbb, double ta, double tb) {
    const double total = ra + rb;
    Screened s;
    auto& rho = s.rho;
    auto& sigma = s.sigma;
    auto& tau = s.tau;
    const auto density_floor = functional.dens_threshold;
    static const double sigma_floor = [] {
        const double threshold = std::pow(functional.dens_threshold, 4.0 / 3.0);
        return threshold * threshold;
    }();
    constexpr double tau_floor = 1e-20;
    // The installed PySCF libxc build advertises XC_FLAGS_ENFORCE_FHC
    // for 531. Apply the work_mgga cap after the sigma and tau floors;
    // the generated potential is evaluated at those screened ingredients.
    const auto screen_sigma = [](double gradient_sq, double density,
                                 double kinetic_density) {
        return std::min(std::max(sigma_floor, gradient_sq),
                        8.0 * density * kinetic_density);
    };
    rho[0] = restricted ? total : std::max(density_floor, ra);
    tau[0] = std::max(tau_floor, restricted ? ta + tb : ta);
    sigma[0] =
        screen_sigma(restricted ? saa + 2 * sab + sbb : saa, rho[0], tau[0]);
    if (!restricted) {
        rho[1] = std::max(density_floor, rb);
        tau[1] = std::max(tau_floor, tb);
        sigma[2] = screen_sigma(sbb, rho[1], tau[1]);
        const double bound = 0.5 * (sigma[0] + sigma[2]);
        sigma[1] = std::clamp(sab, -bound, bound);
    }

    return s;
}

} // namespace

Point evaluate(bool restricted, bool first, double ra, double rb, double saa,
               double sab, double sbb, double ta, double tb) {
    Point out;
    const double total = ra + rb;
    if (total < functional.dens_threshold)
        return out;
    const Screened screened = screen(restricted, ra, rb, saa, sab, sbb, ta, tb);
    const auto& rho = screened.rho;
    const auto& sigma = screened.sigma;
    const auto& tau = screened.tau;
    // As one spin empties, the opposite-spin correlation e_c(n, zeta) minus
    // the two same-spin terms cancels to O(1 - |zeta|) of its parts, and the
    // spin-b potentials scale that difference by powers of 1/n_b. binary64
    // then keeps only eps/(1 - |zeta|) of it (5e-4 relative at the density
    // floor), so below 1 - |zeta| = 1e-3 the polarized kernel runs in
    // double-double; elsewhere its binary64 error stays below 3e-13.
    const bool near_polarized =
        !restricted && std::min(rho[0], rho[1]) < 5e-4 * (rho[0] + rho[1]);
    if (near_polarized) {
        using double_double::dd;
        const dd xrho[2]{rho[0], rho[1]}, xtau[2]{tau[0], tau[1]},
            xsigma[3]{sigma[0], sigma[1], sigma[2]};
        dd energy, vrho[2], vsigma[3], vtau[2];
        extended::xc_mgga_out_params output{&energy, first ? vrho : nullptr,
                                            first ? vsigma : nullptr,
                                            first ? vtau : nullptr};
        (first ? extended::func_vxc_pol : extended::func_exc_pol)(
            &functional, xrho, xsigma, xtau, &output);
        out.energy = double(energy);
        for (int i = 0; i < 2; ++i) {
            out.vrho[i] = double(vrho[i]);
            out.vtau[i] = double(vtau[i]);
        }
        for (int i = 0; i < 3; ++i)
            out.vsigma[i] = double(vsigma[i]);
    } else {
        binary64::xc_mgga_out_params output{
            &out.energy, first ? out.vrho : nullptr,
            first ? out.vsigma : nullptr, first ? out.vtau : nullptr};
        const auto kernel =
            restricted
                ? (first ? binary64::func_vxc_unpol : binary64::func_exc_unpol)
                : (first ? binary64::func_vxc_pol : binary64::func_exc_pol);
        kernel(&functional, rho, sigma, tau, &output);
    }
    if (restricted && first) {
        // Pull derivatives of the total ingredients back to spin fields.
        out.vrho[1] = out.vrho[0];
        out.vsigma[1] = 2 * out.vsigma[0];
        out.vsigma[2] = out.vsigma[0];
        out.vtau[1] = out.vtau[0];
    }
    out.energy *= total;
    return out;
}
} // namespace ATV::cpu::xc::internal::wb97m
