// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2015 Narbe Mardirossian and Susi Lehtola
// Screening adapted from libxc 7.1.2 src/work_mgga_inc.c (M.A.L. Marques,
// 2006–2018; X. Andrade, 2019) and src/functionals.c. See MPL-2.0.txt.
#include "kernel.h"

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
    {1.0, 1.358, 2.924, -8.812, -1.39, 9.142}
};
inline constexpr struct xc_func_type {
    const hyb_mgga_xc_wb97_mv_params* params = &coefficients;
    double cam_omega = 0.3;
    double dens_threshold = 1e-13;
    double zeta_threshold = std::numeric_limits<double>::epsilon();
} functional;

struct xc_mgga_out_params {
    double* zk;
    double* vrho;
    double* vsigma;
    double* vtau;
};

#include "math.inc"

#define XC_CAT_IMPL(a, b) a##b
#define XC_CAT(a, b) XC_CAT_IMPL(a, b)
#define _KMAX 0
#include "generated_helpers.inc"
#define _SPIN_UNPOL 1
#define FUNC_NAME func_exc_unpol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#define _SPIN_UNPOL 0
#define FUNC_NAME func_exc_pol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#undef _KMAX
#define _KMAX 1
#include "generated_helpers.inc"
#define _SPIN_UNPOL 1
#define FUNC_NAME func_vxc_unpol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#define _SPIN_UNPOL 0
#define FUNC_NAME func_vxc_pol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#undef _KMAX
#undef XC_CAT
#undef XC_CAT_IMPL
#undef my_piecewise3
#undef M_CBRT2
#undef M_CBRT3
#undef M_CBRTPI

} // namespace

Point evaluate(bool restricted, bool first, double ra, double rb,
               double saa, double sab, double sbb, double ta, double tb) {
    Point out;
    const double total = ra + rb;
    if (total < functional.dens_threshold)
        return out;
    const auto density_floor = functional.dens_threshold;
    static const double sigma_floor = [] {
        const double threshold = std::pow(functional.dens_threshold, 4.0 / 3.0);
        return threshold * threshold;
    }();
    constexpr double tau_floor = 1e-20;
    double rho[2]{}, sigma[3]{}, tau[2]{};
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
    sigma[0] = screen_sigma(restricted ? saa + 2 * sab + sbb : saa,
                            rho[0], tau[0]);
    if (!restricted) {
        rho[1] = std::max(density_floor, rb);
        tau[1] = std::max(tau_floor, tb);
        sigma[2] = screen_sigma(sbb, rho[1], tau[1]);
        const double bound = 0.5 * (sigma[0] + sigma[2]);
        sigma[1] = std::clamp(sab, -bound, bound);
    }

    xc_mgga_out_params output{&out.energy, first ? out.vrho : nullptr,
                              first ? out.vsigma : nullptr,
                              first ? out.vtau : nullptr};
    const auto kernel = restricted ? (first ? func_vxc_unpol : func_exc_unpol)
                                   : (first ? func_vxc_pol : func_exc_pol);
    kernel(&functional, rho, sigma, tau, &output);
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
