#pragma once
#include "cam_exchange.cuh"

namespace ATV::cuda::xc::internal {
// Restricted BLYP energy per volume and derivatives with respect to total
// density and |grad rho|^2, in atomic units.
struct RestrictedBlyp {
    double energy, vrho, vsigma;
};

__device__ inline RestrictedBlyp blyp(double rho, double sigma) {
    if (rho < electronic::internal::kXcVacuumDensity)
        return {};
    sigma = fmax(sigma, 0.);
    const auto ex = exchange(rho / 2, sigma / 4, {});
    // Equal spins in xc_cam.cu's Miehlich form give x=y=w=1 and
    // common + diagonal/2 = (3 + 7 delta)/72. Differentiate at fixed
    // sigma using d/d log(rho) to avoid negative high powers of rho.
    const double t = 1 / cbrt(rho);
    const double inv = 1 / (1 + 0.349 * t);
    const double delta = t * (0.2533 + 0.349 * inv);
    const double ddelta = -t * (0.2533 + 0.349 * inv * inv) / 3;
    const double pref = 0.04918 * inv, damp = 0.132 * exp(-0.2533 * t);
    const double scale = t * t / (72 * rho * rho);
    const double slope = scale * (3 + 7 * delta);
    const double gradient = sigma * slope;
    const double term = gradient - 2 * 1.4356170000940957;
    const double eps = pref * (damp * term - 1);
    const double radial = sigma * scale * 7 * ddelta - (8. / 3) * gradient;
    return {2 * ex.energy + rho * eps,
            ex.rho + eps * (1 + (1 - inv) / 3)
                + pref * damp * (radial + 0.2533 * t * term / 3),
            ex.sigma / 2 + rho * pref * damp * slope};
}
} // namespace ATV::cuda::xc::internal
