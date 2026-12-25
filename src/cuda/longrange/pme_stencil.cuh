/// Centered PPPM mapping after LAMMPS src/KSPACE/pppm.cpp (e8c4c278a8).
/// LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
#pragma once
#include "atomiverse/core/pppm_ik.h"
#include "atomiverse/cuda/frame/types.cuh"
namespace ATV::cuda::kernels {
// Canonical Essmann/Amber fill_bspline on device. theta[k]=M_n(frac+n-1-k),
// dtheta[k]=dM/d(frac). order n ≤ 12.
template <int Order>
__device__ __forceinline__ void pme_bspline(force_t frac, int runtime_order,
                                            force_t* theta, force_t* dtheta) {
    const int n = Order > 0 ? Order : runtime_order;
    theta[n - 1] = force_t(0);
    theta[1] = frac;
    theta[0] = force_t(1) - frac;
    for (int k = 3; k < n; ++k) {
        const force_t div = force_t(1) / (k - 1);
        theta[k - 1] = div * frac * theta[k - 2];
        for (int j = 1; j < k - 1; ++j)
            theta[k - 1 - j] = div
                               * ((frac + j) * theta[k - 2 - j]
                                  + (k - j - frac) * theta[k - 1 - j]);
        theta[0] = div * (force_t(1) - frac) * theta[0];
    }
    dtheta[0] = -theta[0];
    for (int j = 1; j < n; ++j)
        dtheta[j] = theta[j - 1] - theta[j];
    const force_t div = force_t(1) / (n - 1);
    theta[n - 1] = div * frac * theta[n - 2];
    for (int j = 1; j < n - 1; ++j)
        theta[n - 1 - j] = div
                           * ((frac + j) * theta[n - 2 - j]
                              + (n - j - frac) * theta[n - 1 - j]);
    theta[0] = div * (force_t(1) - frac) * theta[0];
}

// Each grid dimension is at least order+1 and every stencil index lies in
// [-(order-1), K + order/2] (SPME: [⌊u⌋-(order-1), ⌊u⌋]; PPPM: nx + nlower …
// nx + nupper, nx ≤ K). One adjustment suffices, including the rounded u==K
// edge.
__device__ __forceinline__ int wrap_idx(int v, int K) {
    if (v < 0)
        v += K;
    if (v >= K)
        v -= K;
    return v;
}

/// @brief B-spline weights of one axis and the first grid point they belong to.
///
/// Pppm: LAMMPS centred stencil — θ[a] at nx + nlower + a (core/pppm_ik.h).
/// Otherwise the Essmann one-sided stencil — θ[a] at ⌊u⌋ − (n−1) + a.
template <int Order, bool Pppm>
__device__ __forceinline__ int mesh_stencil(double u, int n, force_t* theta,
                                            force_t* dtheta) {
    if constexpr (Pppm) {
        double frac = 0.0;
        const int nx = longrange::pppm_particle_map(u, n, frac);
        pme_bspline<Order>(force_t(frac), n, theta, dtheta);
        return nx + longrange::pppm_stencil_lower(n);
    } else {
        const int u0 = int(floor(u));
        pme_bspline<Order>(force_t(u - u0), n, theta, dtheta);
        return u0 - (n - 1);
    }
}

} // namespace ATV::cuda::kernels
