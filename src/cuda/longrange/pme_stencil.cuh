/// Centred PPPM mapping of an atom to its stencil.
#pragma once
#include "atomiverse/core/pppm_ik.h"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <cmath>
namespace ATV::cuda::kernels
{
// Canonical Essmann/Amber fill_bspline on device. theta[k]=M_n(frac+n-1-k),
// dtheta[k]=dM/d(frac). order n ≤ 12.
template <int Order>
__device__ __forceinline__ void pme_bspline(force_t frac, int runtime_order, force_t* theta, force_t* dtheta)
{
    const int n = Order > 0 ? Order : runtime_order;
    theta[n - 1] = static_cast<force_t>(0);
    theta[1] = frac;
    theta[0] = static_cast<force_t>(1) - frac;
    for (int k = 3; k < n; ++k)
    {
        const force_t div = static_cast<force_t>(1) / (k - 1);
        theta[k - 1] = div * frac * theta[k - 2];
        for (int j = 1; j < k - 1; ++j)
            theta[k - 1 - j] = div * ((frac + j) * theta[k - 2 - j] + (k - j - frac) * theta[k - 1 - j]);
        theta[0] = div * (static_cast<force_t>(1) - frac) * theta[0];
    }
    dtheta[0] = -theta[0];
    for (int j = 1; j < n; ++j)
        dtheta[j] = theta[j - 1] - theta[j];
    const force_t div = static_cast<force_t>(1) / (n - 1);
    theta[n - 1] = div * frac * theta[n - 2];
    for (int j = 1; j < n - 1; ++j)
        theta[n - 1 - j] = div * ((frac + j) * theta[n - 2 - j] + (n - j - frac) * theta[n - 1 - j]);
    theta[0] = div * (static_cast<force_t>(1) - frac) * theta[0];
}

/// @brief Whether FP32 numbers hold the nine factors (row per mesh axis) that
///        turn a mesh gradient into a force, with a margin of 2^60.
///
/// One column is summed for each force component, so its largest entry
/// decides. A smaller one may underflow: what it loses is below the last bit
/// of the component. Round-off of a cell given by lengths and angles, or a
/// small tilt, is no reason to refuse the matrix.
__host__ __device__ __forceinline__ bool force_matrix_fits(const double (&entry)[9])
{
    bool fits = true;
    for (int column = 0; column < 3; ++column)
    {
        double largest = 0;
        for (int row = 0; row < 3; ++row)
        {
            const double magnitude = fabs(entry[3 * row + column]);
            fits = fits && magnitude < 0x1p60; // False for NaN.
            largest = magnitude > largest ? magnitude : largest;
        }
        fits = fits && largest > 0x1p-60;
    }
    return fits;
}

// Each grid dimension is at least order+1 and every stencil index lies in
// [-(order-1), K + order/2] (SPME: [⌊u⌋-(order-1), ⌊u⌋]; PPPM: nx + nlower …
// nx + nupper, nx ≤ K). One adjustment suffices, including the rounded u==K
// edge.
__device__ __forceinline__ int wrap_idx(int v, int K)
{
    if (v < 0)
        v += K;
    if (v >= K)
        v -= K;
    return v;
}

/// @brief First grid point of an atom's stencil on one axis, and the B-spline
///        argument of its weights (`pme_bspline`).
///
/// Pppm: centred stencil — θ[a] at nx + nlower + a (core/pppm_ik.h). Otherwise
/// the Essmann one-sided stencil — θ[a] at ⌊u⌋ − (n−1) + a.
/// @tparam Real `double`, or `TwoFloat` for the one-sided stencil.
template <bool Pppm, class Real>
__device__ __forceinline__ int mesh_stencil(Real u, int n, Real& frac)
{
    if constexpr (Pppm)
    {
        return longrange::pppm_particle_map(u, n, frac) + longrange::pppm_stencil_lower(n);
    }
    else
    {
        const auto u0 = floor(u);
        frac = u - u0;
        return static_cast<int>(u0) - (n - 1);
    }
}

/// @brief Place of a thread in the interpolation from the mesh.
///
/// The n planes of an atom's stencil along the last axis go to n adjacent
/// lanes of one subgroup, which then add up their parts. A subgroup takes as
/// many whole atoms as fit; its last lanes stay idle.
struct StencilLane
{
    int atom;  ///< Atom row, or the atom count for a lane without one.
    int plane; ///< Plane of the stencil, 0 to n − 1.

    __device__ __forceinline__ StencilLane(int atoms, int n)
    {
        const int per_subgroup = warp::kSubgroupSize / n;
        const int lane = warp::lane();
        const int subgroup = (blockIdx.x * blockDim.x + threadIdx.x) / warp::kSubgroupSize;
        const int row = subgroup * per_subgroup + lane / n;
        plane = lane % n;
        atom = lane < per_subgroup * n && row < atoms ? row : atoms;
    }

    /// @brief Threads that cover `atoms` stencils of n planes.
    static int threads(int atoms, int n)
    {
        const int per_subgroup = warp::kSubgroupSize / n;
        return (atoms + per_subgroup - 1) / per_subgroup * warp::kSubgroupSize;
    }

    /// @brief Add the parts of all planes on the lane of plane 0. Every lane
    ///        of the subgroup takes part; the other lanes get no result.
    template <int Order>
    __device__ __forceinline__ static void sum_planes(force_t (&part)[3], int runtime_order)
    {
        const int n = Order > 0 ? Order : runtime_order;
        force_t moving[3] = {part[0], part[1], part[2]};
        for (int step = 1; step < n; ++step)
        {
#pragma unroll
            for (int d = 0; d < 3; ++d)
            {
                moving[d] = warp::shuffle_down(moving[d], 1);
                part[d] += moving[d];
            }
        }
    }
};

} // namespace ATV::cuda::kernels
