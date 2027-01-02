#pragma once

/// @file cuda/neighbor/cluster_bounds.cuh
/// @brief Bounding boxes of atom clusters, the periodic tests on them and
///        the view of a rebuilt cluster set that a tile search reads.

#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cuda/std/limits.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cmath>

namespace ATV::cuda::md::nlist
{

struct ClusterBounds
{
    const force_t* min_x;
    const force_t* min_y;
    const force_t* min_z;
    const force_t* max_x;
    const force_t* max_y;
    const force_t* max_z;
};

/// @brief The sorted clusters of one rebuild, as a tile search reads them.
///
/// Everything stays as the rebuild left it until the next one, the positions
/// included: a search between two rebuilds finds the same pairs.
struct TileSource
{
    const pos_t *x = nullptr, *y = nullptr, *z = nullptr; ///< Slot positions at the rebuild [length].
    const int* orig_index = nullptr;                      ///< Slot -> atom row, negative for a pad slot.
    const int* atom_slot = nullptr;                       ///< Atom row -> slot.
    ClusterBounds bounds{};
    const force_t* large_bounds = nullptr; ///< Six planes over groups of 32 clusters.
    int num_clusters = 0;
    int num_rows = 0;                ///< Atom rows, live or not.
    const int* live_atoms = nullptr; ///< Device count of the live rows, or null for all.
    bool periodic = true;
    force_t cutoff = 0;                      ///< A pair is listed up to cutoff + b_i + b_j.
    const force_t* buffer = nullptr;         ///< b of each slot.
    const force_t* largest_buffer = nullptr; ///< Device word.
    Box box{};
    /// Excluded partners of each atom row (both directions), null for none.
    const int* excl_offsets = nullptr;
    const int* excl_partners = nullptr;
};

/// @brief What a few lattice translations can round away from the coordinates
///        between `lo` and `hi` on axis `d`, in the precision T.
template <typename T>
__device__ __forceinline__ T coordinate_slack(T lo, T hi, const BoxGeometry<T>& box, int d)
{
    const T cell = fabs(box.cell[3 * d]) + fabs(box.cell[3 * d + 1]) + fabs(box.cell[3 * d + 2]);
    return T(4) * ::cuda::std::numeric_limits<T>::epsilon() * (fabs(lo) + fabs(hi) + cell);
}

/// @brief Bounds of the groups of 32 consecutive clusters.
__device__ __forceinline__ ClusterBounds group_bounds(const force_t* planes, int num_groups)
{
    return {planes,
            planes + num_groups,
            planes + 2 * num_groups,
            planes + 3 * num_groups,
            planes + 4 * num_groups,
            planes + 5 * num_groups};
}

// Templated on `bool Ortho` so the triclinic min_image branch is
// dead-eliminated from the orthorhombic specialization.
template <bool Ortho, typename T>
__device__ T min_aabb_dist_sq(T ci_min_x, T ci_min_y, T ci_min_z, T ci_max_x, T ci_max_y, T ci_max_z, T cj_min_x,
                              T cj_min_y, T cj_min_z, T cj_max_x, T cj_max_y, T cj_max_z, bool periodic,
                              BoxGeometry<T> box)
{
    T cx_i = (ci_min_x + ci_max_x) * T(0.5);
    T cy_i = (ci_min_y + ci_max_y) * T(0.5);
    T cz_i = (ci_min_z + ci_max_z) * T(0.5);
    T cx_j = (cj_min_x + cj_max_x) * T(0.5);
    T cy_j = (cj_min_y + cj_max_y) * T(0.5);
    T cz_j = (cj_min_z + cj_max_z) * T(0.5);

    T dx = cx_j - cx_i;
    T dy = cy_j - cy_i;
    T dz = cz_j - cz_i;
    if (periodic)
    {
        if constexpr (Ortho)
        {
            dx -= T(box.cell[0]) * nearbyint(dx * T(box.inv_l[0]));
            dy -= T(box.cell[4]) * nearbyint(dy * T(box.inv_l[1]));
            dz -= T(box.cell[8]) * nearbyint(dz * T(box.inv_l[2]));
        }
        else
        {
            box.min_image(dx, dy, dz);
        }
    }

    T hx_i = (ci_max_x - ci_min_x) * T(0.5);
    T hy_i = (ci_max_y - ci_min_y) * T(0.5);
    T hz_i = (ci_max_z - ci_min_z) * T(0.5);
    T hx_j = (cj_max_x - cj_min_x) * T(0.5);
    T hy_j = (cj_max_y - cj_min_y) * T(0.5);
    T hz_j = (cj_max_z - cj_min_z) * T(0.5);

    T gx = fmax(T(0), fabs(dx) - hx_i - hx_j);
    T gy = fmax(T(0), fabs(dy) - hy_i - hy_j);
    T gz = fmax(T(0), fabs(dz) - hz_i - hz_j);
    return gx * gx + gy * gy + gz * gz;
}
// Conservative periodic lower bound for skew cells. Any separation q − p of
// points in the two boxes is d + e with d the center difference and
// |e_j| <= h_j (summed half-extents). Lattice vectors are the cell columns,
// so the fractional coordinate along reciprocal vector b_k (row k of the
// inverse cell) of every periodic image lies in [s_k − r_k, s_k + r_k] + Z,
// r_k = Σ_j h_j |b_kj|.
//  1. Projection bound, valid for every image: |v| >= |v·b_k| / |b_k|, so
//     the distance of that interval to the nearest integer times the plane
//     spacing w_k = 1/|b_k| bounds all images; the largest k is kept.
//  2. Image bound: an image n further than one cell from the rounded center
//     difference has |s_k + n_k| >= 1.5 along some k; when (1.5 − r_k) w_k
//     exceeds the search radius for every k, only the 27 nearest images can
//     interact, and the Cartesian AABB gap of each bounds its distance.
// The larger of the two is returned. Intervals are widened by a rounding
// margin, so a doubtful pair is kept for the exact per-atom mask.
template <typename T>
__device__ T skew_periodic_lower_bound_sq(T ci_min_x, T ci_min_y, T ci_min_z, T ci_max_x, T ci_max_y, T ci_max_z,
                                          T cj_min_x, T cj_min_y, T cj_min_z, T cj_max_x, T cj_max_y, T cj_max_z,
                                          const BoxGeometry<T>& box, T search_sq)
{
    const T d[3] = {T(0.5) * (cj_min_x + cj_max_x - ci_min_x - ci_max_x),
                    T(0.5) * (cj_min_y + cj_max_y - ci_min_y - ci_max_y),
                    T(0.5) * (cj_min_z + cj_max_z - ci_min_z - ci_max_z)};
    const T h[3] = {T(0.5) * (ci_max_x - ci_min_x + cj_max_x - cj_min_x),
                    T(0.5) * (ci_max_y - ci_min_y + cj_max_y - cj_min_y),
                    T(0.5) * (ci_max_z - ci_min_z + cj_max_z - cj_min_z)};
    constexpr T kSlack = T(64) * ::cuda::std::numeric_limits<T>::epsilon();
    T projection = T(0);
    T s_round[3];
    bool images_bounded = true;
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        T s = T(0);
        T r = T(0);
        T norm2 = T(0);
#pragma unroll
        for (int j = 0; j < 3; ++j)
        {
            const T b = box.inv_cell[3 * k + j];
            s += b * d[j];
            r += fabs(b) * h[j];
            norm2 += b * b;
        }
        s_round[k] = nearbyint(s);
        const T margin = kSlack * (fabs(s) + r + T(1));
        const T spacing = rsqrt(norm2);
        const T gap = fabs(s - s_round[k]) - r - margin;
        if (gap > T(0))
            projection = fmax(projection, gap * spacing);
        const T far = (T(1.5) - r - margin) * spacing;
        images_bounded = images_bounded && far > T(0) && far * far > search_sq;
    }
    T bound = projection * projection;
    if (images_bounded)
    {
        T nearest = ::cuda::std::numeric_limits<T>::infinity();
        for (int n0 = -1; n0 <= 1; ++n0)
        {
            for (int n1 = -1; n1 <= 1; ++n1)
            {
                for (int n2 = -1; n2 <= 1; ++n2)
                {
                    const T t[3] = {T(n0) - s_round[0], T(n1) - s_round[1], T(n2) - s_round[2]};
                    T gap2 = T(0);
#pragma unroll
                    for (int j = 0; j < 3; ++j)
                    {
                        const T v =
                            d[j] + box.cell[3 * j] * t[0] + box.cell[3 * j + 1] * t[1] + box.cell[3 * j + 2] * t[2];
                        const T g = fabs(v) - h[j] - kSlack * (fabs(v) + h[j] + T(1));
                        if (g > T(0))
                            gap2 += g * g;
                    }
                    nearest = fmin(nearest, gap2);
                }
            }
        }
        bound = fmax(bound, nearest);
    }
    return bound;
}

template <bool Ortho, typename T>
__device__ bool bounds_interact(ClusterBounds a, int ai, ClusterBounds b, int bi, bool periodic, T cutoff_sq,
                                BoxGeometry<T> box)
{
    // Axis-aligned Cartesian bounds under a skew lattice do not guarantee
    // that center minimum-image selects the closest box image; use the
    // fractional-projection lower bound instead.
    if constexpr (!Ortho)
    {
        if (periodic)
        {
            const T search_sq = cutoff_sq * (T(1) + T(1e-5));
            return skew_periodic_lower_bound_sq<T>(a.min_x[ai], a.min_y[ai], a.min_z[ai], a.max_x[ai], a.max_y[ai],
                                                   a.max_z[ai], b.min_x[bi], b.min_y[bi], b.min_z[bi], b.max_x[bi],
                                                   b.max_y[bi], b.max_z[bi], box, search_sq) <= search_sq;
        }
    }
    return min_aabb_dist_sq<Ortho, T>(a.min_x[ai], a.min_y[ai], a.min_z[ai], a.max_x[ai], a.max_y[ai], a.max_z[ai],
                                      b.min_x[bi], b.min_y[bi], b.min_z[bi], b.max_x[bi], b.max_y[bi], b.max_z[bi],
                                      periodic, box) <= cutoff_sq;
}

} // namespace ATV::cuda::md::nlist
