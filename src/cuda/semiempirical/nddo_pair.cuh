/// @file cuda/semiempirical/nddo_pair.cuh
/// @brief Device-only scalar pair laws shared by NDDO ERI and Hcore kernels.
/// Radial multipoles follow cpu/semiempirical/nddo_two_electron.cpp.
#pragma once
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_fock.cuh"
#include "nddo_derivative.cuh"
#include <cmath>

namespace ATV::cuda::semiempirical::internal::detail
{

// (ij|kl) of the s and p orbitals of one atom [eV].
__device__ inline double one_center_integral(const NDDOAtom& a, int i, int j, int k, int l)
{
    if (i == j && k == l)
    {
        if (i == 0 && k == 0)
            return a.gss;
        if (i == 0 || k == 0)
            return a.gsp;
        return i == k ? a.gpp : a.gp2;
    }
    if ((i == k && j == l) || (i == l && j == k))
    {
        if (i == 0 || j == 0)
            return a.hsp;
        return 0.5 * (a.gpp - a.gp2);
    }
    return 0.0;
}

// A multipole of one atom is a set of point charges. Their lengths are the
// dipole or quadrupole distance, and every interaction is a sum of inverse
// distances with one additive term per pair of multipoles (MNDO, TCA 46, 89).
struct ChargePair
{
    signed char order_i, order_j; // 0 monopole, 1 dipole, 2 quadrupole
    signed char along_i, along_j; // On the axis of the pair, in units of the multipole length.
    signed char side_i, side_j;   // Normal to the axis.
    signed char crossed;          // The two normal displacements are perpendicular.
};
static __device__ __constant__ ChargePair charge_pairs[69] = {
    {0, 0, 0, 0, 0, 0, 0},   {1, 0, 1, 0, 0, 0, 0},    {1, 0, -1, 0, 0, 0, 0},  {2, 0, -2, 0, 0, 0, 0},
    {2, 0, 2, 0, 0, 0, 0},   {2, 0, 0, 0, 0, 0, 0},    {2, 0, 0, 0, 2, 0, 0},   {0, 1, 0, -1, 0, 0, 0},
    {0, 1, 0, 1, 0, 0, 0},   {0, 2, 0, -2, 0, 0, 0},   {0, 2, 0, 2, 0, 0, 0},   {0, 2, 0, 0, 0, 0, 0},
    {0, 2, 0, 0, 0, 2, 0},   {1, 1, 0, 0, 1, -1, 0},   {1, 1, 0, 0, 1, 1, 0},   {1, 1, 1, -1, 0, 0, 0},
    {1, 1, -1, 1, 0, 0, 0},  {1, 1, -1, -1, 0, 0, 0},  {1, 1, 1, 1, 0, 0, 0},   {1, 2, 1, 0, 0, 0, 0},
    {1, 2, 1, 0, 0, 2, 0},   {1, 2, -1, 0, 0, 0, 0},   {1, 2, -1, 0, 0, 2, 0},  {2, 1, 0, -1, 0, 0, 0},
    {2, 1, 0, -1, 2, 0, 0},  {2, 1, 0, 1, 0, 0, 0},    {2, 1, 0, 1, 2, 0, 0},   {1, 2, 1, -2, 0, 0, 0},
    {1, 2, -1, -2, 0, 0, 0}, {1, 2, 1, 2, 0, 0, 0},    {1, 2, -1, 2, 0, 0, 0},  {2, 1, 2, -1, 0, 0, 0},
    {2, 1, 2, 1, 0, 0, 0},   {2, 1, -2, -1, 0, 0, 0},  {2, 1, -2, 1, 0, 0, 0},  {2, 2, 0, 0, 0, 0, 0},
    {2, 2, 0, 0, 2, -2, 0},  {2, 2, 0, 0, 2, 2, 0},    {2, 2, 0, 0, 2, 0, 0},   {2, 2, 0, 0, 0, 2, 0},
    {2, 2, 0, 0, 2, 2, 1},   {2, 2, 0, -2, 0, 0, 0},   {2, 2, 0, -2, 2, 0, 0},  {2, 2, 0, 2, 0, 0, 0},
    {2, 2, 0, 2, 2, 0, 0},   {2, 2, 2, 0, 0, 0, 0},    {2, 2, 2, 0, 0, 2, 0},   {2, 2, -2, 0, 0, 0, 0},
    {2, 2, -2, 0, 0, 2, 0},  {2, 2, 2, -2, 0, 0, 0},   {2, 2, 2, 2, 0, 0, 0},   {2, 2, -2, -2, 0, 0, 0},
    {2, 2, -2, 2, 0, 0, 0},  {1, 2, 0, -1, 1, -1, 0},  {1, 2, 0, 1, 1, -1, 0},  {1, 2, 0, -1, 1, 1, 0},
    {1, 2, 0, 1, 1, 1, 0},   {2, 1, 1, 0, 1, -1, 0},   {2, 1, -1, 0, 1, -1, 0}, {2, 1, 1, 0, 1, 1, 0},
    {2, 1, -1, 0, 1, 1, 0},  {2, 2, 1, -1, 1, -1, 0},  {2, 2, 1, -1, 1, 1, 0},  {2, 2, 1, 1, 1, -1, 0},
    {2, 2, 1, 1, 1, 1, 0},   {2, 2, -1, -1, 1, -1, 0}, {2, 2, -1, -1, 1, 1, 0}, {2, 2, -1, 1, 1, -1, 0},
    {2, 2, -1, 1, 1, 1, 0}};

template <class Scalar>
__device__ inline Scalar inverse_distance(const NDDOAtom& pi, const NDDOAtom& pj, const Scalar& r,
                                          const ChargePair& pair)
{
    const auto length = [](const NDDOAtom& a, int order) { return order == 0 ? 0. : (order == 1 ? a.dd : a.qq); };
    const auto radius = [](const NDDOAtom& a, int order) {
        return .5 / (order == 0 ? a.am : (order == 1 ? a.ad : a.aq));
    };
    const double li = length(pi, pair.order_i);
    const double lj = length(pj, pair.order_j);
    const double additive = radius(pi, pair.order_i) + radius(pj, pair.order_j);
    const double side = pair.side_i * li + pair.side_j * lj;
    const double normal =
        pair.crossed ? pair.side_i * li * (pair.side_i * li) + pair.side_j * lj * (pair.side_j * lj) : side * side;
    const Scalar distance = r + (pair.along_i * li + pair.along_j * lj);
    return 1. / sqrt(distance * distance + (additive * additive + normal));
}

// Every lane of a warp calls with the same arguments. inverse (69 entries,
// 13 unless Full) and ri (22) are shared. The integrals are ready after the
// next synchronization.
template <bool Full, class Scalar>
__device__ inline void radial_integrals(const NDDOAtom& pi, const NDDOAtom& pj, const Scalar& r_angstrom,
                                        Scalar* inverse, Scalar* ri)
{
    constexpr double ev = units::kHartreeInEv;
    constexpr double ev1 = ev / 2.0;
    constexpr double ev2 = ev1 / 2.0;
    const bool si = pi.n_orbitals >= 3;
    const bool sj = pj.n_orbitals >= 3;
    const Scalar r = r_angstrom / units::kBohrInAngstrom;
    const int lane = warp::lane();
    for (int k = lane; k < (Full ? 69 : 13); k += warp::kSubgroupSize)
    {
        const auto& pair = charge_pairs[k];
        if ((si || pair.order_i == 0) && (sj || pair.order_j == 0))
            inverse[k] = inverse_distance(pi, pj, r, pair);
    }
    if (lane < 22)
        ri[lane] = 0.;
    warp::sync();
    if (lane)
        return;
    const Scalar ee = ev * inverse[0];
    ri[0] = ee;
    Scalar qzze = 0.;
    Scalar qxxe = 0.;
    Scalar eqzz = 0.;
    Scalar eqxx = 0.;
    if (si)
    {
        qzze = ev2 * inverse[3] + ev2 * inverse[4] - ev1 * inverse[5];
        qxxe = ev1 * inverse[6] - ev1 * inverse[5];
        ri[1] = ev1 * inverse[2] - ev1 * inverse[1];
        ri[2] = ee + qzze;
        ri[3] = ee + qxxe;
    }
    if (sj)
    {
        eqzz = ev2 * inverse[9] + ev2 * inverse[10] - ev1 * inverse[11];
        eqxx = ev1 * inverse[12] - ev1 * inverse[11];
        ri[4] = ev1 * inverse[8] - ev1 * inverse[7];
        ri[10] = ee + eqzz;
        ri[11] = ee + eqxx;
    }
    if constexpr (Full)
    {
        if (!si || !sj)
            return;
        constexpr double ev3 = ev2 / 2.0;
        constexpr double ev4 = ev3 / 2.0;
        const Scalar dze = ri[1];
        const Scalar edz = ri[4];
        const Scalar dxdx = ev1 * inverse[13] - ev1 * inverse[14];
        const Scalar dzdz = ev2 * inverse[15] + ev2 * inverse[16] - ev2 * inverse[17] - ev2 * inverse[18];
        const Scalar dzqxx = ev2 * inverse[19] - ev2 * inverse[20] - ev2 * inverse[21] + ev2 * inverse[22];
        const Scalar qxxdz = ev2 * inverse[23] - ev2 * inverse[24] - ev2 * inverse[25] + ev2 * inverse[26];
        const Scalar dzqzz = (-ev3 * inverse[27]) + ev3 * inverse[28] - ev3 * inverse[29] + ev3 * inverse[30] -
                             ev2 * inverse[21] + ev2 * inverse[19];
        const Scalar qzzdz = (-ev3 * inverse[31]) + ev3 * inverse[32] - ev3 * inverse[33] + ev3 * inverse[34] +
                             ev2 * inverse[23] - ev2 * inverse[25];
        const Scalar qxxqxx =
            ev3 * inverse[36] + ev3 * inverse[37] - ev2 * inverse[38] - ev2 * inverse[39] + ev2 * inverse[35];
        const Scalar qxxqyy = ev2 * inverse[40] - ev2 * inverse[38] - ev2 * inverse[39] + ev2 * inverse[35];
        const Scalar qxxqzz = ev3 * inverse[42] + ev3 * inverse[44] - ev3 * inverse[41] - ev3 * inverse[43] -
                              ev2 * inverse[38] + ev2 * inverse[35];
        const Scalar qzzqxx = ev3 * inverse[46] + ev3 * inverse[48] - ev3 * inverse[45] - ev3 * inverse[47] -
                              ev2 * inverse[39] + ev2 * inverse[35];
        const Scalar qzzqzz = ev4 * inverse[49] + ev4 * inverse[50] + ev4 * inverse[51] + ev4 * inverse[52] -
                              ev3 * inverse[47] - ev3 * inverse[45] - ev3 * inverse[41] - ev3 * inverse[43] +
                              ev2 * inverse[35];
        const Scalar dxqxz = (-ev2 * inverse[53]) + ev2 * inverse[54] + ev2 * inverse[55] - ev2 * inverse[56];
        const Scalar qxzdx = (-ev2 * inverse[57]) + ev2 * inverse[58] + ev2 * inverse[59] - ev2 * inverse[60];
        const Scalar qxzqxz = ev3 * inverse[61] - ev3 * inverse[63] - ev3 * inverse[65] + ev3 * inverse[67] -
                              ev3 * inverse[62] + ev3 * inverse[64] + ev3 * inverse[66] - ev3 * inverse[68];
        ri[5] = dzdz;
        ri[6] = dxdx;
        ri[7] = edz + qzzdz;
        ri[8] = edz + qxxdz;
        ri[9] = qxzdx;
        ri[12] = dze + dzqzz;
        ri[13] = dze + dzqxx;
        ri[14] = dxqxz;
        ri[15] = ee + eqzz + qzze + qzzqzz;
        ri[16] = ee + eqzz + qxxe + qxxqzz;
        ri[17] = ee + eqxx + qzze + qzzqxx;
        ri[18] = ee + eqxx + qxxe + qxxqxx;
        ri[19] = qxzqxz;
        ri[20] = ee + eqxx + qxxe + qxxqyy;
        ri[21] = 0.5 * (qxxqxx - qxxqyy);
    }
}

template <class Scalar>
__device__ inline void pair_axes(Scalar dx, Scalar dy, Scalar dz, Scalar r, Scalar* axes)
{
    axes[0] = dx / r;
    axes[1] = dy / r;
    axes[2] = dz / r;
    axes[6] = fabs(axes[2]) < 0.8 ? -axes[1] : axes[2];
    axes[7] = fabs(axes[2]) < 0.8 ? axes[0] : Scalar(0.0);
    axes[8] = fabs(axes[2]) < 0.8 ? Scalar(0.0) : -axes[0];
    const Scalar t = sqrt(axes[6] * axes[6] + axes[7] * axes[7] + axes[8] * axes[8]);
    for (int d = 0; d < 3; ++d)
        axes[6 + d] /= t;
    for (int d = 0; d < 3; ++d)
        axes[3 + d] = axes[6 + (d + 1) % 3] * axes[(d + 2) % 3] - axes[6 + (d + 2) % 3] * axes[(d + 1) % 3];
}
// The 34 nonzero molecular-axis pair integrals and their 22 radial values.
// Packed local pair order is ss, xs, xx, ys, yx, yy, zs, zx, zy, zz.
static __device__ __constant__ int pair_row[34] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3,
                                                   4, 4, 5, 5, 5, 5, 5, 6, 6, 7, 7, 8, 9, 9, 9, 9, 9};
static __device__ __constant__ int pair_col[34] = {0, 1, 2, 5, 9, 0, 1, 2, 5, 9, 0, 1, 2, 5, 9, 3, 4,
                                                   3, 4, 0, 1, 2, 5, 9, 6, 7, 6, 7, 8, 0, 1, 2, 5, 9};
static __device__ __constant__ int radial_index[34] = {0,  4,  10, 11, 11, 1, 5,  12, 13, 13, 2,  7,
                                                       15, 17, 17, 6,  14, 9, 19, 3,  8,  16, 18, 20,
                                                       6,  14, 9,  19, 21, 3, 8,  16, 20, 18};
static __device__ __constant__ int local_row[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
static __device__ __constant__ int local_col[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};

template <class Scalar>
__device__ Scalar rotation_coefficient(const Scalar* axes, int global_pair, int molecular_pair)
{
    const int a = local_row[global_pair];
    const int b = local_col[global_pair];
    const int k = local_row[molecular_pair];
    const int l = local_col[molecular_pair];
    if (a == 0)
        return k == 0 ? 1.0 : 0.0;
    if (b == 0)
        return k > 0 && l == 0 ? axes[(k - 1) * 3 + a - 1] : Scalar(0.0);
    if (l == 0)
        return 0.0;
    const Scalar first = axes[(k - 1) * 3 + a - 1] * axes[(l - 1) * 3 + b - 1];
    return k == l ? first : first + axes[(l - 1) * 3 + a - 1] * axes[(k - 1) * 3 + b - 1];
}

} // namespace ATV::cuda::semiempirical::internal::detail
