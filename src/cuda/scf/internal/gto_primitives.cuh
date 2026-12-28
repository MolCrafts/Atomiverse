/// @file cuda/scf/internal/gto_primitives.cuh
/// @brief Device primitives of the s and p Gaussian integrals: overlap and
///        kinetic (Obara–Saika), nuclear attraction and electron repulsion
///        (McMurchie–Davidson), with room for the raised p of a derivative.
///
/// Shared by the kernels of device_integrals.cu, device_forces.cu,
/// cartesian_integrals.cu and internal/point_charges.cu.
///
/// References:
///   Helgaker, Jørgensen, Olsen — MD recurrence
///   CPU twin: cpu/scf/native_integrals.cpp (overlap_prim_3d, eri_prim_md)
#pragma once

#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

namespace ATV::cuda::scf::internal
{
// Scalar and batched Boys share the stable law in core/gto.h.

__device__ __forceinline__ work_t dist2_device(work_t ax, work_t ay, work_t az, work_t bx, work_t by, work_t bz)
{
    work_t dx = ax - bx;
    work_t dy = ay - by;
    work_t dz = az - bz;
    return dx * dx + dy * dy + dz * dz;
}

/// Cartesian (lx,ly,lz) for shell angular L and cart index (px=0,py=1,pz=2).
__device__ __forceinline__ void cart_ang_device(int L, int cart, int ang[3])
{
    ang[0] = ang[1] = ang[2] = 0;
    if (L == 1)
    {
        if (cart == 0)
        {
            ang[0] = 1;
        }
        else if (cart == 1)
        {
            ang[1] = 1;
        }
        else
        {
            ang[2] = 1;
        }
    }
    else if (L == 2)
    {
        // fill_cart_comps: xx, xy, xz, yy, yz, zz.
        if (cart == 0)
        {
            ang[0] = 2;
        }
        else if (cart == 1)
        {
            ang[0] = 1;
            ang[1] = 1;
        }
        else if (cart == 2)
        {
            ang[0] = 1;
            ang[2] = 1;
        }
        else if (cart == 3)
        {
            ang[1] = 2;
        }
        else if (cart == 4)
        {
            ang[1] = 1;
            ang[2] = 1;
        }
        else
        {
            ang[2] = 2;
        }
    }
    else if (L == 3)
    {
        // fill_cart_comps(l=3): xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz.
        if (cart == 0)
        {
            ang[0] = 3;
        }
        else if (cart == 1)
        {
            ang[0] = 2;
            ang[1] = 1;
        }
        else if (cart == 2)
        {
            ang[0] = 2;
            ang[2] = 1;
        }
        else if (cart == 3)
        {
            ang[0] = 1;
            ang[1] = 2;
        }
        else if (cart == 4)
        {
            ang[0] = 1;
            ang[1] = 1;
            ang[2] = 1;
        }
        else if (cart == 5)
        {
            ang[0] = 1;
            ang[2] = 2;
        }
        else if (cart == 6)
        {
            ang[1] = 3;
        }
        else if (cart == 7)
        {
            ang[1] = 2;
            ang[2] = 1;
        }
        else if (cart == 8)
        {
            ang[1] = 1;
            ang[2] = 2;
        }
        else
        {
            ang[2] = 3;
        }
    }
    else if (L == 4)
    {
        // fill_cart_comps enumerates rows of constant x power. Within
        // each row the z power is the zero-based column.
        int row = 0;
        while (cart > row)
            cart -= ++row;
        ang[0] = L - row;
        ang[1] = row - cart;
        ang[2] = cart;
    }
}

// ── OS 1D overlap (imax,jmax ≤ 3 for kinetic on p) ───────────────────

__device__ inline void os_overlap_1d_device(work_t PA, work_t PB, work_t inv2g, work_t S00, int imax, int jmax,
                                            work_t* S)
{
    const int jstride = jmax + 1;
    S[0] = S00;
    for (int j = 0; j < jmax; ++j)
    {
        work_t prev = (j > 0) ? S[j - 1] : static_cast<work_t>(0);
        S[j + 1] = PB * S[j] + inv2g * static_cast<work_t>(j) * prev;
    }
    for (int i = 0; i < imax; ++i)
    {
        for (int j = 0; j <= jmax; ++j)
        {
            work_t s_im1 = (i > 0) ? S[(i - 1) * jstride + j] : static_cast<work_t>(0);
            work_t s_jm1 = (j > 0) ? S[i * jstride + j - 1] : static_cast<work_t>(0);
            S[(i + 1) * jstride + j] =
                PA * S[i * jstride + j] + inv2g * (static_cast<work_t>(i) * s_im1 + static_cast<work_t>(j) * s_jm1);
        }
    }
}

__device__ inline work_t overlap_prim_3d_device(const int a_ang[3], const int b_ang[3], work_t alpha_a,
                                                const work_t A[3], work_t alpha_b, const work_t B[3])
{
    const work_t gamma = alpha_a + alpha_b;
    const work_t mu = alpha_a * alpha_b / gamma;
    const work_t inv2g = static_cast<work_t>(0.5) / gamma;
    const work_t sqrt_pi_g = sqrt(static_cast<work_t>(ATV::units::pi) / gamma);
    auto result = static_cast<work_t>(1);
    for (int d = 0; d < 3; ++d)
    {
        const work_t dd = A[d] - B[d];
        const work_t Pd = (alpha_a * A[d] + alpha_b * B[d]) / gamma;
        const work_t PA = Pd - A[d];
        const work_t PB = Pd - B[d];
        const work_t S00 = sqrt_pi_g * exp(-mu * dd * dd);
        const int imax = a_ang[d];
        const int jmax = b_ang[d];
        // Force raise: imax,jmax ≤2 → (3)*(3)=9 cells
        work_t S[16];
        // NOLINTNEXTLINE(modernize-loop-convert): the index loop gives the shorter kernel
        for (int k = 0; k < 16; ++k)
            S[k] = static_cast<work_t>(0);
        os_overlap_1d_device(PA, PB, inv2g, S00, imax, jmax, S);
        result *= S[imax * (jmax + 1) + jmax];
    }
    return result;
}

__device__ inline work_t kinetic_prim_3d_device(const int a_ang[3], const int b_ang[3], work_t alpha_a,
                                                const work_t A[3], work_t alpha_b, const work_t B[3])
{
    const work_t gamma = alpha_a + alpha_b;
    const work_t mu = alpha_a * alpha_b / gamma;
    const work_t inv2g = static_cast<work_t>(0.5) / gamma;
    const work_t sqrt_pi_g = sqrt(static_cast<work_t>(ATV::units::pi) / gamma);

    int imax_all = a_ang[0];
    int jmax_base = b_ang[0];
    for (int d = 1; d < 3; ++d)
    {
        imax_all = max(a_ang[d], imax_all);
        jmax_base = max(b_ang[d], jmax_base);
    }
    const int im = imax_all;      // ≤ 1 for l≤1
    const int jm = jmax_base + 2; // ≤ 3
    const int jstride = jm + 1;   // ≤ 4
    // Force raise of p → d: im≤2, jm≤ jmax+2 ≤4 → (3)*(5)=15 cells
    work_t Sd[3][32];
    work_t S1d[3];
    for (int d = 0; d < 3; ++d)
    {
        const work_t dd = A[d] - B[d];
        const work_t Pd = (alpha_a * A[d] + alpha_b * B[d]) / gamma;
        const work_t PA = Pd - A[d];
        const work_t PB = Pd - B[d];
        const work_t S00 = sqrt_pi_g * exp(-mu * dd * dd);
        for (int k = 0; k < 32; ++k)
            Sd[d][k] = static_cast<work_t>(0);
        os_overlap_1d_device(PA, PB, inv2g, S00, im, jm, Sd[d]);
        S1d[d] = Sd[d][a_ang[d] * jstride + b_ang[d]];
    }

    auto prim_kin = static_cast<work_t>(0);
    for (int d = 0; d < 3; ++d)
    {
        const int i = a_ang[d];
        const int j = b_ang[d];
        const work_t beta = alpha_b;
        work_t s_ij = Sd[d][i * jstride + j];
        work_t s_ijp2 = Sd[d][i * jstride + j + 2];
        work_t s_ijm2 = (j >= 2) ? Sd[d][i * jstride + j - 2] : static_cast<work_t>(0);
        work_t T1d =
            -static_cast<work_t>(0.5) * (static_cast<work_t>(j * (j - 1)) * s_ijm2 -
                                         static_cast<work_t>(2) * beta * static_cast<work_t>(2 * j + 1) * s_ij +
                                         static_cast<work_t>(4) * beta * beta * s_ijp2);
        auto other = static_cast<work_t>(1);
        for (int e = 0; e < 3; ++e)
        {
            if (e != d)
                other *= S1d[e];
        }
        prim_kin += T1d * other;
    }
    return prim_kin;
}

// Force raise of p (L=1) needs ai/bj ≤ 2. Sized like CPU kDerivL for Lorb=1.
constexpr int kDeviceDerivL = 2;                     // max L after +1 raise
constexpr int kDeviceMDEDim = 2 * kDeviceDerivL + 1; // 5
constexpr int kDeviceMDEIDim = kDeviceDerivL + 2;    // 4
constexpr int kDeviceRNuc = 2 * kDeviceDerivL + 1;   // 5 (nuclear Ltot≤3)
constexpr int kDeviceREri = 2 * kDeviceDerivL + 2;   // 6 (ERI Ltot≤5)

/// MD E coeffs — CPU twin md_e_coeffs; ai,bj ≤ kDeviceDerivL.
__device__ inline void md_e_coeffs_device(int ai, int bj, work_t PA, work_t PB, work_t inv2g, work_t E[kDeviceMDEDim])
{
    for (int t = 0; t < kDeviceMDEDim; ++t)
        E[t] = static_cast<work_t>(0);
    work_t E_buf[kDeviceMDEIDim][kDeviceMDEDim];
    // NOLINTNEXTLINE(modernize-loop-convert): the index loop gives the shorter kernel
    for (int i = 0; i < kDeviceMDEIDim; ++i)
    {
        for (int t = 0; t < kDeviceMDEDim; ++t)
            E_buf[i][t] = static_cast<work_t>(0);
    }
    E_buf[0][0] = static_cast<work_t>(1);
    for (int i = 0; i < ai; ++i)
    {
        const int tmax = i + 1;
        for (int t = 0; t <= tmax && t < kDeviceMDEDim; ++t)
        {
            const work_t etm1 = (t > 0) ? E_buf[i][t - 1] : static_cast<work_t>(0);
            const work_t et = E_buf[i][t];
            const work_t etp1 = (t + 1 < kDeviceMDEDim) ? E_buf[i][t + 1] : static_cast<work_t>(0);
            E_buf[i + 1][t] = inv2g * etm1 + PA * et + static_cast<work_t>(t + 1) * etp1;
        }
    }
    work_t W[2][kDeviceMDEDim];
    int cur = 0;
    for (int t = 0; t < kDeviceMDEDim; ++t)
        W[cur][t] = E_buf[ai][t];
    for (int jj = 0; jj < bj; ++jj)
    {
        const int nxt = 1 - cur;
        for (int t = 0; t < kDeviceMDEDim; ++t)
            W[nxt][t] = static_cast<work_t>(0);
        const int tmax = ai + jj + 1;
        for (int t = 0; t <= tmax && t < kDeviceMDEDim; ++t)
        {
            const work_t etm1 = (t > 0) ? W[cur][t - 1] : static_cast<work_t>(0);
            const work_t et = W[cur][t];
            const work_t etp1 = (t + 1 < kDeviceMDEDim) ? W[cur][t + 1] : static_cast<work_t>(0);
            W[nxt][t] = inv2g * etm1 + PB * et + static_cast<work_t>(t + 1) * etp1;
        }
        cur = nxt;
    }
    for (int t = 0; t <= ai + bj && t < kDeviceMDEDim; ++t)
        E[t] = W[cur][t];
}

/// Unroll the two possible Hermite raises for an unraised s/p pair.
__device__ __forceinline__ void md_e_l1(int ai, int bj, work_t PA, work_t PB, work_t inv2g, work_t E[3])
{
    const work_t a0 = ai ? PA : 1;
    const work_t a1 = ai ? inv2g : 0;
    E[0] = bj ? PB * a0 + a1 : a0;
    E[1] = bj ? inv2g * a0 + PB * a1 : a1;
    E[2] = bj ? inv2g * a1 : 0;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): a kernel step, its loops are the recurrence
__device__ inline work_t nuclear_prim_device(const int a_ang[3], const int b_ang[3], work_t gamma, const work_t PA[3],
                                             const work_t PB[3], const work_t PC[3], work_t K_AB)
{
    const work_t inv2g = static_cast<work_t>(0.5) / gamma;
    const work_t prefactor = static_cast<work_t>(2) * static_cast<work_t>(ATV::units::pi) / gamma * K_AB;
    const work_t PC2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
    const work_t T = gamma * PC2;
    const int Lx = a_ang[0] + b_ang[0];
    const int Ly = a_ang[1] + b_ang[1];
    const int Lz = a_ang[2] + b_ang[2];
    const int Ltot = Lx + Ly + Lz; // ≤3 with force raise of p

    work_t Fm[kDeviceRNuc];
    ATV::boys_sequence(Ltot, T, Fm);

    work_t E[3][kDeviceMDEDim];
    for (int d = 0; d < 3; ++d)
        md_e_coeffs_device(a_ang[d], b_ang[d], PA[d], PB[d], inv2g, E[d]);

    // R_tab sized for force raise (Ltot≤3 → indices 0..3)
    work_t R_tab[kDeviceRNuc][kDeviceRNuc][kDeviceRNuc][kDeviceRNuc];
    // NOLINTNEXTLINE(modernize-loop-convert): the index loop gives the shorter kernel
    for (int m = 0; m < kDeviceRNuc; ++m)
    {
        for (int t = 0; t < kDeviceRNuc; ++t)
        {
            for (int u = 0; u < kDeviceRNuc; ++u)
            {
                for (int v = 0; v < kDeviceRNuc; ++v)
                    R_tab[m][t][u][v] = static_cast<work_t>(0);
            }
        }
    }

    work_t neg2g = -static_cast<work_t>(2) * gamma;
    auto neg2g_pow = static_cast<work_t>(1);
    for (int m = 0; m <= Ltot; ++m)
    {
        R_tab[m][0][0][0] = neg2g_pow * Fm[m];
        neg2g_pow *= neg2g;
    }
    for (int m = Ltot - 1; m >= 0; --m)
    {
        const int max_tuv = Ltot - m;
        for (int t = 1; t <= Lx && t <= max_tuv; ++t)
        {
            R_tab[m][t][0][0] = PC[0] * R_tab[m + 1][t - 1][0][0];
            if (t >= 2)
                R_tab[m][t][0][0] += static_cast<work_t>(t - 1) * R_tab[m + 1][t - 2][0][0];
        }
        for (int t = 0; t <= Lx && t <= max_tuv; ++t)
        {
            for (int u = 1; u <= Ly && t + u <= max_tuv; ++u)
            {
                R_tab[m][t][u][0] = PC[1] * R_tab[m + 1][t][u - 1][0];
                if (u >= 2)
                    R_tab[m][t][u][0] += static_cast<work_t>(u - 1) * R_tab[m + 1][t][u - 2][0];
            }
        }
        for (int t = 0; t <= Lx && t <= max_tuv; ++t)
        {
            for (int u = 0; u <= Ly && t + u <= max_tuv; ++u)
            {
                for (int v = 1; v <= Lz && t + u + v <= max_tuv; ++v)
                {
                    R_tab[m][t][u][v] = PC[2] * R_tab[m + 1][t][u][v - 1];
                    if (v >= 2)
                        R_tab[m][t][u][v] += static_cast<work_t>(v - 1) * R_tab[m + 1][t][u][v - 2];
                }
            }
        }
    }

    auto V = static_cast<work_t>(0);
    for (int t = 0; t <= Lx; ++t)
    {
        for (int u = 0; u <= Ly; ++u)
        {
            for (int v = 0; v <= Lz; ++v)
                V += E[0][t] * E[1][u] * E[2][v] * R_tab[0][t][u][v];
        }
    }
    return prefactor * V;
}

// A Gaussian product depends only on one side of the quartet.
struct SpProduct
{
    work_t gamma, inv2g, decay, attenuation;
    work_t center[3], left[3], right[3];
};

__device__ __forceinline__ SpProduct sp_product(work_t a, const work_t A[3], work_t b, const work_t B[3])
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): every field is set below
    SpProduct pair;
    pair.gamma = a + b;
    pair.inv2g = static_cast<work_t>(0.5) / pair.gamma;
    const work_t mu = a * b / pair.gamma;
    const work_t r2 = dist2_device(A[0], A[1], A[2], B[0], B[1], B[2]);
    pair.decay = mu * r2;
    pair.attenuation = exp(-pair.decay);
    for (int d = 0; d < 3; ++d)
    {
        pair.center[d] = (a * A[d] + b * B[d]) / pair.gamma;
        pair.left[d] = pair.center[d] - A[d];
        pair.right[d] = pair.center[d] - B[d];
    }
    return pair;
}

template <bool raised>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): a kernel step, its loops are the recurrence
__device__ inline work_t eri_prim_md_device(const int a_ang[3], const int b_ang[3], const int c_ang[3],
                                            const int d_ang[3], const SpProduct& ab, const SpProduct& cd)
{
    const work_t gamma1 = ab.gamma;
    const work_t gamma2 = cd.gamma;
    const work_t delta = gamma1 + gamma2;
    const work_t rho = gamma1 * gamma2 / delta;
    const work_t inv2g1 = ab.inv2g;
    const work_t inv2g2 = cd.inv2g;
    const work_t* PA = ab.left;
    const work_t* PB = ab.right;
    const work_t* QC = cd.left;
    const work_t* QD = cd.right;
    const work_t K_AB = ab.attenuation;
    const work_t K_CD = cd.attenuation;
    work_t PQ[3];
    work_t PQ2 = 0;
    for (int d = 0; d < 3; ++d)
    {
        PQ[d] = ab.center[d] - cd.center[d];
        PQ2 += PQ[d] * PQ[d];
    }
    const work_t Tval = rho * PQ2;
    const auto pi = static_cast<work_t>(ATV::units::pi);
    // 2 * pi^{5/2} / (g1 g2 sqrt(delta)) * K_AB * K_CD
    const work_t prefactor =
        static_cast<work_t>(2) * pi * pi * sqrt(pi) / (gamma1 * gamma2 * sqrt(delta)) * K_AB * K_CD;

    if (prefactor == static_cast<work_t>(0))
    {
        // This is an exact-zero shortcut, not near-zero screening. In this
        // bounded domain the Ltot<=5 E/R polynomial is finite; outside it,
        // preserve the original arithmetic (including 0*Inf/NaN failures).
        constexpr auto bound = static_cast<work_t>(1e16);
        bool finite_domain = Tval >= static_cast<work_t>(0) && isfinite(Tval) && rho > static_cast<work_t>(0) &&
                             inv2g1 > static_cast<work_t>(0) && inv2g2 > static_cast<work_t>(0) &&
                             fabs(static_cast<work_t>(2) * rho) <= bound && fabs(inv2g1) <= bound &&
                             fabs(inv2g2) <= bound;
        for (int d = 0; d < 3; ++d)
        {
            // Each comparison rejects NaN; fmax could silently discard it.
            finite_domain = finite_domain && fabs(PA[d]) <= bound && fabs(PB[d]) <= bound && fabs(QC[d]) <= bound &&
                            fabs(QD[d]) <= bound && fabs(PQ[d]) <= bound;
        }
        if (finite_domain)
            return static_cast<work_t>(0);
    }

    const int Lx1 = a_ang[0] + b_ang[0];
    const int Ly1 = a_ang[1] + b_ang[1];
    const int Lz1 = a_ang[2] + b_ang[2];
    const int Lx2 = c_ang[0] + d_ang[0];
    const int Ly2 = c_ang[1] + d_ang[1];
    const int Lz2 = c_ang[2] + d_ang[2];
    const int Ltot = Lx1 + Ly1 + Lz1 + Lx2 + Ly2 + Lz2; // ≤5 with force raise

    work_t Fm[kDeviceREri];
    ATV::boys_sequence(Ltot, Tval, Fm);

    constexpr int terms = raised ? kDeviceMDEDim : 3;
    work_t E1[3][terms];
    work_t E2[3][terms];
    for (int d = 0; d < 3; ++d)
    {
        if constexpr (raised)
        {
            md_e_coeffs_device(a_ang[d], b_ang[d], PA[d], PB[d], inv2g1, E1[d]);
            md_e_coeffs_device(c_ang[d], d_ang[d], QC[d], QD[d], inv2g2, E2[d]);
        }
        else
        {
            md_e_l1(a_ang[d], b_ang[d], PA[d], PB[d], inv2g1, E1[d]);
            md_e_l1(c_ang[d], d_ang[d], QC[d], QD[d], inv2g2, E2[d]);
        }
    }

    const int Rx_max = Lx1 + Lx2;
    const int Ry_max = Ly1 + Ly2;
    const int Rz_max = Lz1 + Lz2;

    // Rx+Ry+Rz=Ltot<=5, so the axis-bounded box needs at most 18 cells
    // (2+1)*(2+1)*(1+1). Pack that box within each existing m-parity layer.
    // All m+1 sources were written by the previous layer; padding is unread.
    const int u_stride = Rz_max + 1;
    const int t_stride = (Ry_max + 1) * u_stride;
    work_t R_tab[2][18];
    work_t neg2rho = -static_cast<work_t>(2) * rho;
    auto neg2rho_pow = static_cast<work_t>(1);
    for (int m = 0; m <= Ltot; ++m)
    {
        Fm[m] = neg2rho_pow * Fm[m];
        neg2rho_pow *= neg2rho;
    }
    R_tab[Ltot & 1][0] = Fm[Ltot];
    for (int m = Ltot - 1; m >= 0; --m)
    {
        const int current = m & 1;
        const int previous = (m + 1) & 1;
        const int max_tuv = Ltot - m;
        // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.Assign): boys_sequence writes Fm[0..Ltot]
        R_tab[current][0] = Fm[m];
        for (int t = 1; t <= max_tuv && t <= Rx_max; ++t)
        {
            const int offset = t * t_stride;
            R_tab[current][offset] = PQ[0] * R_tab[previous][offset - t_stride];
            if (t >= 2)
                R_tab[current][offset] += static_cast<work_t>(t - 1) * R_tab[previous][offset - 2 * t_stride];
        }
        for (int t = 0; t <= Rx_max && t <= max_tuv; ++t)
        {
            for (int u = 1; u <= Ry_max && t + u <= max_tuv; ++u)
            {
                const int offset = t * t_stride + u * u_stride;
                R_tab[current][offset] = PQ[1] * R_tab[previous][offset - u_stride];
                if (u >= 2)
                    R_tab[current][offset] += static_cast<work_t>(u - 1) * R_tab[previous][offset - 2 * u_stride];
            }
        }
        for (int t = 0; t <= Rx_max && t <= max_tuv; ++t)
        {
            for (int u = 0; u <= Ry_max && t + u <= max_tuv; ++u)
            {
                for (int v = 1; v <= Rz_max && t + u + v <= max_tuv; ++v)
                {
                    const int offset = t * t_stride + u * u_stride + v;
                    R_tab[current][offset] = PQ[2] * R_tab[previous][offset - 1];
                    if (v >= 2)
                        R_tab[current][offset] += static_cast<work_t>(v - 1) * R_tab[previous][offset - 2];
                }
            }
        }
    }

    auto eri_val = static_cast<work_t>(0);
    for (int t = 0; t <= Lx1; ++t)
    {
        for (int u = 0; u <= Ly1; ++u)
        {
            for (int v = 0; v <= Lz1; ++v)
            {
                // NOLINTNEXTLINE(clang-analyzer-core.UndefinedBinaryOperatorResult): each axis is filled up to its order
                const work_t e1 = E1[0][t] * E1[1][u] * E1[2][v];
                if (e1 == static_cast<work_t>(0))
                    continue;
                for (int tau = 0; tau <= Lx2; ++tau)
                {
                    for (int nu = 0; nu <= Ly2; ++nu)
                    {
                        for (int phi = 0; phi <= Lz2; ++phi)
                        {
                            // NOLINTNEXTLINE(clang-analyzer-core.UndefinedBinaryOperatorResult): see e1
                            const work_t e2 = E2[0][tau] * E2[1][nu] * E2[2][phi];
                            if (e2 == static_cast<work_t>(0))
                                continue;
                            work_t sign = ((tau + nu + phi) & 1) ? static_cast<work_t>(-1) : static_cast<work_t>(1);
                            // NOLINTNEXTLINE(clang-analyzer-core.UndefinedBinaryOperatorResult): the recurrence fills these cells
                            eri_val += e1 * e2 * sign * R_tab[0][(t + tau) * t_stride + (u + nu) * u_stride + v + phi];
                        }
                    }
                }
            }
        }
    }
    return prefactor * eri_val;
}

/// Primitive ERI (ab|cd) for l≤1 — as CPU eri_prim_md.
__device__ inline work_t eri_prim_md_device(const int a_ang[3], const int b_ang[3], const int c_ang[3],
                                            const int d_ang[3], work_t alpha_a, const work_t A[3], work_t alpha_b,
                                            const work_t B[3], work_t alpha_c, const work_t C[3], work_t alpha_d,
                                            const work_t D[3])
{
    return eri_prim_md_device<true>(a_ang, b_ang, c_ang, d_ang, sp_product(alpha_a, A, alpha_b, B),
                                    sp_product(alpha_c, C, alpha_d, D));
}

// Contract one attractive operator. For an external site we also need
// the basis-center derivatives, before using translation to obtain dV/dC.
enum class Attraction
{
    Value,
    Operator,
    AllCenters
};
template <Attraction mode>
__device__ inline double sp_attraction(const int a_ang[3], const int b_ang[3], const prec_t* alpha_i,
                                       const prec_t* coeff_i, const work_t Ai[3], const prec_t* alpha_j,
                                       const prec_t* coeff_j, const work_t Bj[3], int n_prim, const double* Cpos,
                                       double charge, double* dC = nullptr, double* centerA = nullptr,
                                       double* centerB = nullptr)
{
    double value = 0;
    if (charge == 0)
        return value;
    for (int p = 0; p < n_prim; ++p)
    {
        auto ap = static_cast<work_t>(alpha_i[p]);
        auto cp = static_cast<work_t>(coeff_i[p]);
        for (int q = 0; q < n_prim; ++q)
        {
            auto aq = static_cast<work_t>(alpha_j[q]);
            auto cq = static_cast<work_t>(coeff_j[q]);
            work_t cpq = cp * cq;
            work_t gamma = ap + aq;
            work_t mu_ab = ap * aq / gamma;
            work_t R2 = dist2_device(Ai[0], Ai[1], Ai[2], Bj[0], Bj[1], Bj[2]);
            work_t K_AB = exp(-mu_ab * R2);
            work_t inv_g = static_cast<work_t>(1) / gamma;
            work_t PA[3];
            work_t PB[3];
            work_t P[3];
            for (int e = 0; e < 3; ++e)
            {
                P[e] = (ap * Ai[e] + aq * Bj[e]) * inv_g;
                PA[e] = P[e] - Ai[e];
                PB[e] = P[e] - Bj[e];
            }
            work_t PC[3] = {P[0] - Cpos[0], P[1] - Cpos[1], P[2] - Cpos[2]};
            if constexpr (mode == Attraction::Value)
            {
                value -= charge * cpq * nuclear_prim_device(a_ang, b_ang, gamma, PA, PB, PC, K_AB);
            }
            else
            {
                // d(np)/dA and d(np)/dB (np = nuclear_prim, no −Z)
                work_t dA[3];
                work_t dB[3];
                for (int d = 0; d < 3; ++d)
                {
                    int aa[3] = {a_ang[0], a_ang[1], a_ang[2]};
                    aa[d] += 1;
                    work_t va = static_cast<work_t>(2) * ap * nuclear_prim_device(aa, b_ang, gamma, PA, PB, PC, K_AB);
                    if (a_ang[d] > 0)
                    {
                        int aa_m[3] = {a_ang[0], a_ang[1], a_ang[2]};
                        aa_m[d] -= 1;
                        va -= static_cast<work_t>(a_ang[d]) * nuclear_prim_device(aa_m, b_ang, gamma, PA, PB, PC, K_AB);
                    }
                    dA[d] = va;

                    int bb[3] = {b_ang[0], b_ang[1], b_ang[2]};
                    bb[d] += 1;
                    work_t vb = static_cast<work_t>(2) * aq * nuclear_prim_device(a_ang, bb, gamma, PA, PB, PC, K_AB);
                    if (b_ang[d] > 0)
                    {
                        int bb_m[3] = {b_ang[0], b_ang[1], b_ang[2]};
                        bb_m[d] -= 1;
                        vb -= static_cast<work_t>(b_ang[d]) * nuclear_prim_device(a_ang, bb_m, gamma, PA, PB, PC, K_AB);
                    }
                    dB[d] = vb;
                }
                for (int d = 0; d < 3; ++d)
                {
                    dC[d] += cpq * charge * (dA[d] + dB[d]);
                    if constexpr (mode == Attraction::AllCenters)
                    {
                        centerA[d] -= cpq * charge * dA[d];
                        centerB[d] -= cpq * charge * dB[d];
                    }
                }
            }
        }
    }
    return value;
}

// Force accumulation uses double atomics (sm_60+; GH200 sm_90). Gradients
// land in Ha/Bohr; a final scale kernel converts to −eV/Å.
__device__ __forceinline__ void atomic_add_grad3(real_t* __restrict__ fx, real_t* __restrict__ fy,
                                                 real_t* __restrict__ fz, int atom, work_t gx, work_t gy, work_t gz)
{
    if (atom < 0)
        return;
    atomicAdd(&fx[atom], static_cast<real_t>(gx));
    atomicAdd(&fy[atom], static_cast<real_t>(gy));
    atomicAdd(&fz[atom], static_cast<real_t>(gz));
}

} // namespace ATV::cuda::scf::internal
