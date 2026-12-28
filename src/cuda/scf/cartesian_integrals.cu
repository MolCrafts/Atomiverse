/// @file cuda/scf/cartesian_integrals.cu
/// @brief GPU integrals of Cartesian shells up to l = 3 with ragged
///        contractions.

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/cartesian_integrals.cuh"
#include "internal/gto_primitives.cuh"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace ATV::cuda::scf
{
using namespace internal; // gto_primitives.cuh

namespace
{
// ── Cartesian l ≤ 3, ragged n_prim (hf-cuda-lgt1) ────────────────────
//
// J − ½K over Cartesian integrals. One McMurchie–Davidson quartet
// (`native::eri_prim`). Every angular order reuses the shared stable Boys
// sequence: upward recurrence alone is unstable at small arguments even for s/p
// quartets. No second primitive loop and no host ERI fill.

constexpr int kL3E = 7;        // E coeff, ai+bj ≤ 6
constexpr int kL3I = 5;        // E recurrence rows, ai ≤ 4
constexpr int kNuclearDim = 9; // g-g probes need orders 0..8
constexpr int kFDim = 13;      // ERI Hermite index, Ltot ≤ 12
constexpr int kFOut = 10000;   // (ff|ff) = 10^4

template <int Dim>
__device__ void md_e_l3(int ai, int bj, work_t PA, work_t PB, work_t inv2g, work_t (&E)[Dim])
{
    for (int t = 0; t < Dim; ++t)
        E[t] = static_cast<work_t>(0);
    work_t E_buf[kL3I][Dim];
    // NOLINTNEXTLINE(modernize-loop-convert): the index loop gives the shorter kernel
    for (int i = 0; i < kL3I; ++i)
    {
        for (int t = 0; t < Dim; ++t)
            E_buf[i][t] = static_cast<work_t>(0);
    }
    E_buf[0][0] = static_cast<work_t>(1);
    for (int i = 0; i < ai; ++i)
    {
        const int tmax = i + 1;
        for (int t = 0; t <= tmax && t < Dim; ++t)
        {
            const work_t etm1 = (t > 0) ? E_buf[i][t - 1] : static_cast<work_t>(0);
            const work_t et = E_buf[i][t];
            const work_t etp1 = (t + 1 < Dim) ? E_buf[i][t + 1] : static_cast<work_t>(0);
            E_buf[i + 1][t] = inv2g * etm1 + PA * et + static_cast<work_t>(t + 1) * etp1;
        }
    }
    work_t W[2][Dim];
    int cur = 0;
    for (int t = 0; t < Dim; ++t)
        W[cur][t] = (ai < kL3I) ? E_buf[ai][t] : static_cast<work_t>(0);
    for (int jj = 0; jj < bj; ++jj)
    {
        const int nxt = 1 - cur;
        for (int t = 0; t < Dim; ++t)
            W[nxt][t] = static_cast<work_t>(0);
        const int tmax = ai + jj + 1;
        for (int t = 0; t <= tmax && t < Dim; ++t)
        {
            const work_t etm1 = (t > 0) ? W[cur][t - 1] : static_cast<work_t>(0);
            const work_t et = W[cur][t];
            const work_t etp1 = (t + 1 < Dim) ? W[cur][t + 1] : static_cast<work_t>(0);
            W[nxt][t] = inv2g * etm1 + PB * et + static_cast<work_t>(t + 1) * etp1;
        }
        cur = nxt;
    }
    for (int t = 0; t <= ai + bj && t < Dim; ++t)
        E[t] = W[cur][t];
}

__device__ work_t nuclear_prim_l3_device(const int a_ang[3], const int b_ang[3], work_t gamma, const work_t PA[3],
                                         const work_t PB[3], const work_t PC[3], work_t K_AB)
{
    const work_t inv2g = static_cast<work_t>(0.5) / gamma;
    const work_t prefactor = static_cast<work_t>(2) * static_cast<work_t>(ATV::units::pi) / gamma * K_AB;
    const work_t PC2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
    const work_t T = gamma * PC2;
    const int Lx = a_ang[0] + b_ang[0];
    const int Ly = a_ang[1] + b_ang[1];
    const int Lz = a_ang[2] + b_ang[2];
    const int mmax = Lx + Ly + Lz;
    work_t Fm[kNuclearDim];
    if (T < static_cast<work_t>(1e-14))
    {
        for (int m = 0; m <= mmax; ++m)
            Fm[m] = static_cast<work_t>(1) / static_cast<work_t>(2 * m + 1);
    }
    else
    {
        ATV::boys_sequence(mmax, T, Fm);
    }
    work_t E[3][kNuclearDim];
    for (int d = 0; d < 3; ++d)
        md_e_l3(a_ang[d], b_ang[d], PA[d], PB[d], inv2g, E[d]);
    // Each order reads only the previous layer. The loops write every
    // reachable (t,u,v) before use, including the origin at each order.
    work_t layers[2][kNuclearDim][kNuclearDim][kNuclearDim];
    const work_t neg2g = -static_cast<work_t>(2) * gamma;
    auto neg2g_pow = static_cast<work_t>(1);
    for (int m = 0; m <= mmax; ++m)
    {
        Fm[m] *= neg2g_pow;
        neg2g_pow *= neg2g;
    }
    for (int m = mmax; m >= 0; --m)
    {
        auto& current = layers[m & 1];
        const auto& previous = layers[(m + 1) & 1];
        current[0][0][0] = Fm[m];
        const int max_tuv = mmax - m;
        for (int t = 1; t <= Lx && t <= max_tuv; ++t)
        {
            current[t][0][0] = PC[0] * previous[t - 1][0][0];
            if (t >= 2)
                current[t][0][0] += static_cast<work_t>(t - 1) * previous[t - 2][0][0];
        }
        for (int t = 0; t <= Lx && t <= max_tuv; ++t)
        {
            for (int u = 1; u <= Ly && t + u <= max_tuv; ++u)
            {
                current[t][u][0] = PC[1] * previous[t][u - 1][0];
                if (u >= 2)
                    current[t][u][0] += static_cast<work_t>(u - 1) * previous[t][u - 2][0];
            }
        }
        for (int t = 0; t <= Lx && t <= max_tuv; ++t)
        {
            for (int u = 0; u <= Ly && t + u <= max_tuv; ++u)
            {
                for (int v = 1; v <= Lz && t + u + v <= max_tuv; ++v)
                {
                    current[t][u][v] = PC[2] * previous[t][u][v - 1];
                    if (v >= 2)
                        current[t][u][v] += static_cast<work_t>(v - 1) * previous[t][u][v - 2];
                }
            }
        }
    }
    auto Vn = static_cast<work_t>(0);
    for (int t = 0; t <= Lx; ++t)
    {
        for (int u = 0; u <= Ly; ++u)
        {
            for (int v = 0; v <= Lz; ++v)
            {
                // NOLINTNEXTLINE(clang-analyzer-core.UndefinedBinaryOperatorResult): the recurrence fills these cells
                Vn += E[0][t] * E[1][u] * E[2][v] * layers[0][t][u][v];
            }
        }
    }
    return prefactor * Vn;
}

template <bool FShell>
__global__ void compute_1e_lgt1_kernel(prec_t* S, prec_t* T, prec_t* V, const prec_t* prim_alpha,
                                       const prec_t* prim_coeff, const int* shell_nprim, const int* shell_prim_off,
                                       const prec_t* shell_centers, const int* shell_L, const int* ao_shell,
                                       const int* ao_cart, const int* atom_Z, const prec_t* atom_pos, int n_ao,
                                       int natm)
{
    const int n_pairs = n_ao * (n_ao + 1) / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int pair = idx; pair < n_pairs; pair += blockDim.x * gridDim.x)
    {
        int mu = static_cast<int>((-1.0 + sqrt(1.0 + 8.0 * pair)) * 0.5);
        int nu = pair - mu * (mu + 1) / 2;
        if (nu > mu)
        {
            ++mu;
            nu = pair - mu * (mu + 1) / 2;
        }
        const int si = ao_shell[mu];
        const int sj = ao_shell[nu];
        int a_ang[3];
        int b_ang[3];
        cart_ang_device(shell_L[si], ao_cart[mu], a_ang);
        cart_ang_device(shell_L[sj], ao_cart[nu], b_ang);
        work_t A[3] = {static_cast<work_t>(shell_centers[si * 3 + 0]), static_cast<work_t>(shell_centers[si * 3 + 1]),
                       static_cast<work_t>(shell_centers[si * 3 + 2])};
        work_t B[3] = {static_cast<work_t>(shell_centers[sj * 3 + 0]), static_cast<work_t>(shell_centers[sj * 3 + 1]),
                       static_cast<work_t>(shell_centers[sj * 3 + 2])};
        const int off_i = shell_prim_off[si];
        const int off_j = shell_prim_off[sj];
        const int npi = shell_nprim[si];
        const int npj = shell_nprim[sj];
        work_t acc_S = 0;
        work_t acc_T = 0;
        work_t acc_V = 0;
        for (int p = 0; p < npi; ++p)
        {
            auto alpha_p = static_cast<work_t>(prim_alpha[off_i + p]);
            auto c_p = static_cast<work_t>(prim_coeff[off_i + p]);
            for (int q = 0; q < npj; ++q)
            {
                auto alpha_q = static_cast<work_t>(prim_alpha[off_j + q]);
                auto c_q = static_cast<work_t>(prim_coeff[off_j + q]);
                work_t c_pq = c_p * c_q;
                acc_S += c_pq * overlap_prim_3d_device(a_ang, b_ang, alpha_p, A, alpha_q, B);
                acc_T += c_pq * kinetic_prim_3d_device(a_ang, b_ang, alpha_p, A, alpha_q, B);
                const work_t gamma = alpha_p + alpha_q;
                const work_t mu_ab = alpha_p * alpha_q / gamma;
                work_t R2 = dist2_device(A[0], A[1], A[2], B[0], B[1], B[2]);
                work_t K_AB = exp(-mu_ab * R2);
                work_t inv_g = static_cast<work_t>(1) / gamma;
                work_t PA[3];
                work_t PB[3];
                work_t P[3];
                for (int d = 0; d < 3; ++d)
                {
                    P[d] = (alpha_p * A[d] + alpha_q * B[d]) * inv_g;
                    PA[d] = P[d] - A[d];
                    PB[d] = P[d] - B[d];
                }
                for (int a = 0; a < natm; ++a)
                {
                    work_t Cpos[3] = {static_cast<work_t>(atom_pos[a * 3 + 0]),
                                      static_cast<work_t>(atom_pos[a * 3 + 1]),
                                      static_cast<work_t>(atom_pos[a * 3 + 2])};
                    work_t PC[3] = {P[0] - Cpos[0], P[1] - Cpos[1], P[2] - Cpos[2]};
                    if constexpr (FShell)
                    {
                        acc_V += c_pq * static_cast<work_t>(-atom_Z[a]) *
                                 nuclear_prim_l3_device(a_ang, b_ang, gamma, PA, PB, PC, K_AB);
                    }
                    else
                    {
                        acc_V += c_pq * static_cast<work_t>(-atom_Z[a]) *
                                 nuclear_prim_device(a_ang, b_ang, gamma, PA, PB, PC, K_AB);
                    }
                }
            }
        }
        const int ij = mu + nu * n_ao;
        const int ji = nu + mu * n_ao;
        S[ij] = acc_S;
        T[ij] = acc_T;
        V[ij] = acc_V;
        if (mu != nu)
        {
            S[ji] = acc_S;
            T[ji] = acc_T;
            V[ji] = acc_V;
        }
    }
}

constexpr int kL2Dim = 9;    // Hermite index 0..8 (shell Ltot ≤ 8)
constexpr int kL2Out = 1296; // (dd|dd) = 6^4

__device__ __forceinline__ int hermite_at(int dim, int m, int t, int u, int v)
{
    return ((m * dim + t) * dim + u) * dim + v;
}

// One Hermite R recurrence; all angular orders use the stable Boys batch.
template <int Dim>
__device__ void build_hermite_R(work_t* R, int Ltot, work_t rho, work_t Tval, const work_t PQ[3])
{
    constexpr int n4 = Dim * Dim * Dim * Dim;
    for (int i = 0; i < n4; ++i)
        R[i] = static_cast<work_t>(0);
    const int mmax = Ltot < Dim ? Ltot : Dim - 1;
    work_t Fm[Dim];
    ATV::boys_sequence(mmax, Tval, Fm);
    const work_t neg2 = -static_cast<work_t>(2) * rho;
    auto powv = static_cast<work_t>(1);
    for (int m = 0; m <= mmax; ++m)
    {
        R[hermite_at(Dim, m, 0, 0, 0)] = powv * Fm[m];
        powv *= neg2;
    }
    for (int m = mmax - 1; m >= 0; --m)
    {
        const int max_tuv = mmax - m;
        for (int t = 1; t <= max_tuv && t < Dim; ++t)
        {
            work_t val = PQ[0] * R[hermite_at(Dim, m + 1, t - 1, 0, 0)];
            if (t >= 2)
                val += static_cast<work_t>(t - 1) * R[hermite_at(Dim, m + 1, t - 2, 0, 0)];
            R[hermite_at(Dim, m, t, 0, 0)] = val;
        }
        for (int t = 0; t <= max_tuv && t < Dim; ++t)
        {
            for (int u = 1; u + t <= max_tuv && u < Dim; ++u)
            {
                work_t val = PQ[1] * R[hermite_at(Dim, m + 1, t, u - 1, 0)];
                if (u >= 2)
                    val += static_cast<work_t>(u - 1) * R[hermite_at(Dim, m + 1, t, u - 2, 0)];
                R[hermite_at(Dim, m, t, u, 0)] = val;
            }
        }
        for (int t = 0; t <= max_tuv && t < Dim; ++t)
        {
            for (int u = 0; u + t <= max_tuv && u < Dim; ++u)
            {
                for (int v = 1; v + t + u <= max_tuv && v < Dim; ++v)
                {
                    work_t val = PQ[2] * R[hermite_at(Dim, m + 1, t, u, v - 1)];
                    if (v >= 2)
                        val += static_cast<work_t>(v - 1) * R[hermite_at(Dim, m + 1, t, u, v - 2)];
                    R[hermite_at(Dim, m, t, u, v)] = val;
                }
            }
        }
    }
}

template <bool L3, int Dim>
__device__ work_t contract_md(const work_t* R, const int a_ang[3], const int b_ang[3], const int c_ang[3],
                              const int d_ang[3], const work_t PA[3], const work_t PB[3], const work_t QC[3],
                              const work_t QD[3], work_t inv2g1, work_t inv2g2, work_t prefactor)
{
    constexpr int EDim = L3 ? kL3E : kDeviceMDEDim;
    const int Lx1 = a_ang[0] + b_ang[0];
    const int Ly1 = a_ang[1] + b_ang[1];
    const int Lz1 = a_ang[2] + b_ang[2];
    const int Lx2 = c_ang[0] + d_ang[0];
    const int Ly2 = c_ang[1] + d_ang[1];
    const int Lz2 = c_ang[2] + d_ang[2];
    work_t E1[3][EDim];
    work_t E2[3][EDim];
    for (int d = 0; d < 3; ++d)
    {
        if constexpr (L3)
        {
            md_e_l3(a_ang[d], b_ang[d], PA[d], PB[d], inv2g1, E1[d]);
            md_e_l3(c_ang[d], d_ang[d], QC[d], QD[d], inv2g2, E2[d]);
        }
        else
        {
            md_e_coeffs_device(a_ang[d], b_ang[d], PA[d], PB[d], inv2g1, E1[d]);
            md_e_coeffs_device(c_ang[d], d_ang[d], QC[d], QD[d], inv2g2, E2[d]);
        }
    }
    auto eri_val = static_cast<work_t>(0);
    for (int t = 0; t <= Lx1; ++t)
    {
        for (int u = 0; u <= Ly1; ++u)
        {
            for (int v = 0; v <= Lz1; ++v)
            {
                const work_t e1 = E1[0][t] * E1[1][u] * E1[2][v];
                if (e1 == static_cast<work_t>(0))
                    continue;
                for (int tau = 0; tau <= Lx2; ++tau)
                {
                    for (int nu = 0; nu <= Ly2; ++nu)
                    {
                        for (int phi = 0; phi <= Lz2; ++phi)
                        {
                            const work_t e2 = E2[0][tau] * E2[1][nu] * E2[2][phi];
                            if (e2 == static_cast<work_t>(0))
                                continue;
                            const work_t sign =
                                ((tau + nu + phi) & 1) ? static_cast<work_t>(-1) : static_cast<work_t>(1);
                            eri_val += e1 * e2 * sign * R[hermite_at(Dim, 0, t + tau, u + nu, v + phi)];
                        }
                    }
                }
            }
        }
    }
    return prefactor * eri_val;
}

__device__ int ncart_of_device(int L) { return (L + 1) * (L + 2) / 2; }

// Hoisted shell quartet. FShell=false: l ≤ 2, caller R is kL2Dim^4 and acc
// holds (dd|dd). FShell=true: caller R/acc are the f-shell scratch
// (kFDim^4 + kFOut). Contraction coefficients are already in `prim_coeff`.
template <bool FShell>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over a quartet of shells
__device__ void eri_quartet_md(prec_t* ERI, const prec_t* prim_alpha, const prec_t* prim_coeff, const int* shell_nprim,
                               const int* shell_prim_off, const prec_t* shell_centers, int sa, int sb, int sc, int sd,
                               int La, int Lb, int Lc, int Ld, int ao_a, int ao_b, int ao_c, int ao_d, int n_ao,
                               work_t* R, work_t* acc)
{
    const int na = ncart_of_device(La);
    const int nb = ncart_of_device(Lb);
    const int nc = ncart_of_device(Lc);
    const int nd = ncart_of_device(Ld);
    const int n_out = na * nb * nc * nd;
    for (int i = 0; i < n_out; ++i)
        acc[i] = static_cast<work_t>(0);
    work_t A[3] = {static_cast<work_t>(shell_centers[sa * 3 + 0]), static_cast<work_t>(shell_centers[sa * 3 + 1]),
                   static_cast<work_t>(shell_centers[sa * 3 + 2])};
    work_t B[3] = {static_cast<work_t>(shell_centers[sb * 3 + 0]), static_cast<work_t>(shell_centers[sb * 3 + 1]),
                   static_cast<work_t>(shell_centers[sb * 3 + 2])};
    work_t C[3] = {static_cast<work_t>(shell_centers[sc * 3 + 0]), static_cast<work_t>(shell_centers[sc * 3 + 1]),
                   static_cast<work_t>(shell_centers[sc * 3 + 2])};
    work_t D[3] = {static_cast<work_t>(shell_centers[sd * 3 + 0]), static_cast<work_t>(shell_centers[sd * 3 + 1]),
                   static_cast<work_t>(shell_centers[sd * 3 + 2])};
    const int Ltot = La + Lb + Lc + Ld;
    const int oA = shell_prim_off[sa];
    const int oB = shell_prim_off[sb];
    const int oC = shell_prim_off[sc];
    const int oD = shell_prim_off[sd];
    for (int p = 0; p < shell_nprim[sa]; ++p)
    {
        const auto ap = static_cast<work_t>(prim_alpha[oA + p]);
        const auto cp = static_cast<work_t>(prim_coeff[oA + p]);
        for (int q = 0; q < shell_nprim[sb]; ++q)
        {
            const auto aq = static_cast<work_t>(prim_alpha[oB + q]);
            const auto cq = static_cast<work_t>(prim_coeff[oB + q]);
            for (int r = 0; r < shell_nprim[sc]; ++r)
            {
                const auto ar = static_cast<work_t>(prim_alpha[oC + r]);
                const auto cr = static_cast<work_t>(prim_coeff[oC + r]);
                for (int s = 0; s < shell_nprim[sd]; ++s)
                {
                    const auto as = static_cast<work_t>(prim_alpha[oD + s]);
                    const auto cs = static_cast<work_t>(prim_coeff[oD + s]);
                    const work_t gamma1 = ap + aq;
                    const work_t gamma2 = ar + as;
                    const work_t delta = gamma1 + gamma2;
                    const work_t mu1 = ap * aq / gamma1;
                    const work_t mu2 = ar * as / gamma2;
                    const work_t rho = gamma1 * gamma2 / delta;
                    const work_t inv2g1 = static_cast<work_t>(0.5) / gamma1;
                    const work_t inv2g2 = static_cast<work_t>(0.5) / gamma2;
                    work_t P[3];
                    work_t Q[3];
                    work_t PA[3];
                    work_t PB[3];
                    work_t QC[3];
                    work_t QD[3];
                    work_t PQ[3];
                    work_t R2_AB = 0;
                    work_t R2_CD = 0;
                    work_t PQ2 = 0;
                    for (int d = 0; d < 3; ++d)
                    {
                        P[d] = (ap * A[d] + aq * B[d]) / gamma1;
                        Q[d] = (ar * C[d] + as * D[d]) / gamma2;
                        PA[d] = P[d] - A[d];
                        PB[d] = P[d] - B[d];
                        QC[d] = Q[d] - C[d];
                        QD[d] = Q[d] - D[d];
                        PQ[d] = P[d] - Q[d];
                        const work_t dAB = A[d] - B[d];
                        const work_t dCD = C[d] - D[d];
                        R2_AB += dAB * dAB;
                        R2_CD += dCD * dCD;
                        PQ2 += PQ[d] * PQ[d];
                    }
                    const work_t K_AB = exp(-mu1 * R2_AB);
                    const work_t K_CD = exp(-mu2 * R2_CD);
                    const work_t Tval = rho * PQ2;
                    const auto pi = static_cast<work_t>(ATV::units::pi);
                    const work_t prefactor = static_cast<work_t>(2) * pi * pi * sqrt(pi) /
                                             (gamma1 * gamma2 * sqrt(delta)) * K_AB * K_CD * cp * cq * cr * cs;
                    if constexpr (FShell)
                    {
                        build_hermite_R<kFDim>(R, Ltot, rho, Tval, PQ);
                    }
                    else
                    {
                        build_hermite_R<kL2Dim>(R, Ltot, rho, Tval, PQ);
                    }
                    int cout = 0;
                    for (int ia = 0; ia < na; ++ia)
                    {
                        int a_ang[3] = {0, 0, 0};
                        cart_ang_device(La, ia, a_ang);
                        for (int ib = 0; ib < nb; ++ib)
                        {
                            int b_ang[3] = {0, 0, 0};
                            cart_ang_device(Lb, ib, b_ang);
                            for (int ic = 0; ic < nc; ++ic)
                            {
                                int c_ang[3] = {0, 0, 0};
                                cart_ang_device(Lc, ic, c_ang);
                                for (int id = 0; id < nd; ++id)
                                {
                                    int d_ang[3] = {0, 0, 0};
                                    cart_ang_device(Ld, id, d_ang);
                                    if constexpr (FShell)
                                    {
                                        acc[cout] += contract_md<true, kFDim>(R, a_ang, b_ang, c_ang, d_ang, PA, PB, QC,
                                                                              QD, inv2g1, inv2g2, prefactor);
                                    }
                                    else
                                    {
                                        // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.Assign): the first n_out entries start at zero
                                        acc[cout] += contract_md<false, kL2Dim>(R, a_ang, b_ang, c_ang, d_ang, PA, PB,
                                                                                QC, QD, inv2g1, inv2g2, prefactor);
                                    }
                                    ++cout;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    const int n2 = n_ao * n_ao;
    const int n3 = n2 * n_ao;
    int cout = 0;
    for (int ia = 0; ia < na; ++ia)
    {
        for (int ib = 0; ib < nb; ++ib)
        {
            for (int ic = 0; ic < nc; ++ic)
            {
                for (int id = 0; id < nd; ++id)
                {
                    const int mu = ao_a + ia;
                    const int nu = ao_b + ib;
                    const int lam = ao_c + ic;
                    const int sig = ao_d + id;
                    // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.Assign): see above
                    ERI[mu + nu * n_ao + lam * n2 + sig * n3] = static_cast<prec_t>(acc[cout]);
                    ++cout;
                }
            }
        }
    }
}

__device__ void decode_shell_quartet(long long q, long long nsh, int& sa, int& sb, int& sc, int& sd)
{
    sd = static_cast<int>(q / (nsh * nsh * nsh));
    long long rem = q % (nsh * nsh * nsh);
    sc = static_cast<int>(rem / (nsh * nsh));
    rem = rem % (nsh * nsh);
    sb = static_cast<int>(rem / nsh);
    sa = static_cast<int>(rem % nsh);
}

__global__ void compute_eri_lgt1_kernel(prec_t* ERI, const prec_t* prim_alpha, const prec_t* prim_coeff,
                                        const int* shell_nprim, const int* shell_prim_off, const prec_t* shell_centers,
                                        const int* shell_L, const int* shell_ao_start, int n_shells, int n_ao)
{
    work_t R[kL2Dim * kL2Dim * kL2Dim * kL2Dim];
    work_t acc[kL2Out];
    const long long nsh = n_shells;
    const long long n4 = nsh * nsh * nsh * nsh;
    const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long q = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; q < n4; q += stride)
    {
        int sa = 0;
        int sb = 0;
        int sc = 0;
        int sd = 0;
        decode_shell_quartet(q, nsh, sa, sb, sc, sd);
        const int La = shell_L[sa];
        const int Lb = shell_L[sb];
        const int Lc = shell_L[sc];
        const int Ld = shell_L[sd];
        if (La > 2 || Lb > 2 || Lc > 2 || Ld > 2)
            continue;
        eri_quartet_md<false>(ERI, prim_alpha, prim_coeff, shell_nprim, shell_prim_off, shell_centers, sa, sb, sc, sd,
                              La, Lb, Lc, Ld, shell_ao_start[sa], shell_ao_start[sb], shell_ao_start[sc],
                              shell_ao_start[sd], n_ao, R, acc);
    }
}

__global__ void compute_eri_f_kernel(prec_t* ERI, const prec_t* prim_alpha, const prec_t* prim_coeff,
                                     const int* shell_nprim, const int* shell_prim_off, const prec_t* shell_centers,
                                     const int* shell_L, const int* shell_ao_start, int n_shells, int n_ao,
                                     work_t* scratch, int n_workers)
{
    const int worker = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (worker >= n_workers)
        return;
    const int rdim = kFDim * kFDim * kFDim * kFDim;
    work_t* R = scratch + static_cast<long long>(worker) * (rdim + kFOut);
    work_t* acc = R + rdim;
    const long long nsh = n_shells;
    const long long n4 = nsh * nsh * nsh * nsh;
    for (long long q = worker; q < n4; q += n_workers)
    {
        int sa = 0;
        int sb = 0;
        int sc = 0;
        int sd = 0;
        decode_shell_quartet(q, nsh, sa, sb, sc, sd);
        const int La = shell_L[sa];
        const int Lb = shell_L[sb];
        const int Lc = shell_L[sc];
        const int Ld = shell_L[sd];
        if (La > 3 || Lb > 3 || Lc > 3 || Ld > 3)
            continue;
        if (La < 3 && Lb < 3 && Lc < 3 && Ld < 3)
            continue;
        eri_quartet_md<true>(ERI, prim_alpha, prim_coeff, shell_nprim, shell_prim_off, shell_centers, sa, sb, sc, sd,
                             La, Lb, Lc, Ld, shell_ao_start[sa], shell_ao_start[sb], shell_ao_start[sc],
                             shell_ao_start[sd], n_ao, R, acc);
    }
}
} // namespace

void launch_1e_integrals_lgt1(double* S, double* T, double* V, const double* prim_alpha, const double* prim_coeff,
                              const int* shell_nprim, const int* shell_prim_off, const double* shell_centers,
                              const int* shell_L, const int* ao_shell, const int* ao_cart, const int* atom_Z,
                              const double* atom_pos, int n_ao, int natm, int max_l, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int n_pairs = n_ao * (n_ao + 1) / 2;
    const int threads = cuda::kDefaultBlock;
    const int blocks = cuda::grid_size(n_pairs, threads);
    if (max_l >= 3)
    {
        compute_1e_lgt1_kernel<true><<<blocks, threads, 0, s>>>(S, T, V, prim_alpha, prim_coeff, shell_nprim,
                                                                shell_prim_off, shell_centers, shell_L, ao_shell,
                                                                ao_cart, atom_Z, atom_pos, n_ao, natm);
    }
    else
    {
        compute_1e_lgt1_kernel<false><<<blocks, threads, 0, s>>>(S, T, V, prim_alpha, prim_coeff, shell_nprim,
                                                                 shell_prim_off, shell_centers, shell_L, ao_shell,
                                                                 ao_cart, atom_Z, atom_pos, n_ao, natm);
    }
}

void launch_eri_lgt1(double* ERI, const double* prim_alpha, const double* prim_coeff, const int* shell_nprim,
                     const int* shell_prim_off, const double* shell_centers, const int* shell_L,
                     const int* shell_ao_start, int n_shells, int n_ao, int max_l, void* stream)
{
    if (n_shells > 256)
    {
        throw std::invalid_argument("launch_eri_lgt1: n_shells=" + std::to_string(n_shells) +
                                    " exceeds 256 (Cartesian l<=3 device ERI)");
    }
    auto* s = static_cast<cudaStream_t>(stream);
    const long long n4 = 1LL * n_shells * n_shells * n_shells * n_shells;
    const int threads = cuda::kDefaultBlock;
    int blocks = static_cast<int>((n4 + threads - 1) / threads);
    blocks = std::min(blocks, 2048);
    blocks = std::max(blocks, 1);
    compute_eri_lgt1_kernel<<<blocks, threads, 0, s>>>(ERI, prim_alpha, prim_coeff, shell_nprim, shell_prim_off,
                                                       shell_centers, shell_L, shell_ao_start, n_shells, n_ao);
    if (max_l >= 3)
    {
        constexpr int kWorkers = 128;
        const int rdim = kFDim * kFDim * kFDim * kFDim;
        work_t* scratch = nullptr;
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&scratch, static_cast<std::size_t>(kWorkers) *
                                                              static_cast<std::size_t>(rdim + kFOut) * sizeof(work_t)));
        compute_eri_f_kernel<<<4, 32, 0, s>>>(ERI, prim_alpha, prim_coeff, shell_nprim, shell_prim_off, shell_centers,
                                              shell_L, shell_ao_start, n_shells, n_ao, scratch, kWorkers);
        cudaStreamSynchronize(s);
        cudaFree(scratch);
    }
}

} // namespace ATV::cuda::scf
