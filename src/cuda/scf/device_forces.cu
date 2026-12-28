/// @file cuda/scf/device_forces.cu
/// @brief GPU nuclear gradients of the s and p Gaussian integrals: the RHF and
///        UHF forces and the energy-weighted densities they contract.

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/device_forces.cuh"
#include "atomiverse/cuda/scf/internal/ts_response.cuh"
#include "internal/gto_primitives.cuh"
#include <algorithm>

namespace ATV::cuda::scf
{
using namespace internal; // gto_primitives.cuh

namespace
{
// ── Wave 5: pure-s RHF forces + W build ───────────────────────────────

/// W_μν = 2 Σ_{i<n_occ} ε_i C_μi C_νi  (col-major C, W).
__global__ void build_W_rhf_kernel(prec_t* __restrict__ W, const prec_t* __restrict__ C, const prec_t* __restrict__ eig,
                                   int n, int n_occ)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int nn = n * n;
    if (idx >= nn)
        return;
    const int mu = idx % n;
    const int nu = idx / n;
    auto acc = static_cast<work_t>(0);
    for (int i = 0; i < n_occ; ++i)
    {
        const auto ci_mu = static_cast<work_t>(C[mu + i * n]);
        const auto ci_nu = static_cast<work_t>(C[nu + i * n]);
        acc += static_cast<work_t>(eig[i]) * ci_mu * ci_nu;
    }
    W[idx] = static_cast<prec_t>(static_cast<work_t>(2) * acc);
}
} // namespace

void launch_build_W_rhf(double* W, const double* C, const double* eig, int n_ao, int n_occ, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int nn = n_ao * n_ao;
    int threads = cuda::kDefaultBlock;
    int blocks = cuda::grid_size(nn, threads);
    build_W_rhf_kernel<<<blocks, threads, 0, s>>>(W, C, eig, n_ao, n_occ);
}

namespace
{
// Contracted pure-s 1e derivatives w.r.t. Gaussian center of shell `which`
// (0 = bra center A, 1 = ket center B), all 3 axes. Uses raising on s → p.
__device__ void pure_s_1e_deriv_center(int which, // 0 = d/dA, 1 = d/dB
                                       const prec_t* alpha_i, const prec_t* coeff_i, const work_t Ai[3],
                                       const prec_t* alpha_j, const prec_t* coeff_j, const work_t Bj[3], int n_prim,
                                       const int* atom_Z, const prec_t* atom_pos, int natm, work_t dS[3], work_t dT[3],
                                       work_t dV[3])
{
    for (int d = 0; d < 3; ++d)
    {
        dS[d] = dT[d] = dV[d] = static_cast<work_t>(0);
    }
    for (int p = 0; p < n_prim; ++p)
    {
        auto ap = static_cast<work_t>(alpha_i[p]);
        auto cp = static_cast<work_t>(coeff_i[p]);
        for (int q = 0; q < n_prim; ++q)
        {
            auto aq = static_cast<work_t>(alpha_j[q]);
            auto cq = static_cast<work_t>(coeff_j[q]);
            work_t cpq = cp * cq;
            const work_t alpha_raise = (which == 0) ? ap : aq;
            for (int d = 0; d < 3; ++d)
            {
                int a_ang[3] = {0, 0, 0};
                int b_ang[3] = {0, 0, 0};
                if (which == 0)
                {
                    a_ang[d] = 1;
                }
                else
                {
                    b_ang[d] = 1;
                }
                // Raising: 2 α * I(raised); pure-s has no lowering.
                work_t Sp = overlap_prim_3d_device(a_ang, b_ang, ap, Ai, aq, Bj);
                work_t Tp = kinetic_prim_3d_device(a_ang, b_ang, ap, Ai, aq, Bj);
                dS[d] += cpq * static_cast<work_t>(2) * alpha_raise * Sp;
                dT[d] += cpq * static_cast<work_t>(2) * alpha_raise * Tp;

                // Nuclear attraction: raise Gaussian center only.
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
                auto Vsum = static_cast<work_t>(0);
                for (int a = 0; a < natm; ++a)
                {
                    work_t Cpos[3] = {static_cast<work_t>(atom_pos[a * 3 + 0]),
                                      static_cast<work_t>(atom_pos[a * 3 + 1]),
                                      static_cast<work_t>(atom_pos[a * 3 + 2])};
                    work_t PC[3] = {P[0] - Cpos[0], P[1] - Cpos[1], P[2] - Cpos[2]};
                    // Raised nuclear primitive (no −Z yet).
                    work_t Vprim = nuclear_prim_device(a_ang, b_ang, gamma, PA, PB, PC, K_AB);
                    Vsum += static_cast<work_t>(-atom_Z[a]) * static_cast<work_t>(2) * alpha_raise * Vprim;
                }
                dV[d] += cpq * Vsum;
            }
        }
    }
}

// Extra nuclear-attraction term: ∂/∂R_C of −Z_C V when the operator center moves.
// For pure-s: dV/dC_d = (2π/γ) K_AB * R^0 with raised Hermite index on axis d
// times −Z_C — use nuclear_prim with a zero ang and differentiate via PC.
// Equivalent form via raising on the operator (Helgaker): for pure-s
//   d/dC_d V_ss = −Z * (2π/γ) K * R_{e_d}^0
// which equals nuclear_prim with one side raised? Use finite formula:
// d/dC_d of F0(γ|P−C|²) chain rule.
__device__ void pure_s_nuclear_operator_deriv(const prec_t* alpha_i, const prec_t* coeff_i, const work_t Ai[3],
                                              const prec_t* alpha_j, const prec_t* coeff_j, const work_t Bj[3],
                                              int n_prim, int C_atom, const prec_t* atom_pos, int Zc, work_t dV_dC[3])
{
    for (int d = 0; d < 3; ++d)
        dV_dC[d] = static_cast<work_t>(0);
    if (Zc == 0)
        return;
    work_t Cpos[3] = {static_cast<work_t>(atom_pos[C_atom * 3 + 0]), static_cast<work_t>(atom_pos[C_atom * 3 + 1]),
                      static_cast<work_t>(atom_pos[C_atom * 3 + 2])};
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
            work_t P[3];
            for (int e = 0; e < 3; ++e)
                P[e] = (ap * Ai[e] + aq * Bj[e]) * inv_g;
            work_t PC[3] = {P[0] - Cpos[0], P[1] - Cpos[1], P[2] - Cpos[2]};
            // V = −Z * nuclear_prim(ss); d/dC of nuclear_prim via MD R-table.
            // For ss: nuclear_prim = (2π/γ) K F0(γ|PC|²)
            // d/dC_d of F0(T), T=γ|PC|²: F0' = −F1, dT/dC_d = −2γ PC_d
            // V_ss = −Z * (2π/γ) K * F0  ⇒ dV/dC_d = −Z*(2π/γ)*K*2γ PC_d F1
            //       = −Z * 4π K * PC_d * F1
            work_t PC2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];
            work_t T = gamma * PC2;
            work_t F1 = ATV::boys_fn(1, T);
            work_t pref = cpq * static_cast<work_t>(-Zc) * static_cast<work_t>(4) *
                          static_cast<work_t>(ATV::units::pi) * K_AB * F1;
            for (int d = 0; d < 3; ++d)
                dV_dC[d] += pref * PC[d];
        }
    }
}

__device__ void pure_s_eri_deriv_center(int which, // 0..3 = A,B,C,D
                                        const prec_t* aA, const prec_t* cA, const work_t A[3], const prec_t* aB,
                                        const prec_t* cB, const work_t B[3], const prec_t* aC, const prec_t* cC,
                                        const work_t C[3], const prec_t* aD, const prec_t* cD, const work_t D[3],
                                        int n_prim, work_t dERI[3])
{
    for (int d = 0; d < 3; ++d)
        dERI[d] = static_cast<work_t>(0);
    for (int p = 0; p < n_prim; ++p)
    {
        auto ap = static_cast<work_t>(aA[p]);
        auto cp = static_cast<work_t>(cA[p]);
        for (int q = 0; q < n_prim; ++q)
        {
            auto aq = static_cast<work_t>(aB[q]);
            auto cq = static_cast<work_t>(cB[q]);
            for (int r = 0; r < n_prim; ++r)
            {
                auto ar = static_cast<work_t>(aC[r]);
                auto cr = static_cast<work_t>(cC[r]);
                for (int s = 0; s < n_prim; ++s)
                {
                    auto as = static_cast<work_t>(aD[s]);
                    auto cs = static_cast<work_t>(cD[s]);
                    work_t c4 = cp * cq * cr * cs;
                    work_t alpha_raise = ap;
                    if (which == 1)
                    {
                        alpha_raise = aq;
                    }
                    else if (which == 2)
                    {
                        alpha_raise = ar;
                    }
                    else if (which == 3)
                    {
                        alpha_raise = as;
                    }
                    for (int d = 0; d < 3; ++d)
                    {
                        int aa[3] = {0, 0, 0};
                        int bb[3] = {0, 0, 0};
                        int cc[3] = {0, 0, 0};
                        int dd[3] = {0, 0, 0};
                        if (which == 0)
                        {
                            aa[d] = 1;
                        }
                        else if (which == 1)
                        {
                            bb[d] = 1;
                        }
                        else if (which == 2)
                        {
                            cc[d] = 1;
                        }
                        else
                        {
                            dd[d] = 1;
                        }
                        work_t ep = eri_prim_md_device(aa, bb, cc, dd, ap, A, aq, B, ar, C, as, D);
                        dERI[d] += c4 * static_cast<work_t>(2) * alpha_raise * ep;
                    }
                }
            }
        }
    }
}

// Ha/Bohr → eV/Å: F_eV/Å = F_Ha/Bohr * kHartreeInEv * kAngstromInBohr
// (kAngstromInBohr = Bohr per Å ≈ 1.8897; scale ≈ 51.42 — same as
// units::kHartreePerBohrInEvPerAngstrom / GradientResult::FromHartreeBohr).
__device__ __forceinline__ work_t ha_bohr_to_ev_ang(work_t g_ha_bohr)
{
    return g_ha_bohr * static_cast<work_t>(ATV::units::kHartreePerBohrInEvPerAngstrom);
}

__global__ void zero_forces_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz, int natm)
{
    const int A = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (A < natm)
    {
        fx[A] = static_cast<real_t>(0);
        fy[A] = static_cast<real_t>(0);
        fz[A] = static_cast<real_t>(0);
    }
}

/// Nuclear repulsion ∂V_nuc/∂R [Ha/Bohr] — one thread per ordered pair (A,B).
__global__ void rhf_forces_nuc_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz,
                                      const int* __restrict__ atom_Z, const prec_t* __restrict__ atom_pos, int natm)
{
    const int npair = natm * (natm - 1) / 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= npair)
        return;
    // Decode upper triangle: A < B
    int A = 0;
    int B = 1;
    int rem = tid;
    for (int a = 0; a < natm; ++a)
    {
        const int nright = natm - a - 1;
        if (rem < nright)
        {
            A = a;
            B = a + 1 + rem;
            break;
        }
        rem -= nright;
    }
    work_t Ra[3] = {static_cast<work_t>(atom_pos[A * 3 + 0]), static_cast<work_t>(atom_pos[A * 3 + 1]),
                    static_cast<work_t>(atom_pos[A * 3 + 2])};
    work_t Rb[3] = {static_cast<work_t>(atom_pos[B * 3 + 0]), static_cast<work_t>(atom_pos[B * 3 + 1]),
                    static_cast<work_t>(atom_pos[B * 3 + 2])};
    work_t d[3] = {Ra[0] - Rb[0], Ra[1] - Rb[1], Ra[2] - Rb[2]};
    work_t r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (r2 < static_cast<work_t>(1e-30))
        return;
    work_t r = sqrt(r2);
    work_t pref = static_cast<work_t>(atom_Z[A] * atom_Z[B]) / (r2 * r);
    // ∂(ZaZb/R)/∂R_A = −ZaZb (R_A−R_B)/R³ ; ∂/∂R_B = −∂/∂R_A
    work_t gA[3] = {-pref * d[0], -pref * d[1], -pref * d[2]};
    atomic_add_grad3(fx, fy, fz, A, gA[0], gA[1], gA[2]);
    atomic_add_grad3(fx, fy, fz, B, -gA[0], -gA[1], -gA[2]);
}

/// One-electron + Pulay + nuclear-operator deriv — one thread per (μ,ν).
__global__ void rhf_forces_1e_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz,
                                     const prec_t* __restrict__ P, const prec_t* __restrict__ W,
                                     const prec_t* __restrict__ shell_alpha, const prec_t* __restrict__ shell_coeff,
                                     const prec_t* __restrict__ shell_centers, const int* __restrict__ shell_atom,
                                     const int* __restrict__ atom_Z, const prec_t* __restrict__ atom_pos, int n,
                                     int n_prim, int natm)
{
    const int nn = n * n;
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= nn)
        return;
    const int mu = idx % n;
    const int nu = idx / n;
    const auto Pmn = static_cast<work_t>(P[mu + nu * n]);
    const auto Wmn = static_cast<work_t>(W[mu + nu * n]);
    work_t Ai[3] = {static_cast<work_t>(shell_centers[mu * 3 + 0]), static_cast<work_t>(shell_centers[mu * 3 + 1]),
                    static_cast<work_t>(shell_centers[mu * 3 + 2])};
    work_t Bj[3] = {static_cast<work_t>(shell_centers[nu * 3 + 0]), static_cast<work_t>(shell_centers[nu * 3 + 1]),
                    static_cast<work_t>(shell_centers[nu * 3 + 2])};
    const prec_t* a_i = shell_alpha + mu * n_prim;
    const prec_t* c_i = shell_coeff + mu * n_prim;
    const prec_t* a_j = shell_alpha + nu * n_prim;
    const prec_t* c_j = shell_coeff + nu * n_prim;
    const int Amu = shell_atom[mu];
    const int Anu = shell_atom[nu];

    {
        work_t dS[3];
        work_t dT[3];
        work_t dV[3];
        pure_s_1e_deriv_center(0, a_i, c_i, Ai, a_j, c_j, Bj, n_prim, atom_Z, atom_pos, natm, dS, dT, dV);
        work_t gx = Pmn * (dT[0] + dV[0]) - Wmn * dS[0];
        work_t gy = Pmn * (dT[1] + dV[1]) - Wmn * dS[1];
        work_t gz = Pmn * (dT[2] + dV[2]) - Wmn * dS[2];
        atomic_add_grad3(fx, fy, fz, Amu, gx, gy, gz);
    }
    {
        work_t dS[3];
        work_t dT[3];
        work_t dV[3];
        pure_s_1e_deriv_center(1, a_i, c_i, Ai, a_j, c_j, Bj, n_prim, atom_Z, atom_pos, natm, dS, dT, dV);
        work_t gx = Pmn * (dT[0] + dV[0]) - Wmn * dS[0];
        work_t gy = Pmn * (dT[1] + dV[1]) - Wmn * dS[1];
        work_t gz = Pmn * (dT[2] + dV[2]) - Wmn * dS[2];
        atomic_add_grad3(fx, fy, fz, Anu, gx, gy, gz);
    }
    // Nuclear operator ∂/∂R_C for every atom C (cheap pure-s form).
    for (int C = 0; C < natm; ++C)
    {
        work_t dVc[3];
        pure_s_nuclear_operator_deriv(a_i, c_i, Ai, a_j, c_j, Bj, n_prim, C, atom_pos, atom_Z[C], dVc);
        atomic_add_grad3(fx, fy, fz, C, Pmn * dVc[0], Pmn * dVc[1], Pmn * dVc[2]);
    }
}

/// Two-electron RHF gradient — one thread per ordered quartet (i,j,k,l).
__global__ void rhf_forces_2e_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz,
                                     const prec_t* __restrict__ P, const prec_t* __restrict__ shell_alpha,
                                     const prec_t* __restrict__ shell_coeff, const prec_t* __restrict__ shell_centers,
                                     const int* __restrict__ shell_atom, int n, int n_prim)
{
    const int n2 = n * n;
    const int n3 = n2 * n;
    const int n4 = n3 * n;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int t = tid; t < n4; t += stride)
    {
        const int i = t % n;
        const int j = (t / n) % n;
        const int k = (t / n2) % n;
        const int l = t / n3;
        const auto Pij = static_cast<work_t>(P[i + j * n]);
        const auto Pkl = static_cast<work_t>(P[k + l * n]);
        const auto Pik = static_cast<work_t>(P[i + k * n]);
        const auto Pjl = static_cast<work_t>(P[j + l * n]);
        const work_t factor = static_cast<work_t>(0.5) * Pij * Pkl - static_cast<work_t>(0.25) * Pik * Pjl;
        if (fabs(factor) < static_cast<work_t>(1e-18))
            continue;

        work_t Apos[3] = {static_cast<work_t>(shell_centers[i * 3 + 0]), static_cast<work_t>(shell_centers[i * 3 + 1]),
                          static_cast<work_t>(shell_centers[i * 3 + 2])};
        work_t Bpos[3] = {static_cast<work_t>(shell_centers[j * 3 + 0]), static_cast<work_t>(shell_centers[j * 3 + 1]),
                          static_cast<work_t>(shell_centers[j * 3 + 2])};
        work_t Cpos[3] = {static_cast<work_t>(shell_centers[k * 3 + 0]), static_cast<work_t>(shell_centers[k * 3 + 1]),
                          static_cast<work_t>(shell_centers[k * 3 + 2])};
        work_t Dpos[3] = {static_cast<work_t>(shell_centers[l * 3 + 0]), static_cast<work_t>(shell_centers[l * 3 + 1]),
                          static_cast<work_t>(shell_centers[l * 3 + 2])};
        const prec_t* aA = shell_alpha + i * n_prim;
        const prec_t* cA = shell_coeff + i * n_prim;
        const prec_t* aB = shell_alpha + j * n_prim;
        const prec_t* cB = shell_coeff + j * n_prim;
        const prec_t* aC = shell_alpha + k * n_prim;
        const prec_t* cC = shell_coeff + k * n_prim;
        const prec_t* aD = shell_alpha + l * n_prim;
        const prec_t* cD = shell_coeff + l * n_prim;

        // Four center derivatives (may hit the same atom → separate atomics).
#pragma unroll
        for (int which = 0; which < 4; ++which)
        {
            work_t dE[3];
            pure_s_eri_deriv_center(which, aA, cA, Apos, aB, cB, Bpos, aC, cC, Cpos, aD, cD, Dpos, n_prim, dE);
            const int atom = (which == 0)   ? shell_atom[i]
                             : (which == 1) ? shell_atom[j]
                             : (which == 2) ? shell_atom[k]
                                            : shell_atom[l];
            atomic_add_grad3(fx, fy, fz, atom, factor * dE[0], factor * dE[1], factor * dE[2]);
        }
    }
}

/// F = −∂E/∂R with Ha/Bohr → eV/Å.
__global__ void rhf_forces_scale_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz,
                                        int natm)
{
    const int A = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (A >= natm)
        return;
    fx[A] = static_cast<real_t>(-ha_bohr_to_ev_ang(static_cast<work_t>(fx[A])));
    fy[A] = static_cast<real_t>(-ha_bohr_to_ev_ang(static_cast<work_t>(fy[A])));
    fz[A] = static_cast<real_t>(-ha_bohr_to_ev_ang(static_cast<work_t>(fz[A])));
}
} // namespace

void launch_rhf_forces_pure_s(double* fx, double* fy, double* fz, const double* P, const double* W,
                              const double* shell_alpha, const double* shell_coeff, const double* shell_centers,
                              const int* shell_atom, const int* atom_Z, const double* atom_pos, int n_ao, int n_prim,
                              int natm, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int threads = cuda::kDefaultBlock;
    // 1) zero
    zero_forces_kernel<<<cuda::grid_size(natm, threads), threads, 0, s>>>(fx, fy, fz, natm);
    // 2) nuclear pairs
    if (natm >= 2)
    {
        const int npair = natm * (natm - 1) / 2;
        rhf_forces_nuc_kernel<<<cuda::grid_size(npair, threads), threads, 0, s>>>(fx, fy, fz, atom_Z, atom_pos, natm);
    }
    // 3) 1e + Pulay over AO pairs
    {
        const int nn = n_ao * n_ao;
        rhf_forces_1e_kernel<<<cuda::grid_size(nn, threads), threads, 0, s>>>(fx, fy, fz, P, W, shell_alpha,
                                                                              shell_coeff, shell_centers, shell_atom,
                                                                              atom_Z, atom_pos, n_ao, n_prim, natm);
    }
    // 4) 2e over full ordered quartets (grid-stride inside)
    {
        const int n4 = n_ao * n_ao * n_ao * n_ao;
        // Cap grid so each block gets several quartets (H2 n4=16 still fine).
        int blocks = cuda::grid_size(n4, threads);
        blocks = std::min(blocks, 1024);
        rhf_forces_2e_kernel<<<blocks, threads, 0, s>>>(fx, fy, fz, P, shell_alpha, shell_coeff, shell_centers,
                                                        shell_atom, n_ao, n_prim);
    }
    // 5) unit conversion
    rhf_forces_scale_kernel<<<cuda::grid_size(natm, threads), threads, 0, s>>>(fx, fy, fz, natm);
}

namespace
{
// ── Wave 6: s+p (l≤1) analytic RHF forces ─────────────────────────────
// Angular-momentum raise/lower (Obara–Saika / Helgaker):
//   d/dA_d I(a,b) = 2 α_a I(a+e_d,b) − a_d I(a−e_d,b)
// Pure-s is the a_d=0 special case. Nuclear-operator ∂/∂R_C via TI:
//   dV_C/dC = −(dV_C/dA + dV_C/dB) on the primitive without −Z.

__device__ void sp_1e_deriv_center(int which, // 0 = d/dA, 1 = d/dB
                                   const int a_ang[3], const int b_ang[3], const prec_t* alpha_i, const prec_t* coeff_i,
                                   const work_t Ai[3], const prec_t* alpha_j, const prec_t* coeff_j, const work_t Bj[3],
                                   int n_prim, const int* atom_Z, const prec_t* atom_pos, int natm, work_t dS[3],
                                   work_t dT[3], work_t dV[3])
{
    for (int d = 0; d < 3; ++d)
        dS[d] = dT[d] = dV[d] = static_cast<work_t>(0);
    for (int p = 0; p < n_prim; ++p)
    {
        auto ap = static_cast<work_t>(alpha_i[p]);
        auto cp = static_cast<work_t>(coeff_i[p]);
        for (int q = 0; q < n_prim; ++q)
        {
            auto aq = static_cast<work_t>(alpha_j[q]);
            auto cq = static_cast<work_t>(coeff_j[q]);
            work_t cpq = cp * cq;
            const work_t alpha_raise = (which == 0) ? ap : aq;
            const int* ang_ref = (which == 0) ? a_ang : b_ang;
            for (int d = 0; d < 3; ++d)
            {
                int aa[3] = {a_ang[0], a_ang[1], a_ang[2]};
                int bb[3] = {b_ang[0], b_ang[1], b_ang[2]};
                if (which == 0)
                {
                    aa[d] += 1;
                }
                else
                {
                    bb[d] += 1;
                }
                work_t Sp = overlap_prim_3d_device(aa, bb, ap, Ai, aq, Bj);
                work_t Tp = kinetic_prim_3d_device(aa, bb, ap, Ai, aq, Bj);
                work_t s_val = static_cast<work_t>(2) * alpha_raise * Sp;
                work_t t_val = static_cast<work_t>(2) * alpha_raise * Tp;
                if (ang_ref[d] > 0)
                {
                    int aa_m[3] = {a_ang[0], a_ang[1], a_ang[2]};
                    int bb_m[3] = {b_ang[0], b_ang[1], b_ang[2]};
                    if (which == 0)
                    {
                        aa_m[d] -= 1;
                    }
                    else
                    {
                        bb_m[d] -= 1;
                    }
                    s_val -= static_cast<work_t>(ang_ref[d]) * overlap_prim_3d_device(aa_m, bb_m, ap, Ai, aq, Bj);
                    t_val -= static_cast<work_t>(ang_ref[d]) * kinetic_prim_3d_device(aa_m, bb_m, ap, Ai, aq, Bj);
                }
                dS[d] += cpq * s_val;
                dT[d] += cpq * t_val;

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
                auto Vsum = static_cast<work_t>(0);
                for (int a = 0; a < natm; ++a)
                {
                    work_t Cpos[3] = {static_cast<work_t>(atom_pos[a * 3 + 0]),
                                      static_cast<work_t>(atom_pos[a * 3 + 1]),
                                      static_cast<work_t>(atom_pos[a * 3 + 2])};
                    work_t PC[3] = {P[0] - Cpos[0], P[1] - Cpos[1], P[2] - Cpos[2]};
                    work_t Vprim = nuclear_prim_device(aa, bb, gamma, PA, PB, PC, K_AB);
                    work_t v_val = static_cast<work_t>(2) * alpha_raise * Vprim;
                    if (ang_ref[d] > 0)
                    {
                        int aa_m[3] = {a_ang[0], a_ang[1], a_ang[2]};
                        int bb_m[3] = {b_ang[0], b_ang[1], b_ang[2]};
                        if (which == 0)
                        {
                            aa_m[d] -= 1;
                        }
                        else
                        {
                            bb_m[d] -= 1;
                        }
                        v_val -=
                            static_cast<work_t>(ang_ref[d]) * nuclear_prim_device(aa_m, bb_m, gamma, PA, PB, PC, K_AB);
                    }
                    Vsum += static_cast<work_t>(-atom_Z[a]) * v_val;
                }
                dV[d] += cpq * Vsum;
            }
        }
    }
}

__device__ void sp_eri_deriv_center(int which, // 0..3 = A,B,C,D
                                    const int a_ang[3], const int b_ang[3], const int c_ang[3], const int d_ang[3],
                                    const prec_t* aA, const prec_t* cA, const work_t A[3], const prec_t* aB,
                                    const prec_t* cB, const work_t B[3], const prec_t* aC, const prec_t* cC,
                                    const work_t C[3], const prec_t* aD, const prec_t* cD, const work_t D[3],
                                    int n_prim, work_t dERI[3])
{
    for (int d = 0; d < 3; ++d)
        dERI[d] = static_cast<work_t>(0);
    for (int p = 0; p < n_prim; ++p)
    {
        auto ap = static_cast<work_t>(aA[p]);
        auto cp = static_cast<work_t>(cA[p]);
        for (int q = 0; q < n_prim; ++q)
        {
            auto aq = static_cast<work_t>(aB[q]);
            auto cq = static_cast<work_t>(cB[q]);
            for (int r = 0; r < n_prim; ++r)
            {
                auto ar = static_cast<work_t>(aC[r]);
                auto cr = static_cast<work_t>(cC[r]);
                for (int s = 0; s < n_prim; ++s)
                {
                    auto as = static_cast<work_t>(aD[s]);
                    auto cs = static_cast<work_t>(cD[s]);
                    work_t c4 = cp * cq * cr * cs;
                    work_t alpha_raise = ap;
                    const int* ang_ref = a_ang;
                    if (which == 1)
                    {
                        alpha_raise = aq;
                        ang_ref = b_ang;
                    }
                    else if (which == 2)
                    {
                        alpha_raise = ar;
                        ang_ref = c_ang;
                    }
                    else if (which == 3)
                    {
                        alpha_raise = as;
                        ang_ref = d_ang;
                    }
                    for (int d = 0; d < 3; ++d)
                    {
                        int aa[3] = {a_ang[0], a_ang[1], a_ang[2]};
                        int bb[3] = {b_ang[0], b_ang[1], b_ang[2]};
                        int cc[3] = {c_ang[0], c_ang[1], c_ang[2]};
                        int dd[3] = {d_ang[0], d_ang[1], d_ang[2]};
                        if (which == 0)
                        {
                            aa[d] += 1;
                        }
                        else if (which == 1)
                        {
                            bb[d] += 1;
                        }
                        else if (which == 2)
                        {
                            cc[d] += 1;
                        }
                        else
                        {
                            dd[d] += 1;
                        }
                        work_t ep = eri_prim_md_device(aa, bb, cc, dd, ap, A, aq, B, ar, C, as, D);
                        work_t val = static_cast<work_t>(2) * alpha_raise * ep;
                        if (ang_ref[d] > 0)
                        {
                            int aa_m[3] = {a_ang[0], a_ang[1], a_ang[2]};
                            int bb_m[3] = {b_ang[0], b_ang[1], b_ang[2]};
                            int cc_m[3] = {c_ang[0], c_ang[1], c_ang[2]};
                            int dd_m[3] = {d_ang[0], d_ang[1], d_ang[2]};
                            if (which == 0)
                            {
                                aa_m[d] -= 1;
                            }
                            else if (which == 1)
                            {
                                bb_m[d] -= 1;
                            }
                            else if (which == 2)
                            {
                                cc_m[d] -= 1;
                            }
                            else
                            {
                                dd_m[d] -= 1;
                            }
                            val -= static_cast<work_t>(ang_ref[d]) *
                                   eri_prim_md_device(aa_m, bb_m, cc_m, dd_m, ap, A, aq, B, ar, C, as, D);
                        }
                        dERI[d] += c4 * val;
                    }
                }
            }
        }
    }
}

__global__ void rhf_forces_1e_sp_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz,
                                        const prec_t* __restrict__ P, const prec_t* __restrict__ W,
                                        const prec_t* __restrict__ shell_alpha, const prec_t* __restrict__ shell_coeff,
                                        const prec_t* __restrict__ shell_centers, const int* __restrict__ shell_atom,
                                        const int* __restrict__ shell_L, const int* __restrict__ ao_shell,
                                        const int* __restrict__ ao_cart, const int* __restrict__ atom_Z,
                                        const prec_t* __restrict__ atom_pos, int n, int n_prim, int natm)
{
    const int nn = n * n;
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= nn)
        return;
    const int mu = idx % n;
    const int nu = idx / n;
    const auto Pmn = static_cast<work_t>(P[mu + nu * n]);
    const auto Wmn = static_cast<work_t>(W[mu + nu * n]);
    const int si = ao_shell[mu];
    const int sj = ao_shell[nu];
    int a_ang[3];
    int b_ang[3];
    cart_ang_device(shell_L[si], ao_cart[mu], a_ang);
    cart_ang_device(shell_L[sj], ao_cart[nu], b_ang);
    work_t Ai[3] = {static_cast<work_t>(shell_centers[si * 3 + 0]), static_cast<work_t>(shell_centers[si * 3 + 1]),
                    static_cast<work_t>(shell_centers[si * 3 + 2])};
    work_t Bj[3] = {static_cast<work_t>(shell_centers[sj * 3 + 0]), static_cast<work_t>(shell_centers[sj * 3 + 1]),
                    static_cast<work_t>(shell_centers[sj * 3 + 2])};
    const prec_t* a_i = shell_alpha + si * n_prim;
    const prec_t* c_i = shell_coeff + si * n_prim;
    const prec_t* a_j = shell_alpha + sj * n_prim;
    const prec_t* c_j = shell_coeff + sj * n_prim;
    const int Amu = shell_atom[si];
    const int Anu = shell_atom[sj];

    {
        work_t dS[3];
        work_t dT[3];
        work_t dV[3];
        sp_1e_deriv_center(0, a_ang, b_ang, a_i, c_i, Ai, a_j, c_j, Bj, n_prim, atom_Z, atom_pos, natm, dS, dT, dV);
        atomic_add_grad3(fx, fy, fz, Amu, Pmn * (dT[0] + dV[0]) - Wmn * dS[0], Pmn * (dT[1] + dV[1]) - Wmn * dS[1],
                         Pmn * (dT[2] + dV[2]) - Wmn * dS[2]);
    }
    {
        work_t dS[3];
        work_t dT[3];
        work_t dV[3];
        sp_1e_deriv_center(1, a_ang, b_ang, a_i, c_i, Ai, a_j, c_j, Bj, n_prim, atom_Z, atom_pos, natm, dS, dT, dV);
        atomic_add_grad3(fx, fy, fz, Anu, Pmn * (dT[0] + dV[0]) - Wmn * dS[0], Pmn * (dT[1] + dV[1]) - Wmn * dS[1],
                         Pmn * (dT[2] + dV[2]) - Wmn * dS[2]);
    }
    for (int C = 0; C < natm; ++C)
    {
        work_t dVc[3]{};
        sp_attraction<Attraction::Operator>(a_ang, b_ang, a_i, c_i, Ai, a_j, c_j, Bj, n_prim, atom_pos + 3 * C,
                                            atom_Z[C], dVc);
        atomic_add_grad3(fx, fy, fz, C, Pmn * dVc[0], Pmn * dVc[1], Pmn * dVc[2]);
    }
}

__global__ void rhf_forces_2e_sp_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz,
                                        const prec_t* __restrict__ P, const prec_t* __restrict__ shell_alpha,
                                        const prec_t* __restrict__ shell_coeff,
                                        const prec_t* __restrict__ shell_centers, const int* __restrict__ shell_atom,
                                        const int* __restrict__ shell_L, const int* __restrict__ ao_shell,
                                        const int* __restrict__ ao_cart, int n, int n_prim,
                                        const double* response = nullptr)
{
    const int n2 = n * n;
    const int n3 = n2 * n;
    const int n4 = n3 * n;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int t = tid; t < n4; t += stride)
    {
        const int i = t % n;
        const int j = (t / n) % n;
        const int k = (t / n2) % n;
        const int l = t / n3;
        const auto Pij = static_cast<work_t>(P[i + j * n]);
        const auto Pkl = static_cast<work_t>(P[k + l * n]);
        const auto Pik = static_cast<work_t>(P[i + k * n]);
        const auto Pjl = static_cast<work_t>(P[j + l * n]);
        const work_t factor = response ? response[i + j * n] * Pkl - 0.5 * response[i + k * n] * Pjl
                                       : static_cast<work_t>(0.5) * Pij * Pkl - static_cast<work_t>(0.25) * Pik * Pjl;
        if (fabs(factor) < static_cast<work_t>(1e-18))
            continue;

        const int sa = ao_shell[i];
        const int sb = ao_shell[j];
        const int sc = ao_shell[k];
        const int sd = ao_shell[l];
        int aa[3];
        int bb[3];
        int cc[3];
        int dd[3];
        cart_ang_device(shell_L[sa], ao_cart[i], aa);
        cart_ang_device(shell_L[sb], ao_cart[j], bb);
        cart_ang_device(shell_L[sc], ao_cart[k], cc);
        cart_ang_device(shell_L[sd], ao_cart[l], dd);

        work_t Apos[3] = {static_cast<work_t>(shell_centers[sa * 3 + 0]),
                          static_cast<work_t>(shell_centers[sa * 3 + 1]),
                          static_cast<work_t>(shell_centers[sa * 3 + 2])};
        work_t Bpos[3] = {static_cast<work_t>(shell_centers[sb * 3 + 0]),
                          static_cast<work_t>(shell_centers[sb * 3 + 1]),
                          static_cast<work_t>(shell_centers[sb * 3 + 2])};
        work_t Cpos[3] = {static_cast<work_t>(shell_centers[sc * 3 + 0]),
                          static_cast<work_t>(shell_centers[sc * 3 + 1]),
                          static_cast<work_t>(shell_centers[sc * 3 + 2])};
        work_t Dpos[3] = {static_cast<work_t>(shell_centers[sd * 3 + 0]),
                          static_cast<work_t>(shell_centers[sd * 3 + 1]),
                          static_cast<work_t>(shell_centers[sd * 3 + 2])};
        const prec_t* aA = shell_alpha + sa * n_prim;
        const prec_t* cA = shell_coeff + sa * n_prim;
        const prec_t* aB = shell_alpha + sb * n_prim;
        const prec_t* cB = shell_coeff + sb * n_prim;
        const prec_t* aC = shell_alpha + sc * n_prim;
        const prec_t* cC = shell_coeff + sc * n_prim;
        const prec_t* aD = shell_alpha + sd * n_prim;
        const prec_t* cD = shell_coeff + sd * n_prim;

#pragma unroll
        for (int which = 0; which < 4; ++which)
        {
            work_t dE[3];
            sp_eri_deriv_center(which, aa, bb, cc, dd, aA, cA, Apos, aB, cB, Bpos, aC, cC, Cpos, aD, cD, Dpos, n_prim,
                                dE);
            const int atom = (which == 0)   ? shell_atom[sa]
                             : (which == 1) ? shell_atom[sb]
                             : (which == 2) ? shell_atom[sc]
                                            : shell_atom[sd];
            atomic_add_grad3(fx, fy, fz, atom, factor * dE[0], factor * dE[1], factor * dE[2]);
        }
    }
}
} // namespace

// D : F^x(P) - W : S^x, with no nuclear repulsion or force conversion.
void internal::ts_skeleton(const SCFWorkspace& w, const double* D, const double* W, double* grad, cudaStream_t s)
{
    const int n = w.n;
    const int na = w.natm;
    rhf_forces_1e_sp_kernel<<<cuda::grid_size(n * n, 128), 128, 0, s>>>(
        grad, grad + na, grad + 2 * na, D, W, w.d_shell_alpha, w.d_shell_coeff, w.d_shell_center, w.d_shell_atom,
        w.d_shell_L, w.d_ao_shell, w.d_ao_cart, w.d_atom_Z, w.d_atom_pos, n, w.n_prim, na);
    rhf_forces_2e_sp_kernel<<<cuda::grid_size(n * n * n * n, 128), 128, 0, s>>>(
        grad, grad + na, grad + 2 * na, w.P, w.d_shell_alpha, w.d_shell_coeff, w.d_shell_center, w.d_shell_atom,
        w.d_shell_L, w.d_ao_shell, w.d_ao_cart, n, w.n_prim, D);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void launch_rhf_forces_sp(double* fx, double* fy, double* fz, const double* P, const double* W,
                          const double* shell_alpha, const double* shell_coeff, const double* shell_centers,
                          const int* shell_atom, const int* shell_L, const int* ao_shell, const int* ao_cart,
                          const int* atom_Z, const double* atom_pos, int n_ao, int n_prim, int natm, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int threads = cuda::kDefaultBlock;
    zero_forces_kernel<<<cuda::grid_size(natm, threads), threads, 0, s>>>(fx, fy, fz, natm);
    if (natm >= 2)
    {
        const int npair = natm * (natm - 1) / 2;
        rhf_forces_nuc_kernel<<<cuda::grid_size(npair, threads), threads, 0, s>>>(fx, fy, fz, atom_Z, atom_pos, natm);
    }
    {
        const int nn = n_ao * n_ao;
        rhf_forces_1e_sp_kernel<<<cuda::grid_size(nn, threads), threads, 0, s>>>(
            fx, fy, fz, P, W, shell_alpha, shell_coeff, shell_centers, shell_atom, shell_L, ao_shell, ao_cart, atom_Z,
            atom_pos, n_ao, n_prim, natm);
    }
    {
        const int n4 = n_ao * n_ao * n_ao * n_ao;
        int blocks = cuda::grid_size(n4, threads);
        blocks = std::min(blocks, 1024);
        rhf_forces_2e_sp_kernel<<<blocks, threads, 0, s>>>(fx, fy, fz, P, shell_alpha, shell_coeff, shell_centers,
                                                           shell_atom, shell_L, ao_shell, ao_cart, n_ao, n_prim);
    }
    rhf_forces_scale_kernel<<<cuda::grid_size(natm, threads), threads, 0, s>>>(fx, fy, fz, natm);
}

namespace
{
/// W_μν = Σ_{i<n_occ} ε_i C_μi C_νi (occupation 1).
__global__ void build_W_uhf_kernel(prec_t* __restrict__ W, const prec_t* __restrict__ C, const prec_t* __restrict__ eig,
                                   int n, int n_occ)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int nn = n * n;
    if (idx >= nn)
        return;
    const int mu = idx % n;
    const int nu = idx / n;
    auto acc = static_cast<work_t>(0);
    for (int i = 0; i < n_occ; ++i)
    {
        acc += static_cast<work_t>(eig[i]) * static_cast<work_t>(C[mu + i * n]) * static_cast<work_t>(C[nu + i * n]);
    }
    W[idx] = static_cast<prec_t>(acc);
}
} // namespace

void launch_build_W_uhf(double* W, const double* C, const double* eig, int n_ao, int n_occ, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int nn = n_ao * n_ao;
    const int threads = cuda::kDefaultBlock;
    build_W_uhf_kernel<<<cuda::grid_size(nn, threads), threads, 0, s>>>(W, C, eig, n_ao, n_occ);
}

namespace
{
/// Two-electron UHF gradient. Closed shell (Pα=Pβ=P/2) recovers the RHF factor.
__global__ void uhf_forces_2e_sp_kernel(real_t* __restrict__ fx, real_t* __restrict__ fy, real_t* __restrict__ fz,
                                        const prec_t* __restrict__ Pa, const prec_t* __restrict__ Pb,
                                        const prec_t* __restrict__ shell_alpha, const prec_t* __restrict__ shell_coeff,
                                        const prec_t* __restrict__ shell_centers, const int* __restrict__ shell_atom,
                                        const int* __restrict__ shell_L, const int* __restrict__ ao_shell,
                                        const int* __restrict__ ao_cart, int n, int n_prim)
{
    const int n2 = n * n;
    const int n3 = n2 * n;
    const int n4 = n3 * n;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(blockDim.x * gridDim.x);
    for (int t = tid; t < n4; t += stride)
    {
        const int i = t % n;
        const int j = (t / n) % n;
        const int k = (t / n2) % n;
        const int l = t / n3;
        const auto Pa_ij = static_cast<work_t>(Pa[i + j * n]);
        const auto Pb_ij = static_cast<work_t>(Pb[i + j * n]);
        const auto Pa_kl = static_cast<work_t>(Pa[k + l * n]);
        const auto Pb_kl = static_cast<work_t>(Pb[k + l * n]);
        const auto Pa_ik = static_cast<work_t>(Pa[i + k * n]);
        const auto Pa_jl = static_cast<work_t>(Pa[j + l * n]);
        const auto Pb_ik = static_cast<work_t>(Pb[i + k * n]);
        const auto Pb_jl = static_cast<work_t>(Pb[j + l * n]);
        const work_t factor = static_cast<work_t>(0.5) * (Pa_ij + Pb_ij) * (Pa_kl + Pb_kl) -
                              static_cast<work_t>(0.5) * (Pa_ik * Pa_jl + Pb_ik * Pb_jl);
        if (fabs(factor) < static_cast<work_t>(1e-18))
            continue;

        const int sa = ao_shell[i];
        const int sb = ao_shell[j];
        const int sc = ao_shell[k];
        const int sd = ao_shell[l];
        int aa[3];
        int bb[3];
        int cc[3];
        int dd[3];
        cart_ang_device(shell_L[sa], ao_cart[i], aa);
        cart_ang_device(shell_L[sb], ao_cart[j], bb);
        cart_ang_device(shell_L[sc], ao_cart[k], cc);
        cart_ang_device(shell_L[sd], ao_cart[l], dd);

        work_t Apos[3] = {static_cast<work_t>(shell_centers[sa * 3 + 0]),
                          static_cast<work_t>(shell_centers[sa * 3 + 1]),
                          static_cast<work_t>(shell_centers[sa * 3 + 2])};
        work_t Bpos[3] = {static_cast<work_t>(shell_centers[sb * 3 + 0]),
                          static_cast<work_t>(shell_centers[sb * 3 + 1]),
                          static_cast<work_t>(shell_centers[sb * 3 + 2])};
        work_t Cpos[3] = {static_cast<work_t>(shell_centers[sc * 3 + 0]),
                          static_cast<work_t>(shell_centers[sc * 3 + 1]),
                          static_cast<work_t>(shell_centers[sc * 3 + 2])};
        work_t Dpos[3] = {static_cast<work_t>(shell_centers[sd * 3 + 0]),
                          static_cast<work_t>(shell_centers[sd * 3 + 1]),
                          static_cast<work_t>(shell_centers[sd * 3 + 2])};
        const prec_t* aA = shell_alpha + sa * n_prim;
        const prec_t* cA = shell_coeff + sa * n_prim;
        const prec_t* aB = shell_alpha + sb * n_prim;
        const prec_t* cB = shell_coeff + sb * n_prim;
        const prec_t* aC = shell_alpha + sc * n_prim;
        const prec_t* cC = shell_coeff + sc * n_prim;
        const prec_t* aD = shell_alpha + sd * n_prim;
        const prec_t* cD = shell_coeff + sd * n_prim;

#pragma unroll
        for (int which = 0; which < 4; ++which)
        {
            work_t dE[3];
            sp_eri_deriv_center(which, aa, bb, cc, dd, aA, cA, Apos, aB, cB, Bpos, aC, cC, Cpos, aD, cD, Dpos, n_prim,
                                dE);
            const int atom = (which == 0)   ? shell_atom[sa]
                             : (which == 1) ? shell_atom[sb]
                             : (which == 2) ? shell_atom[sc]
                                            : shell_atom[sd];
            atomic_add_grad3(fx, fy, fz, atom, factor * dE[0], factor * dE[1], factor * dE[2]);
        }
    }
}
} // namespace

void launch_uhf_forces_sp(double* fx, double* fy, double* fz, const double* Ptot, const double* Wtot, const double* Pa,
                          const double* Pb, const double* shell_alpha, const double* shell_coeff,
                          const double* shell_centers, const int* shell_atom, const int* shell_L, const int* ao_shell,
                          const int* ao_cart, const int* atom_Z, const double* atom_pos, int n_ao, int n_prim, int natm,
                          void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int threads = cuda::kDefaultBlock;
    zero_forces_kernel<<<cuda::grid_size(natm, threads), threads, 0, s>>>(fx, fy, fz, natm);
    if (natm >= 2)
    {
        const int npair = natm * (natm - 1) / 2;
        rhf_forces_nuc_kernel<<<cuda::grid_size(npair, threads), threads, 0, s>>>(fx, fy, fz, atom_Z, atom_pos, natm);
    }
    {
        const int nn = n_ao * n_ao;
        rhf_forces_1e_sp_kernel<<<cuda::grid_size(nn, threads), threads, 0, s>>>(
            fx, fy, fz, Ptot, Wtot, shell_alpha, shell_coeff, shell_centers, shell_atom, shell_L, ao_shell, ao_cart,
            atom_Z, atom_pos, n_ao, n_prim, natm);
    }
    {
        const int n4 = n_ao * n_ao * n_ao * n_ao;
        int blocks = cuda::grid_size(n4, threads);
        blocks = std::min(blocks, 1024);
        uhf_forces_2e_sp_kernel<<<blocks, threads, 0, s>>>(fx, fy, fz, Pa, Pb, shell_alpha, shell_coeff, shell_centers,
                                                           shell_atom, shell_L, ao_shell, ao_cart, n_ao, n_prim);
    }
    rhf_forces_scale_kernel<<<cuda::grid_size(natm, threads), threads, 0, s>>>(fx, fy, fz, natm);
}

} // namespace ATV::cuda::scf
