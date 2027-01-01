/// @file src/cpu/semiempirical/gfn2.cpp
/// GFN2-xTB energy (H/C/N/O/F/P/S): native static tables.
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/units/frame.h"
#include "cpcmx.h"
#include "gfn1_mixing.h"
#include "gfn2_lattice.h"
#include "gfn_born.h"
#include "result_units.h"
#include "xtb_multipoles.h"
#include "xtb_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/gfn2_spin.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"

namespace ATV::cpu::semiempirical
{
namespace
{

using basis_data::Gfn2ElementRow;
using basis_data::kGfn2AesDmp3;
using basis_data::kGfn2AesDmp5;
using basis_data::kGfn2AesKexp;
using basis_data::kGfn2AesRmax;
using basis_data::kGfn2AesShift;
using basis_data::kGfn2CnKa;
using basis_data::kGfn2CnKb;
using basis_data::kGfn2CnShift;
using basis_data::kGfn2D4A1;
using basis_data::kGfn2D4A2;
using basis_data::kGfn2D4S6;
using basis_data::kGfn2D4S8;
using basis_data::kGfn2D4S9;
using basis_data::kGfn2Elements;
using basis_data::kGfn2Enscale;
using basis_data::kGfn2Gexp;
using basis_data::kGfn2Kexp;
using basis_data::kGfn2KexpLight;
using basis_data::kGfn2Rexp;
using basis_data::kGfn2Wexp;
using basis_data::kXtbEvInHartree;

using internal::basis::kPi;
constexpr double kBohr = units::kAngstromInBohr;

const Gfn2ElementRow& element_row(int z)
{
    for (const auto& row : kGfn2Elements)
    {
        if (row.z == z)
            return row;
    }
    throw std::runtime_error("GFN2: unsupported element Z=" + std::to_string(z) +
                             " (static tables cover H/C/N/O/F/P/S)");
}

// Radius of the H⁰ distance polynomial Π(R) [Bohr].
double rpoly_of(const Gfn2ElementRow& e) { return e.rpoly * kBohr; }

int n_ao_of(const Gfn2ElementRow& e)
{
    int n = 0;
    for (int s = 0; s < e.n_shell; ++s)
        n += 2 * e.l[s] + 1;
    return n;
}

using Shell = internal::Gfn2Shell;

void primitive_ss(double a, double b, const double A[3], const double B[3], double& S00, double P[3])
{
    const double g = a + b;
    const double mu = a * b / g;
    double r2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        const double d = A[k] - B[k];
        r2 += d * d;
        P[k] = (a * A[k] + b * B[k]) / g;
    }
    const double scale = kPi / g;
    S00 = scale * std::sqrt(scale) * std::exp(-mu * r2);
}

// Cartesian second moment <r_a r_b> at origin 0 (s/p primitives).
double cartesian_rr(int a, int b, const double P[3], double dAi0, double dAj0, int li, int lj, int ci, int cj,
                    double inv2g)
{
    double v = P[a] * P[b] * dAi0 * dAj0;
    if (a == b)
        v += inv2g * dAi0 * dAj0;
    if (li == 1)
    {
        if (ci == a)
            v += inv2g * P[b] * dAj0;
        if (ci == b)
            v += inv2g * P[a] * dAj0;
    }
    if (lj == 1)
    {
        if (cj == a)
            v += inv2g * P[b] * dAi0;
        if (cj == b)
            v += inv2g * P[a] * dAi0;
    }
    if (li == 1 && lj == 1)
    {
        if (ci == cj)
        {
            v += inv2g * P[a] * P[b];
            if (a == b)
                v += inv2g * inv2g;
        }
        if (ci == a && cj == b)
            v += inv2g * inv2g;
        if (ci == b && cj == a)
            v += inv2g * inv2g;
    }
    return v;
}

void traceless_quad(const double Q[6], double T[6])
{
    const double tr = 0.5 * (Q[0] + Q[2] + Q[5]);
    T[0] = 1.5 * Q[0] - tr;
    T[1] = 1.5 * Q[1];
    T[2] = 1.5 * Q[2] - tr;
    T[3] = 1.5 * Q[3];
    T[4] = 1.5 * Q[4];
    T[5] = 1.5 * Q[5] - tr;
}

void origin_shift_quad(const double Q[6], const double D[3], const double* R, double s, double tq[6])
{
    // Traceless 3/2-form of ⟨(r−R)⊗(r−R)⟩ from origin-0 integrals.
    double qs[6];
    qs[0] = Q[0] - 2.0 * R[0] * D[0] + R[0] * R[0] * s;
    qs[1] = Q[1] - R[0] * D[1] - R[1] * D[0] + R[0] * R[1] * s;
    qs[2] = Q[2] - 2.0 * R[1] * D[1] + R[1] * R[1] * s;
    qs[3] = Q[3] - R[0] * D[2] - R[2] * D[0] + R[0] * R[2] * s;
    qs[4] = Q[4] - R[1] * D[2] - R[2] * D[1] + R[1] * R[2] * s;
    qs[5] = Q[5] - 2.0 * R[2] * D[2] + R[2] * R[2] * s;
    traceless_quad(qs, tq);
}

// Overlap, dipole, and Cartesian quadrupole (origin 0) between two
// contracted Cartesian s/p shells. Packed Q: xx, xy, yy, xz, yz, zz.
void shell_ints(const Shell& si, const double Ai[3], const Shell& sj, const double Aj[3], int iao, int jao, double& S,
                double D[3], double Q[6])
{
    S = 0;
    D[0] = D[1] = D[2] = 0;
    for (int k = 0; k < 6; ++k)
        Q[k] = 0;
    const int li = si.l;
    const int lj = sj.l;
    const int ci = (li == 0) ? 0 : iao;
    const int cj = (lj == 0) ? 0 : jao;
    static constexpr int kPack[6][2] = {{0, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}, {2, 2}};
    for (int p = 0; p < si.n_prim; ++p)
    {
        for (int q = 0; q < sj.n_prim; ++q)
        {
            const double a = si.alpha[p];
            const double b = sj.alpha[q];
            const double cab = si.coeff[p] * sj.coeff[q];
            double P[3];
            double S00 = 0.0;
            primitive_ss(a, b, Ai, Aj, S00, P);
            if (S00 == 0)
                continue;
            const double g = a + b;
            const double inv2g = 0.5 / g;
            const double dAi0 = (li == 1) ? (P[ci] - Ai[ci]) : 1.0;
            const double dAj0 = (lj == 1) ? (P[cj] - Aj[cj]) : 1.0;
            double s = S00 * dAi0 * dAj0;
            if (li == 1 && lj == 1 && ci == cj)
                s += S00 * inv2g;
            S += cab * s;
            for (int k = 0; k < 3; ++k)
            {
                double t = P[k] * dAi0 * dAj0;
                if (li == 1 && lj == 1 && ci == cj)
                    t += P[k] * inv2g;
                if (li == 1 && ci == k)
                    t += inv2g * dAj0;
                if (lj == 1 && cj == k)
                    t += inv2g * dAi0;
                D[k] += cab * S00 * t;
            }
            for (int k = 0; k < 6; ++k)
            {
                const double t = cartesian_rr(kPack[k][0], kPack[k][1], P, dAi0, dAj0, li, lj, ci, cj, inv2g);
                Q[k] += cab * S00 * t;
            }
        }
    }
}

// GFN2 coordination number CN' (Bannwarth et al. 2019): double-exponential
// counting f(R) = [1 + e^{-k_a(R0/R - 1)}]^{-1} [1 + e^{-k_b((R0+R_s)/R - 1)}]^{-1}
// with R0 = 4/3 (R_A^cov + R_B^cov) [Bohr], k_a = 10, k_b = 20, R_s = 2 Bohr.
double cn_count(double r, double r0)
{
    if (r < 1e-12)
        return 0;
    const double rco = (4.0 / 3.0) * r0;
    const double fa = 1.0 / (1.0 + std::exp(-kGfn2CnKa * (rco / r - 1.0)));
    const double fb = 1.0 / (1.0 + std::exp(-kGfn2CnKb * ((rco + kGfn2CnShift) / r - 1.0)));
    return fa * fb;
}

double dcn_count_dr(double r, double r0)
{
    if (r < 1e-12)
        return 0;
    const double rco = (4.0 / 3.0) * r0;
    const double ea = std::exp(-kGfn2CnKa * (rco / r - 1.0));
    const double eb = std::exp(-kGfn2CnKb * ((rco + kGfn2CnShift) / r - 1.0));
    const double fa = 1.0 / (1.0 + ea);
    const double fb = 1.0 / (1.0 + eb);
    // df/dr = -e k R0' / r^2 / (1+e)^2 for each factor.
    const double dfa = -fa * fa * ea * kGfn2CnKa * rco / (r * r);
    const double dfb = -fb * fb * eb * kGfn2CnKb * (rco + kGfn2CnShift) / (r * r);
    return dfa * fb + fa * dfb;
}

using Grad3 = std::array<double, 3>;

// Cartesian quadrupole <r_a r_b> at origin 0 and d/dA (s/p primitives).
void cartesian_rr_grad(int ia, int ib, const double P[3], const double dS00[3], double S00, double dAi0, double dAj0,
                       const double ddAi0[3], const double ddAj0[3], int li, int lj, int ci, int cj, double inv2g,
                       double a_over_g, double& v, double dv_dA[3])
{
    auto dP = [a_over_g](int k, int m) { return (k == m) ? a_over_g : 0.0; };
    v = P[ia] * P[ib] * dAi0 * dAj0;
    if (ia == ib)
        v += inv2g * dAi0 * dAj0;
    if (li == 1)
    {
        if (ci == ia)
            v += inv2g * P[ib] * dAj0;
        if (ci == ib)
            v += inv2g * P[ia] * dAj0;
    }
    if (lj == 1)
    {
        if (cj == ia)
            v += inv2g * P[ib] * dAi0;
        if (cj == ib)
            v += inv2g * P[ia] * dAi0;
    }
    if (li == 1 && lj == 1)
    {
        if (ci == cj)
        {
            v += inv2g * P[ia] * P[ib];
            if (ia == ib)
                v += inv2g * inv2g;
        }
        if (ci == ia && cj == ib)
            v += inv2g * inv2g;
        if (ci == ib && cj == ia)
            v += inv2g * inv2g;
    }
    for (int m = 0; m < 3; ++m)
    {
        double dv = dP(ia, m) * P[ib] * dAi0 * dAj0 + P[ia] * dP(ib, m) * dAi0 * dAj0 +
                    P[ia] * P[ib] * ddAi0[m] * dAj0 + P[ia] * P[ib] * dAi0 * ddAj0[m];
        if (ia == ib)
            dv += inv2g * (ddAi0[m] * dAj0 + dAi0 * ddAj0[m]);
        if (li == 1)
        {
            if (ci == ia)
                dv += inv2g * (dP(ib, m) * dAj0 + P[ib] * ddAj0[m]);
            if (ci == ib)
                dv += inv2g * (dP(ia, m) * dAj0 + P[ia] * ddAj0[m]);
        }
        if (lj == 1)
        {
            if (cj == ia)
                dv += inv2g * (dP(ib, m) * dAi0 + P[ib] * ddAi0[m]);
            if (cj == ib)
                dv += inv2g * (dP(ia, m) * dAi0 + P[ia] * ddAi0[m]);
        }
        if (li == 1 && lj == 1 && ci == cj)
            dv += inv2g * (dP(ia, m) * P[ib] + P[ia] * dP(ib, m));
        dv_dA[m] = dS00[m] * v + S00 * dv;
    }
}

void primitive_sdq_grad(double S00, const double P[3], double a, const double A[3], int la, double b, const double B[3],
                        int lb, double& s, double ds_dA[3], double D[3], double dD_dA[3][3], double Q[6],
                        double dQ_dA[6][3])
{
    const double gamma = a + b;
    const double mu = a * b / gamma;
    const double inv2g = 0.5 / gamma;
    const double a_over_g = a / gamma;
    double dS00[3];
    for (int k = 0; k < 3; ++k)
        dS00[k] = -2.0 * mu * (A[k] - B[k]) * S00;
    const int ci = (la == 0) ? 0 : (la - 1);
    const int cj = (lb == 0) ? 0 : (lb - 1);
    const double dAi0 = (la > 0) ? (P[ci] - A[ci]) : 1.0;
    const double dAj0 = (lb > 0) ? (P[cj] - B[cj]) : 1.0;
    double ddAi0[3] = {0, 0, 0};
    double ddAj0[3] = {0, 0, 0};
    for (int m = 0; m < 3; ++m)
    {
        if (la > 0)
            ddAi0[m] = ((m == ci) ? a_over_g : 0.0) - ((m == ci) ? 1.0 : 0.0);
        if (lb > 0)
            ddAj0[m] = (m == cj) ? a_over_g : 0.0;
    }
    // The overlap polynomial also multiplies the product centre
    // in each first moment. Differentiate both with one Gaussian factor.
    const double overlap = dAi0 * dAj0 + (la && lb && ci == cj ? inv2g : 0.);
    s = S00 * overlap;
    for (int m = 0; m < 3; ++m)
        ds_dA[m] = dS00[m] * overlap + S00 * (ddAi0[m] * dAj0 + dAi0 * ddAj0[m]);
    for (int k = 0; k < 3; ++k)
    {
        const double left = la && ci == k ? inv2g : 0.;
        const double right = lb && cj == k ? inv2g : 0.;
        const double shift = left * dAj0 + right * dAi0;
        D[k] = P[k] * s + S00 * shift;
        for (int m = 0; m < 3; ++m)
        {
            dD_dA[k][m] = P[k] * ds_dA[m] + (k == m ? a_over_g * s : 0.) + dS00[m] * shift +
                          S00 * (left * ddAj0[m] + right * ddAi0[m]);
        }
    }
    static constexpr int kPack[6][2] = {{0, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}, {2, 2}};
    const int li = (la == 0) ? 0 : 1;
    const int lj = (lb == 0) ? 0 : 1;
    for (int k = 0; k < 6; ++k)
    {
        double v = 0;
        double dQk[3];
        cartesian_rr_grad(kPack[k][0], kPack[k][1], P, dS00, S00, dAi0, dAj0, ddAi0, ddAj0, li, lj, ci, cj, inv2g,
                          a_over_g, v, dQk);
        Q[k] = S00 * v;
        for (int m = 0; m < 3; ++m)
            dQ_dA[k][m] = dQk[m];
    }
}

void shell_sdq_grad(const Shell& si, const double Ai[3], int ui, const Shell& sj, const double Aj[3], int vj, double& s,
                    double ds_dAi[3], double D[3], double dD_dAi[3][3], double Q[6], double dQ_dAi[6][3])
{
    s = 0;
    ds_dAi[0] = ds_dAi[1] = ds_dAi[2] = 0;
    D[0] = D[1] = D[2] = 0;
    for (int k = 0; k < 3; ++k)
    {
        for (int m = 0; m < 3; ++m)
            dD_dAi[k][m] = 0;
    }
    for (int k = 0; k < 6; ++k)
    {
        Q[k] = 0;
        for (int m = 0; m < 3; ++m)
            dQ_dAi[k][m] = 0;
    }
    const int Li = (si.l == 0) ? 0 : (ui + 1);
    const int Lj = (sj.l == 0) ? 0 : (vj + 1);
    for (int p = 0; p < si.n_prim; ++p)
    {
        for (int q = 0; q < sj.n_prim; ++q)
        {
            double sp = 0;
            double dsp[3];
            double Dp[3];
            double dDp[3][3];
            double Qp[6];
            double dQp[6][3];
            double S00 = 0;
            double P[3];
            primitive_ss(si.alpha[p], sj.alpha[q], Ai, Aj, S00, P);
            if (S00 == 0)
                continue;
            primitive_sdq_grad(S00, P, si.alpha[p], Ai, Li, sj.alpha[q], Aj, Lj, sp, dsp, Dp, dDp, Qp, dQp);
            const double c = si.coeff[p] * sj.coeff[q];
            s += c * sp;
            for (int k = 0; k < 3; ++k)
            {
                ds_dAi[k] += c * dsp[k];
                D[k] += c * Dp[k];
                for (int m = 0; m < 3; ++m)
                    dD_dAi[k][m] += c * dDp[k][m];
            }
            for (int k = 0; k < 6; ++k)
            {
                Q[k] += c * Qp[k];
                for (int m = 0; m < 3; ++m)
                    dQ_dAi[k][m] += c * dQp[k][m];
            }
        }
    }
}

// Origin-shifted traceless quadrupole and d/dA. dR[α][m] = ∂R_α/∂A_m
// (identity if the CAMM owner is A, zero if it is B).
void origin_shift_quad_grad(const double Q[6], const double dQ[6][3], const double D[3], const double dD[3][3],
                            const double* R, const double dR[3][3], double s, const double ds[3], double tq[6],
                            double dtq[6][3])
{
    double qs[6];
    double dqs[6][3];
    qs[0] = Q[0] - 2.0 * R[0] * D[0] + R[0] * R[0] * s;
    qs[1] = Q[1] - R[0] * D[1] - R[1] * D[0] + R[0] * R[1] * s;
    qs[2] = Q[2] - 2.0 * R[1] * D[1] + R[1] * R[1] * s;
    qs[3] = Q[3] - R[0] * D[2] - R[2] * D[0] + R[0] * R[2] * s;
    qs[4] = Q[4] - R[1] * D[2] - R[2] * D[1] + R[1] * R[2] * s;
    qs[5] = Q[5] - 2.0 * R[2] * D[2] + R[2] * R[2] * s;
    for (int m = 0; m < 3; ++m)
    {
        dqs[0][m] =
            dQ[0][m] - 2.0 * (dR[0][m] * D[0] + R[0] * dD[0][m]) + 2.0 * R[0] * dR[0][m] * s + R[0] * R[0] * ds[m];
        dqs[1][m] = dQ[1][m] - dR[0][m] * D[1] - R[0] * dD[1][m] - dR[1][m] * D[0] - R[1] * dD[0][m] +
                    dR[0][m] * R[1] * s + R[0] * dR[1][m] * s + R[0] * R[1] * ds[m];
        dqs[2][m] =
            dQ[2][m] - 2.0 * (dR[1][m] * D[1] + R[1] * dD[1][m]) + 2.0 * R[1] * dR[1][m] * s + R[1] * R[1] * ds[m];
        dqs[3][m] = dQ[3][m] - dR[0][m] * D[2] - R[0] * dD[2][m] - dR[2][m] * D[0] - R[2] * dD[0][m] +
                    dR[0][m] * R[2] * s + R[0] * dR[2][m] * s + R[0] * R[2] * ds[m];
        dqs[4][m] = dQ[4][m] - dR[1][m] * D[2] - R[1] * dD[2][m] - dR[2][m] * D[1] - R[2] * dD[1][m] +
                    dR[1][m] * R[2] * s + R[1] * dR[2][m] * s + R[1] * R[2] * ds[m];
        dqs[5][m] =
            dQ[5][m] - 2.0 * (dR[2][m] * D[2] + R[2] * dD[2][m]) + 2.0 * R[2] * dR[2][m] * s + R[2] * R[2] * ds[m];
    }
    traceless_quad(qs, tq);
    for (int m = 0; m < 3; ++m)
    {
        const double dtr = 0.5 * (dqs[0][m] + dqs[2][m] + dqs[5][m]);
        dtq[0][m] = 1.5 * dqs[0][m] - dtr;
        dtq[1][m] = 1.5 * dqs[1][m];
        dtq[2][m] = 1.5 * dqs[2][m] - dtr;
        dtq[3][m] = 1.5 * dqs[3][m];
        dtq[4][m] = 1.5 * dqs[4][m];
        dtq[5][m] = 1.5 * dqs[5][m] - dtr;
    }
}

double dgamma_dr(double r, double gi, double gj)
{
    if (r < 1e-12)
        return 0;
    const double gam = 0.5 * (gi + gj);
    const double gexp = kGfn2Gexp;
    const double t = std::pow(r, gexp) + std::pow(gam, -gexp);
    return -std::pow(r, gexp - 1.0) / std::pow(t, 1.0 / gexp + 1.0);
}

/// v·Θ·v of a packed quadrupole.
double rthr(const std::array<double, 6>& t, const double v[3])
{
    return t[0] * v[0] * v[0] + 2.0 * t[1] * v[0] * v[1] + t[2] * v[1] * v[1] + 2.0 * t[3] * v[0] * v[2] +
           2.0 * t[4] * v[1] * v[2] + t[5] * v[2] * v[2];
}

/// o = Θ·v.
void thv(const std::array<double, 6>& t, const double v[3], double o[3])
{
    o[0] = t[0] * v[0] + t[1] * v[1] + t[3] * v[2];
    o[1] = t[1] * v[0] + t[2] * v[1] + t[4] * v[2];
    o[2] = t[3] * v[0] + t[4] * v[1] + t[5] * v[2];
}

double dot3(const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }

/// f_n(R) and its partial derivatives in R and R0.
void damp(double r, double rr0, double an, double& fn, double& dfdr, double& dfdr0)
{
    static_assert(kGfn2AesDmp3 == 3 && kGfn2AesDmp5 == 4);
    const double ratio = rr0 / r;
    const double square = ratio * ratio;
    const double xa = square * (an == 3 ? ratio : square);
    fn = 1.0 / (1.0 + 6.0 * xa);
    dfdr = 6.0 * an * fn * fn * xa / r;
    dfdr0 = -6.0 * an * fn * fn * xa / rr0;
}

void check_lapack(int info, const char* routine)
{
    if (info != 0)
        throw std::runtime_error(std::string("GFN2: ") + routine + " failed, info=" + std::to_string(info));
}

bool is_finite(double x) { return std::isfinite(x); }

int active_columns(std::span<const double> occupations)
{
    int count = static_cast<int>(occupations.size());
    while (count && occupations[static_cast<std::size_t>(count - 1)] == 0.)
        --count;
    return count;
}

void validate_spin_and_temperature(double scale, DftbBoundary boundary, double temperature)
{
    if (!std::isfinite(scale))
        throw std::invalid_argument("GFN2: spin_scale must be finite");
    if (boundary == DftbBoundary::lattice && scale != 0.)
        throw std::invalid_argument("GFN2 lattice requires zero spin_scale");
    if (!std::isfinite(temperature) || temperature < 0.)
        throw std::invalid_argument("GFN2: electronic temperature must be finite and nonnegative [K]");
    if (temperature > 0.1 && (boundary != DftbBoundary::cluster || scale != 0.))
        throw std::invalid_argument("GFN2: Fermi filling requires a molecule with zero spin_scale");
}

} // namespace

void GFN2::set_spin_polarization(double scale)
{
    validate_spin_and_temperature(scale, boundary_, electronic_temperature_);
    if (scale == spin_scale_)
        return;
    // The second orbital channel and the spin part of the mixer are sized at build.
    if (evaluation_ && (scale == 0.) != (spin_scale_ == 0.))
        throw std::logic_error("GFN2: destroy before switching between shared and spin-polarized orbitals");
    spin_scale_ = scale;
    clear_results_();
}

CPCMX::CPCMX(std::string_view solvent)
{
    if (solvent != "water" && solvent != "h2o")
        throw std::invalid_argument("CPCM-X: unavailable solvent, choose water");
}

void GFN2::set_electric_field(const std::array<double, 3>& field)
{
    if (!std::ranges::all_of(field, is_finite))
        throw std::invalid_argument("GFN2: electric field components must be finite");
    if (field == electric_field_)
        return;
    if (boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN2: a nonzero electric field requires cluster boundary");
    electric_field_ = field;
    clear_results_();
}

void GFN2::set_solvation(std::optional<Solvation> model)
{
    if (const auto* gbsa = model ? std::get_if<GBSA>(&*model) : nullptr)
    {
        if (!gbsa->solvent || *gbsa != GBSA{*gbsa->solvent})
            throw std::invalid_argument("GFN2: choose a fitted GBSA solvent by name without changing the parameters");
    }
    if (model == solvation_)
        return;
    if (boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN2: solvation requires cluster boundary");
    if (model && std::holds_alternative<CPCMX>(*model) && electronic_temperature_ > 0.1)
        throw std::invalid_argument("GFN2: CPCM-X requires integer occupations, use electronic_temperature=0 K");
    if (evaluation_)
        throw std::logic_error("GFN2: set solvation before build");
    solvation_ = std::move(model);
    reach_.reset();
    clear_results_();
}

void GFN2::prepare_cutoff_(const Frame& frame)
{
    reach_.reset();
    if (solvation_ && !uses_cpcmx_() && frame.nlocal() > 0)
    {
        clear_results_();
        reach_ = internal::molecular_cutoff(frame);
    }
}

ATV::electronic::EnergyResult GFN2::calc_energy(Frame& frame)
{
    prepare_cutoff_(frame);
    return Semiempirical::calc_energy(frame);
}

void GFN2::calc_forces(Frame& frame)
{
    prepare_cutoff_(frame);
    Semiempirical::calc_forces(frame);
}

void GFN2::require_molecular_moments_() const
{
    if (boundary_ != DftbBoundary::cluster)
        throw std::logic_error("GFN2: molecular moments require cluster boundary");
    if (last_charges().empty())
        throw std::logic_error("GFN2: call calc_energy or calc_forces before reading molecular moments");
}

std::array<double, 3> GFN2::last_dipole() const
{
    require_molecular_moments_();
    return molecular_dipole_;
}

std::array<double, 6> GFN2::last_quadrupole() const
{
    require_molecular_moments_();
    return molecular_quadrupole_;
}

struct GFN2::SolveOut
{
    double energy_eh = 0;
    double residual = 0;
    int iterations = 0;
    internal::Strain strain{};
    std::span<const Grad3> grad; // ∇E [Eh/Bohr]; empty unless want_grad
};

/// One evaluation: the geometry's basis and integrals, the SCC steps on the
/// buffers of the method, and the gradient.
///
/// Anisotropic electrostatics (AES) and anisotropic XC (AXC) of
/// GFN2-xTB (Bannwarth, Ehlert, Grimme, JCTC 15, 1652 (2019)).
///
/// Cumulative atomic multipoles of the density P (Mulliken split; the
/// operator is centred on the bra atom A of κ):
///   q_A = −Σ_{l∈A} Δn_l,   Δn_l = Σ_{κ∈l} (PS)_κκ − n⁰_l
///   μ_A = −Σ_{κ∈A} Σ_ν P_κν ⟨κ|r − R_A|ν⟩
///   Θ_A = −Σ_{κ∈A} Σ_ν P_κν ⟨κ|3/2 (r−R_A)⊗(r−R_A) − ½|r−R_A|²|ν⟩
/// Pair energy, R = R_A − R_B, g_n = f_n(R)/R^n:
///   E_AB = g3 (q_A μ_B − q_B μ_A)·R
///        + g5 [q_A R·Θ_B·R + q_B R·Θ_A·R + (μ_A·μ_B) R² − 3(μ_A·R)(μ_B·R)]
///   f_n = 1 / (1 + 6 (R0_AB/R)^{a_n}),  R0_AB = ½ (R0_A + R0_B),
///   R0_A = R_A^mp + (R_max − R_A^mp) / (1 + exp(−k (CN_A − N_A^v − Δ)))
/// AXC: Σ_A f^μ_A |μ_A|² + f^Θ_A Θ_A:Θ_A.
/// Θ is stored packed (xx, xy, yy, xz, yz, zz); derivatives with
/// respect to the packed components carry the factor 2 of the
/// symmetric off-diagonal pair.
struct GFN2::Evaluation
{
    GFN2& m;
    Evaluation(GFN2& method, const Frame& frame) : m(method), n_at(frame.nlocal()), Z(nat)
    {
        std::copy_n(frame.span(kAtom_atomic_number).data(), n_at, Z.begin());
    }
    int n_at;
    std::size_t nat = static_cast<std::size_t>(n_at);

    std::vector<const Gfn2ElementRow*> el = std::vector<const Gfn2ElementRow*>(nat);
    std::vector<int> ao0 = std::vector<int>(nat + 1, 0);
    std::vector<int> sh0 = std::vector<int>(nat + 1, 0);
    int n_ao = 0;
    int n_sh = 0;
    int& n_paired = m.n_paired_;
    int& n_occ = m.n_occ_;
    int n_virt = 0;
    const double width_eh =
        m.electronic_temperature_ > 0.1 ? m.electronic_temperature_ * internal::Gfn1Filling::reference_kb_eh : 0.;
    std::vector<double> occupations;
    std::array<std::vector<double>, 2> spin_occupations;
    double entropy = 0.;
    int active = 0;
    std::vector<std::array<double, 3>> xyz; ///< Positions [Bohr].
    std::vector<Shell> shells;
    std::vector<int> ao_shell;
    std::vector<int>& ao_atom = m.ao_atom_;
    std::vector<double> cn;
    std::vector<double> selfe;
    std::vector<double> hardness;
    std::vector<double> gam3;
    std::vector<double> n0sh;
    std::vector<double> gamma;
    /// Radii of the multipole damping and their slope in the coordination number.
    std::vector<double> r0;
    std::vector<double> dr0dcn;
    std::vector<int> Z;

    linalg::RealMatrix& S = m.overlap_;
    linalg::RealMatrix& H0 = m.core_;
    struct Channel
    {
        explicit Channel(linalg::RealMatrix& coefficients) : orbitals(coefficients) {}
        linalg::RealMatrix& orbitals;
        linalg::RealMatrix fock, reference;
        linalg::RealVector energies;
    };
    Channel alpha_channel{m.alpha_}, beta_channel{m.beta_};
    linalg::RealMatrix difference;
    std::vector<double> spin_shift;
    [[nodiscard]] bool polarized() const { return m.spin_scale_ != 0.; }
    double spin_energy(std::span<const double> populations);
    linalg::RealMatrix& P = m.density_;
    std::vector<std::array<double, 3>>& dip = m.dip_;
    std::vector<std::array<double, 6>>& quad = m.quad_;
    std::vector<double>& dn_in = m.dn_in_;
    std::vector<double>& dn = m.dn_;
    std::vector<double>& vsh = m.vsh_;
    Moments& mom_in = m.input_;
    Moments& mom = m.output_;
    std::vector<double>& vq = m.vq_;
    std::vector<std::array<double, 3>>& vmu = m.vmu_;
    std::vector<std::array<double, 6>>& vth = m.vth_;
    std::vector<double>& dEdq_d4 = m.dEdq_d4_;

    /// SCC input: Δn, μ, Θ and (for separate orbitals) shell magnetizations.
    std::vector<double> x_in;
    static constexpr double local_residual = 0.1;
    double previous = 1.0;
    double update_dispersion = 0.0;
    double refresh = 0.0;
    bool predicting = false;

    std::optional<internal::GfnBorn> solvent;
    scf::D4Result d4;
    std::vector<Grad3> g;
    std::vector<double> dEdcn;

    struct Multipole
    {
        Grad3 field{};
        std::array<double, 6> hessian{};
    };
    std::unique_ptr<internal::Conductor> conductor;
    bool screening = false;
    SolveOut converge(const LaunchContext& ctx);
    std::unique_ptr<internal::Gfn2Lattice> lattice{};
    std::unique_ptr<scf::internal::LatticeDispersion> dispersion{};
    std::vector<Multipole> tensors{};
    static constexpr std::size_t wave_block = 256;
    std::vector<std::array<std::complex<double>, wave_block>> phases;
    internal::Strain strain{};
    double rep = 0;

    void lattice_positions(const Frame& frame);
    void periodic_geometry();
    template <bool derivative>
    void electrostatics();
    template <bool derivative>
    void reciprocal_block(std::span<const internal::Wave> waves, bool first);
    double periodic_aes(const Moments& q);
    template <bool derivative>
    void far_field(int a, int b, const Grad3& delta);
    void integral_pair(int ish, int jsh, const double* Ai, const double* Aj, bool onsite);
    void band_pair(int a, int b, const double* Ai, const double* Aj, double weight);
    void scatter(int a, int b, const Grad3& r, const Grad3& dg, double weight);
    static std::size_t U(int i) { return static_cast<std::size_t>(i); }
    [[nodiscard]] std::size_t pair_index(int mu, int nu) const { return static_cast<std::size_t>(mu) * n_ao + nu; }

    double angstrom = 1., charge_scale = 1., force_scale = 1.;
    internal::ChargeMixer mixer{m.mix_beta(), 6};
    double tolerance = 0;
    internal::SccResidual criterion{previous, tolerance};
    std::optional<Runtime> local;
    std::optional<Runtime::ScopedFrame> binding;
    SccDriver scc;
    void prepare(const BuildContext& ctx, std::size_t nsh, std::size_t nbf);
    SolveOut run(const LaunchContext& ctx);
    void assign_basis();
    void coordination_numbers();
    void shell_parameters();
    void integrals();
    void coulomb_matrix();
    [[nodiscard]] double repulsion() const;
    /// E_AES + E_AXC and its partial derivatives in the multipoles.
    double aes_eval(const Moments& q);
    double add_field(const Moments& q);
    /// Shell populations Δn and multipoles of the density.
    void moments_of_density();
    void molecular_moments() const;
    /// Self-consistent D4: C6 scaled by the SCC charges q_A.
    scf::D4Result d4_of(const Moments& q, bool final);
    /// Shell potential ∂E/∂Δn_l of the isotropic terms.
    void shell_potential(const std::vector<double>& populations);
    void pack();
    void unpack();
    void build_fock();
    void factor_overlap();
    void diagonalize(Channel& channel, int columns);
    template <bool Reverse = false, class Contract>
    void tiles(Contract contract) const;
    void predict(Channel& channel, int occupied);
    void thermal_response();
    void shift(bool trial);
    void update_density();
    [[nodiscard]] double residual_of_step() const;
    void solve_density();
    double energy();
    void gradient();
    [[nodiscard]] std::vector<Grad3> coordination_gradient() const;
    void add_band_gradient();
    void add_multipole_gradient();
};

void GFN2::Evaluation::assign_basis()
{
    double n_elec = -static_cast<double>(m.charge_);
    for (int a = 0; a < n_at; ++a)
    {
        el[static_cast<std::size_t>(a)] = &element_row(Z[a]);
        const auto& e = *el[static_cast<std::size_t>(a)];
        for (int s = 0; s < e.n_shell; ++s)
            n_elec += e.refocc[s];
        ao0[static_cast<std::size_t>(a) + 1] = ao0[static_cast<std::size_t>(a)] + n_ao_of(e);
        sh0[static_cast<std::size_t>(a) + 1] = sh0[static_cast<std::size_t>(a)] + e.n_shell;
    }
    n_ao = ao0[nat];
    n_sh = sh0[nat];
    if (m.work_.empty() || vq.size() != static_cast<std::size_t>(n_at) ||
        S.shape()[0] != static_cast<std::size_t>(n_ao) || shells.size() != static_cast<std::size_t>(n_sh))
        throw std::logic_error("GFN2: rebuild after a basis size change");
    if (n_elec > 2.0 * n_ao)
        throw std::invalid_argument("GFN2: charge exceeds orbital capacity");
    if (!std::isfinite(n_elec) || n_elec < 0 || std::fabs(n_elec - std::round(n_elec)) > 1e-9)
        throw std::runtime_error("GFN2: charge must leave a nonnegative integer valence count");
    const BigInt electrons = std::llround(n_elec);
    const BigInt unpaired = m.multiplicity_ - 1;
    if (unpaired == 0 && electrons % 2 != 0)
        throw std::runtime_error("GFN2: odd valence count requires an even multiplicity");
    if (unpaired > electrons || unpaired > 2 * BigInt{n_ao} - electrons || (electrons - unpaired) % 2 != 0)
    {
        throw std::invalid_argument(
            "GFN2: choose a multiplicity compatible with the valence count and orbital capacity");
    }
    n_paired = static_cast<int>((electrons - unpaired) / 2);
    n_occ = n_paired + static_cast<int>(unpaired);
    n_virt = n_ao - n_occ;
    for (int i = 0; i < n_ao; ++i)
    {
        spin_occupations[0][U(i)] = i < n_occ ? 1. : 0.;
        spin_occupations[1][U(i)] = i < n_paired ? 1. : 0.;
        occupations[U(i)] = spin_occupations[0][U(i)] + spin_occupations[1][U(i)];
    }
    active = n_occ;

    for (int a = 0; a < n_at; ++a)
    {
        const auto& e = *el[static_cast<std::size_t>(a)];
        int ish = sh0[static_cast<std::size_t>(a)];
        int iao = ao0[static_cast<std::size_t>(a)];
        for (int s = 0; s < e.n_shell; ++s)
        {
            Shell sh;
            sh.atom = a;
            sh.l = e.l[s];
            sh.n_prim = e.n_prim[s];
            sh.ao0 = iao;
            sh.partner_begin = iao;
            sh.zeta = e.zeta[s];
            internal::basis::sto_ng(sh.n_prim, e.pqn[s], sh.l, sh.zeta, sh.alpha, sh.coeff);
            sh.min_alpha = *std::min_element(sh.alpha, sh.alpha + sh.n_prim);
            shells[static_cast<std::size_t>(ish)] = sh;
            const int nao = 2 * sh.l + 1;
            for (int u = 0; u < nao; ++u)
            {
                ao_shell[static_cast<std::size_t>(iao) + u] = ish;
                ao_atom[static_cast<std::size_t>(iao) + u] = a;
            }
            iao += nao;
            ++ish;
        }
    }
}

void GFN2::Evaluation::coordination_numbers()
{
    cn.assign(nat, 0.0);
    for (int a = 0; a < n_at; ++a)
    {
        const double rca = el[static_cast<std::size_t>(a)]->rcov * kBohr;
        for (int b = 0; b < n_at; ++b)
        {
            if (a == b)
                continue;
            double dv[3]{};
            const double r = internal::distance(xyz[a], xyz[b], dv);
            const double contact = rca + el[static_cast<std::size_t>(b)]->rcov * kBohr;
            cn[static_cast<std::size_t>(a)] += cn_count(r, contact);
        }
    }
}

void GFN2::Evaluation::shell_parameters()
{
    for (int a = 0; a < n_at; ++a)
    {
        const auto& e = *el[static_cast<std::size_t>(a)];
        const int is0 = sh0[static_cast<std::size_t>(a)];
        for (int s = 0; s < e.n_shell; ++s)
        {
            const int ish = is0 + s;
            selfe[static_cast<std::size_t>(ish)] =
                e.level[s] * kXtbEvInHartree - e.kcn[s] * kXtbEvInHartree * cn[static_cast<std::size_t>(a)];
            hardness[static_cast<std::size_t>(ish)] = e.hubbard * e.lgam[s];
            const double k3 = basis_data::kGfn2ThirdOrder[e.l[s]];
            gam3[static_cast<std::size_t>(ish)] = e.gam3 * k3;
            n0sh[static_cast<std::size_t>(ish)] = e.refocc[s];
        }
    }

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[U(a)];
        const double ex = std::exp(-kGfn2AesKexp * (cn[U(a)] - ea.mpvcn - kGfn2AesShift));
        r0[U(a)] = ea.mprad + (kGfn2AesRmax - ea.mprad) / (1.0 + ex);
        dr0dcn[U(a)] = (kGfn2AesRmax - ea.mprad) * kGfn2AesKexp * ex / ((1.0 + ex) * (1.0 + ex));
    }
}

void GFN2::Evaluation::integrals()
{
    S.fill(0.0);
    H0.fill(0.0);
    // A screened pair can have been nonzero at the preceding geometry.
    std::ranges::fill(dip, std::array<double, 3>{});
    std::ranges::fill(quad, std::array<double, 6>{});
    for (int a = 0; a < n_at; ++a)
    {
        const auto* ai = xyz[a].data();
        for (int i = sh0[a]; i < sh0[a + 1]; ++i)
        {
            for (int j = lattice ? sh0[a] : 0; j <= i; ++j)
            {
                integral_pair(i, j, ai, xyz[shells[j].atom].data(), shells[j].atom == a);
            }
        }
        if (lattice)
        {
            lattice->row(a, 30., [&](const internal::Image& image) {
                const int b = image.atom;
                const Grad3 zero{};
                for (int i = sh0[a]; i < sh0[a + 1]; ++i)
                {
                    for (int j = sh0[b]; j < std::min(i + 1, sh0[b + 1]); ++j)
                    {
                        integral_pair(i, j, image.r.data(), zero.data(), false);
                    }
                }
            });
        }
    }
}

void GFN2::Evaluation::integral_pair(int ish, int jsh, const double* Ai, const double* Aj, bool onsite)
{
    auto& si = shells[ish];
    auto& sj = shells[jsh];
    const int a = si.atom;
    const int b = sj.atom;
    const int nai = 2 * si.l + 1;
    const int naj = 2 * sj.l + 1;
    double r2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        const double d = Ai[k] - Aj[k];
        r2 += d * d;
    }
    if (si.vanishes_with(sj, r2) || (lattice && si.min_alpha * sj.min_alpha * r2 > 40 * (si.min_alpha + sj.min_alpha)))
        return;
    // Image rows can visit the partner shells in arbitrary order.
    // Keep gaps inside the interval for arbitrary atom orderings.
    si.partner_begin = std::min(si.partner_begin, sj.ao0);
    sj.partner_end = std::max(sj.partner_end, si.ao0 + nai);
    const double r = std::sqrt(r2);
    // Π(R) = Π_l (1 + k_poly,l (R / (R_A + R_B))^{1/2}).
    const double rr =
        (r > 1e-12)
            ? std::sqrt(r / (rpoly_of(*el[static_cast<std::size_t>(a)]) + rpoly_of(*el[static_cast<std::size_t>(b)])))
            : 0.0;
    const double shpi = 1.0 + el[U(a)]->shpoly[ish - sh0[U(a)]] * rr;
    const double shpj = 1.0 + el[U(b)]->shpoly[jsh - sh0[U(b)]] * rr;
    const double shpoly = shpi * shpj;
    const double zi = si.zeta;
    const double zj = sj.zeta;
    const double zij = std::pow(2.0 * std::sqrt(zi * zj) / (zi + zj), kGfn2Wexp);
    const double den = el[static_cast<std::size_t>(a)]->en - el[static_cast<std::size_t>(b)]->en;
    const double enp = 1.0 + kGfn2Enscale * den * den;
    const double hsc = zij * basis_data::kGfn2Coupling[si.l][sj.l] * enp;
    // On-site: ½(εi+εj) S, no k-scale.
    const double hij = 0.5 * (selfe[static_cast<std::size_t>(ish)] + selfe[static_cast<std::size_t>(jsh)]) *
                       (onsite ? 1.0 : hsc * shpoly);
    const bool has_d = si.l == 2 || sj.l == 2;
    using Block = internal::MultipoleBlock<false>;
    Block block;
    if (has_d)
        block.contract(si, Ai, sj, Aj, r2);
    for (int u = 0; u < nai; ++u)
    {
        for (int v = 0; v < (ish == jsh ? u + 1 : naj); ++v)
        {
            const int mu = si.ao0 + u;
            const int nu = sj.ao0 + v;
            double overlap = 0;
            Grad3 d{};
            std::array<double, 6> q{};
            if (has_d)
            {
                const auto& raw = block.ao[u][v];
                overlap = raw[Block::kOverlap];
                std::copy_n(raw.begin() + Block::kDipole, 3, d.begin());
                std::copy_n(raw.begin() + Block::kQuadrupole, 6, q.begin());
            }
            else
            {
                shell_ints(si, Ai, sj, Aj, u, v, overlap, d.data(), q.data());
            }
            S(mu, nu) += overlap;
            H0(mu, nu) += overlap * hij;
            S(nu, mu) = S(mu, nu);
            H0(nu, mu) = H0(mu, nu);
            const auto center = [&](std::size_t index, const double* origin) {
                double shifted[6];
                origin_shift_quad(q.data(), d.data(), origin, overlap, shifted);
                for (int k = 0; k < 3; ++k)
                {
                    dip[index][k] += d[k] - origin[k] * overlap;
                }
                for (int k = 0; k < 6; ++k)
                {
                    quad[index][k] += shifted[k];
                }
            };
            center(pair_index(mu, nu), Ai);
            if (mu != nu)
            {
                center(pair_index(nu, mu), Aj);
            }
        }
    }
}

void GFN2::Evaluation::coulomb_matrix()
{
    gamma.assign(static_cast<std::size_t>(n_sh) * n_sh, 0.0);
    for (int ish = 0; ish < n_sh; ++ish)
    {
        const int a = shells[static_cast<std::size_t>(ish)].atom;
        for (int jsh = 0; jsh < n_sh; ++jsh)
        {
            const int b = shells[static_cast<std::size_t>(jsh)].atom;
            const double gi = hardness[static_cast<std::size_t>(ish)];
            const double gj = hardness[static_cast<std::size_t>(jsh)];
            const double gam = 0.5 * (gi + gj);
            double r = 0;
            if (a != b)
            {
                double dv[3]{};
                r = internal::distance(xyz[a], xyz[b], dv);
            }
            const double gexp = kGfn2Gexp;
            double gij = 0.0;
            if (r < 1e-12)
            {
                gij = gam;
            }
            else
            {
                gij = 1.0 / std::pow(std::pow(r, gexp) + std::pow(gam, -gexp), 1.0 / gexp);
            }
            gamma[static_cast<std::size_t>(ish) * n_sh + static_cast<std::size_t>(jsh)] = gij;
        }
    }
}

double GFN2::Evaluation::repulsion() const
{
    double e = 0;
    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        for (int b = a + 1; b < n_at; ++b)
        {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            double dv[3]{};
            const double r = internal::distance(xyz[a], xyz[b], dv);
            if (r < 1e-12)
                continue;
            // kexp unless *both* partners have Z≤2 (then kexplight).
            const double kexp = (ea.z > 2 || eb.z > 2) ? kGfn2Kexp : kGfn2KexpLight;
            const double al = std::sqrt(ea.alpha_rep * eb.alpha_rep);
            const double zf = ea.zeff * eb.zeff;
            e += zf * std::exp(-al * std::pow(r, kexp)) / std::pow(r, kGfn2Rexp);
        }
    }
    return e;
}

double GFN2::Evaluation::aes_eval(const Moments& q)
{
    vq.assign(nat, 0.0);
    vmu.assign(nat, std::array<double, 3>{0, 0, 0});
    vth.assign(nat, std::array<double, 6>{0, 0, 0, 0, 0, 0});
    double e = 0;
    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[U(a)];
        const auto& mu = q.mu[U(a)];
        const auto& t = q.th[U(a)];
        e += ea.dkernel * dot3(mu.data(), mu.data());
        e += ea.qkernel *
             (t[0] * t[0] + 2.0 * t[1] * t[1] + t[2] * t[2] + 2.0 * t[3] * t[3] + 2.0 * t[4] * t[4] + t[5] * t[5]);
        for (int k = 0; k < 3; ++k)
            vmu[U(a)][U(k)] += 2.0 * ea.dkernel * mu[U(k)];
        const double tq[6] = {2.0, 4.0, 2.0, 4.0, 4.0, 2.0};
        for (int k = 0; k < 6; ++k)
            vth[U(a)][U(k)] += tq[k] * ea.qkernel * t[U(k)];
    }
    if (lattice)
        return e + periodic_aes(q);
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            const double R[3] = {xyz[U(a)][0] - xyz[U(b)][0], xyz[U(a)][1] - xyz[U(b)][1], xyz[U(a)][2] - xyz[U(b)][2]};
            const double r2 = dot3(R, R);
            const double r = std::sqrt(r2);
            const double rr0 = 0.5 * (r0[U(a)] + r0[U(b)]);
            double f3 = 0;
            double f5 = 0;
            double d1 = 0;
            double d2 = 0;
            damp(r, rr0, kGfn2AesDmp3, f3, d1, d2);
            damp(r, rr0, kGfn2AesDmp5, f5, d1, d2);
            const double g3 = f3 / (r2 * r);
            const double g5 = f5 / (r2 * r2 * r);
            const auto& ma = q.mu[U(a)];
            const auto& mb = q.mu[U(b)];
            const double qa = q.q[U(a)];
            const double qb = q.q[U(b)];
            const double mar = dot3(ma.data(), R);
            const double mbr = dot3(mb.data(), R);
            const double ta = rthr(q.th[U(a)], R);
            const double tb = rthr(q.th[U(b)], R);
            const double mab = dot3(ma.data(), mb.data());
            e += g3 * (qa * mbr - qb * mar) + g5 * ((qa * tb + qb * ta) + (mab * r2 - 3.0 * mar * mbr));
            vq[U(a)] += g3 * mbr + g5 * tb;
            vq[U(b)] += -g3 * mar + g5 * ta;
            for (int k = 0; k < 3; ++k)
            {
                vmu[U(a)][U(k)] += -g3 * qb * R[k] + g5 * (mb[U(k)] * r2 - 3.0 * R[k] * mbr);
                vmu[U(b)][U(k)] += g3 * qa * R[k] + g5 * (ma[U(k)] * r2 - 3.0 * R[k] * mar);
            }
            const double rr[6] = {R[0] * R[0],       2.0 * R[0] * R[1], R[1] * R[1],
                                  2.0 * R[0] * R[2], 2.0 * R[1] * R[2], R[2] * R[2]};
            for (int k = 0; k < 6; ++k)
            {
                vth[U(a)][U(k)] += g5 * qb * rr[k];
                vth[U(b)][U(k)] += g5 * qa * rr[k];
            }
        }
    }
    return e;
}

void GFN2::Evaluation::moments_of_density()
{
    auto spin = std::span(m.packed_).last(spin_shift.size());
    std::ranges::fill(spin, 0.);
    dn.assign(U(n_sh), 0.0);
    mom.q.assign(nat, 0.0);
    mom.mu.assign(nat, std::array<double, 3>{0, 0, 0});
    mom.th.assign(nat, std::array<double, 6>{0, 0, 0, 0, 0, 0});
    for (int mu = 0; mu < n_ao; ++mu)
    {
        const int a = ao_atom[U(mu)];
        double pop = 0;
        const Shell& shell = shells[U(ao_shell[U(mu)])];
        for (int nu = shell.partner_begin; nu < shell.partner_end; ++nu)
        {
            const double p = P(mu, nu);
            pop += p * S(mu, nu);
            for (int k = 0; k < 3; ++k)
                mom.mu[U(a)][U(k)] -= p * dip[pair_index(mu, nu)][U(k)];
            for (int k = 0; k < 6; ++k)
                mom.th[U(a)][U(k)] -= p * quad[pair_index(mu, nu)][U(k)];
        }
        dn[U(ao_shell[U(mu)])] += pop;
        if (polarized())
        {
            double magnetization = 0.;
            for (int nu = shell.partner_begin; nu < shell.partner_end; ++nu)
                magnetization += difference(mu, nu) * S(mu, nu);
            spin[U(ao_shell[U(mu)])] += magnetization;
        }
    }
    for (int ish = 0; ish < n_sh; ++ish)
    {
        dn[U(ish)] -= n0sh[U(ish)];
        mom.q[U(shells[U(ish)].atom)] -= dn[U(ish)];
    }
}

void GFN2::Evaluation::molecular_moments() const
{
    m.molecular_dipole_.fill(0.);
    m.molecular_quadrupole_.fill(0.);
    for (std::size_t a = 0; a < nat; ++a)
    {
        const auto& r = xyz[a];
        const auto& mu = mom.mu[a];
        for (std::size_t k = 0; k < r.size(); ++k)
            m.molecular_dipole_[k] += mom.q[a] * r[k] + mu[k];

        // From the atomic centre, the input origin lies at -R. Project only
        // q RR + R mu + mu R, since the local tensor is already traceless.
        constexpr double zero[6]{};
        const Grad3 origin{-r[0], -r[1], -r[2]};
        double shift[6];
        origin_shift_quad(zero, mu.data(), origin.data(), mom.q[a], shift);
        for (std::size_t k = 0; k < mom.th[a].size(); ++k)
            m.molecular_quadrupole_[k] += mom.th[a][k] + shift[k];
    }
}

scf::D4Result GFN2::Evaluation::d4_of(const Moments& q, bool final)
{
    if (dispersion)
    {
        scf::D4Result result;
        result.energy = dispersion->contract(q.q, dEdq_d4, final);
        return result;
    }
    return scf::internal::fixed_charge_dispersion(scf::internal::D4Reference::GFN2, Z, xyz, q.q, kGfn2D4S6, kGfn2D4S8,
                                                  kGfn2D4A1, kGfn2D4A2, final ? kGfn2D4S9 : 0., dEdq_d4);
}

/// Add the derivatives of −F·Σ(q_A R_A + μ_A) to the freshly computed
/// multipole potentials. The centered dipoles and overlap in build_fock
/// then give +F·⟨i|r|j⟩ without another integral matrix.
double GFN2::Evaluation::add_field(const Moments& q)
{
    const auto& field = m.electric_field_;
    if (field == std::array<double, 3>{})
        return 0.0;

    double e = 0;
    for (std::size_t a = 0; a < nat; ++a)
    {
        const double projection = dot3(field.data(), xyz[a].data());
        vq[a] -= projection;
        for (std::size_t k = 0; k < field.size(); ++k)
            vmu[a][k] -= field[k];
        e -= q.q[a] * projection + dot3(field.data(), q.mu[a].data());
    }
    return e;
}

void GFN2::Evaluation::shell_potential(const std::vector<double>& populations)
{
    vsh.assign(U(n_sh), 0.0);
    for (int ish = 0; ish < n_sh; ++ish)
    {
        double s = 0;
        for (int jsh = 0; jsh < n_sh; ++jsh)
            s += gamma[U(ish) * U(n_sh) + U(jsh)] * populations[U(jsh)];
        // E3 = ⅓ Σ Γ_l q_l³ in the shell charge q_l = −Δn_l.
        s -= gam3[U(ish)] * populations[U(ish)] * populations[U(ish)];
        // q_A = −Σ Δn_l ⇒ ∂E/∂Δn_l = −∂E/∂q_A (AES + D4 + field + solvation).
        s -= vq[U(shells[U(ish)].atom)];
        vsh[U(ish)] = s;
    }
}

void GFN2::Evaluation::pack()
{
    auto& x = m.packed_;
    for (int i = 0; i < n_sh; ++i)
        x[U(i)] = dn[U(i)];
    for (int a = 0; a < n_at; ++a)
    {
        for (int k = 0; k < 3; ++k)
            x[U(n_sh) + 3 * U(a) + U(k)] = mom.mu[U(a)][U(k)];
        for (int k = 0; k < 6; ++k)
            x[U(n_sh) + 3 * nat + 6 * U(a) + U(k)] = mom.th[U(a)][U(k)];
    }
}

void GFN2::Evaluation::unpack()
{
    dn_in.assign(x_in.begin(), x_in.begin() + n_sh);
    mom_in.q.assign(nat, 0.0);
    mom_in.mu.assign(nat, std::array<double, 3>{0, 0, 0});
    mom_in.th.assign(nat, std::array<double, 6>{0, 0, 0, 0, 0, 0});
    for (int ish = 0; ish < n_sh; ++ish)
        mom_in.q[U(shells[U(ish)].atom)] -= dn_in[U(ish)];
    for (int a = 0; a < n_at; ++a)
    {
        for (int k = 0; k < 3; ++k)
            mom_in.mu[U(a)][U(k)] = x_in[U(n_sh) + 3 * U(a) + U(k)];
        for (int k = 0; k < 6; ++k)
            mom_in.th[U(a)][U(k)] = x_in[U(n_sh) + 3 * nat + 6 * U(a) + U(k)];
    }
}

/// Only the on-site spin term depends on the density difference.
/// The packed vector ends with one Mulliken magnetization per shell.
double GFN2::Evaluation::spin_energy(std::span<const double> populations)
{
    const auto spin = populations.last(spin_shift.size());
    double result = 0.;
    for (std::size_t a = 0; a < nat; ++a)
    {
        const auto first = U(sh0[a]);
        const auto count = U(el[a]->n_shell);
        result += internal::gfn2_spin(*el[a], m.spin_scale_, spin.subspan(first, count),
                                      std::span(spin_shift).subspan(first, count));
    }
    return result;
}

/// Fock matrix F = ∂E/∂P (symmetrised) for the current potentials.
void GFN2::Evaluation::build_fock()
{
    // The previous eigensolve overwrote even the screened entries.
    auto& H = alpha_channel.fock;
    H.fill(0.0);
    if (polarized())
        beta_channel.fock.fill(0.);
    for (int mu = 0; mu < n_ao; ++mu)
    {
        const int a = ao_atom[U(mu)];
        const double va = vsh[U(ao_shell[U(mu)])];
        const Shell& shell = shells[U(ao_shell[U(mu)])];
        for (int nu = shell.partner_begin; nu <= mu; ++nu)
        {
            const int b = ao_atom[U(nu)];
            double h = 0.5 * S(mu, nu) * (va + vsh[U(ao_shell[U(nu)])]);
            double multipole = 0;
            for (int k = 0; k < 3; ++k)
            {
                multipole +=
                    vmu[U(a)][U(k)] * dip[pair_index(mu, nu)][U(k)] + vmu[U(b)][U(k)] * dip[pair_index(nu, mu)][U(k)];
            }
            for (int k = 0; k < 6; ++k)
            {
                multipole +=
                    vth[U(a)][U(k)] * quad[pair_index(mu, nu)][U(k)] + vth[U(b)][U(k)] * quad[pair_index(nu, mu)][U(k)];
            }
            const double common = H0(mu, nu) + (h - 0.5 * multipole);
            double split = 0.;
            if (polarized())
            {
                split = 0.5 * S(mu, nu) * (spin_shift[U(ao_shell[U(mu)])] + spin_shift[U(ao_shell[U(nu)])]);
                beta_channel.fock(mu, nu) = beta_channel.fock(nu, mu) = common - split;
            }
            H(mu, nu) = H(nu, mu) = common + split;
        }
    }
}

/// S = L Lᵀ stays fixed throughout this SCC solve. Refresh it on each
/// launch because the geometry can change even at fixed basis size.
void GFN2::Evaluation::factor_overlap()
{
    if (!std::all_of(S.data(), S.data() + S.size(), is_finite))
        throw std::invalid_argument("GFN2: non-finite overlap");
    double* const factor = m.cholesky_.data();
    std::copy_n(S.data(), S.size(), factor);
    int info = 0;
    dpotrf_("L", &n_ao, factor, &n_ao, &info);
    check_lapack(info, "dpotrf");
}

void GFN2::Evaluation::diagonalize(Channel& channel, int columns)
{
    auto& H = channel.fock;
    auto& Cmat = channel.orbitals;
    auto& eps_mo = channel.energies;
    int info = 0;
    const int lwork = static_cast<int>(m.work_.size());
    const int liwork = static_cast<int>(m.iwork_.size());
    const double one = 1.0;
    const auto& L = m.cholesky_;
    using linalg::internal::gemm;
    if (!std::all_of(H.data(), H.data() + H.size(), is_finite))
        throw std::invalid_argument("GFN2: non-finite Fock matrix");
    // Reduce to L^-1 H L^-T by forward substitution on rows, then columns.
    // Cholesky fill cannot precede the first nonzero in a row: for j < lo,
    // S_ij and all earlier L_ik in the recurrence vanish. Keep every entry
    // from lo to the diagonal, including fill. With mean tile envelope w,
    // each solve costs O(n_ao² w), even when a few rows span the full basis.
    tiles([&](int i, int rows, int lo, int) {
        if (lo < i)
            gemm('N', 'N', rows, n_ao, i - lo, -1., &L(i, lo), n_ao, &H(lo, 0), n_ao, 1., &H(i, 0), n_ao);
        dtrsm_("L", "L", "N", "N", &rows, &n_ao, &one, &L(i, i), &n_ao, &H(i, 0), &n_ao);
    });
    tiles([&](int i, int rows, int lo, int) {
        if (lo < i)
            gemm('N', 'T', n_ao, rows, i - lo, -1., &H(0, lo), n_ao, &L(i, lo), n_ao, 1., &H(0, i), n_ao);
        dtrsm_("R", "L", "T", "N", &n_ao, &rows, &one, &L(i, i), &n_ao, &H(0, i), &n_ao);
    });
    dsytrd_("L", &n_ao, H.data(), &n_ao, eps_mo.data(), m.off_diagonal_.data(), m.reflectors_.data(), m.work_.data(),
            &lwork, &info);
    check_lapack(info, "dsytrd");
    dstedc_("I", &n_ao, eps_mo.data(), m.off_diagonal_.data(), Cmat.data(), &n_ao, m.work_.data(), &lwork,
            m.iwork_.data(), &liwork, &info);
    check_lapack(info, "dstedc");
    if (!std::ranges::all_of(eps_mo, is_finite))
        throw std::runtime_error("GFN2: non-finite eigenvalue");
    if (width_eh > 0.)
    {
        const std::span<const double> levels{eps_mo.data(), eps_mo.size()};
        auto& [alpha, beta] = spin_occupations;
        entropy = internal::Gfn1Filling::channel(levels, width_eh, n_occ, 1, alpha);
        if (n_paired == n_occ)
        {
            beta = alpha;
            entropy *= 2.;
        }
        else
        {
            entropy += internal::Gfn1Filling::channel(levels, width_eh, n_paired, 1, beta);
        }
        for (int i = 0; i < n_ao; ++i)
            occupations[U(i)] = alpha[U(i)] + beta[U(i)];
        active = active_columns(occupations);
        columns = std::max(columns, active);
    }
    if (columns == 0)
        return;
    dormtr_("L", "L", "N", &n_ao, &columns, H.data(), &n_ao, m.reflectors_.data(), Cmat.data(), &n_ao, m.work_.data(),
            &lwork, &info);
    check_lapack(info, "dormtr");
    // Solve Lᵀ C = Q in reverse, scattering each solved block to earlier rows.
    tiles<true>([&](int i, int rows, int lo, int) {
        dtrsm_("L", "L", "T", "N", &rows, &columns, &one, &L(i, i), &n_ao, &Cmat(i, 0), &n_ao);
        if (lo < i)
            gemm('T', 'N', i - lo, columns, rows, -1., &L(i, lo), n_ao, &Cmat(i, 0), n_ao, 1., &Cmat(lo, 0), n_ao);
    });
}

/// Each tile spans the union of its shells' partner intervals. Outside
/// the tile the integrals and their gradients vanish, so neither P nor
/// W is needed there. A tile of r rows and width w costs O(r w n_occ).
template <bool Reverse, class Contract>
void GFN2::Evaluation::tiles(Contract contract) const
{
    constexpr int rows = 96;
    const int last = (n_ao - 1) / rows * rows;
    for (int offset = 0; offset < n_ao; offset += rows)
    {
        const int i = Reverse ? last - offset : offset;
        const int count = std::min(rows, n_ao - i);
        int lo = n_ao;
        int hi = 0;
        for (int j = i; j < i + count; ++j)
        {
            const auto& sh = shells[U(ao_shell[U(j)])];
            lo = std::min(lo, sh.partner_begin);
            hi = std::max(hi, sh.partner_end);
        }
        contract(i, count, lo, hi - lo);
    }
}

/// First-order orbital rotation K_ji = c_jᵀ ΔH c_i / (ε_i − ε_j).
/// K is antisymmetric, so δP_ji = (f_i − f_j) K_ji in the reference
/// orbital basis. Equal occupations cancel even within a degenerate band.
/// Besides occupied-to-virtual mixing, rotate pairs into singles and
/// singles back into pairs, using the same ΔH C_occ in P. The extra work
/// for b pairs and u singles is O(n_ao b u), reusing the LAPACK workspace.
void GFN2::Evaluation::predict(Channel& channel, int occupied)
{
    auto& H = channel.fock;
    const auto& Cmat = channel.orbitals;
    const auto& eps_mo = channel.energies;
    using linalg::internal::gemm;
    for (std::size_t i = 0; i < H.size(); ++i)
        H.data()[i] -= channel.reference.data()[i];
    const double* occ = Cmat.data();
    double* rotation = m.work_.data();
    tiles([&](int i, int rows, int lo, int width) {
        gemm('N', 'N', rows, occupied, width, 1., &H(i, lo), n_ao, occ + lo, n_ao, 0., P.data() + i, n_ao);
    });
    if (width_eh > 0.)
    {
        thermal_response();
        return;
    }
    // Apply each block to H using only unchanged columns of Cmat.
    std::copy_n(occ, U(occupied) * U(n_ao), H.data());
    const auto rotate = [&](int first, int count, int columns) {
        const double* target = occ + U(first) * U(n_ao);
        gemm('T', 'N', count, columns, n_ao, 1., target, n_ao, P.data(), n_ao, 0., rotation, count);
        for (int i = 0; i < columns; ++i)
        {
            for (int a = 0; a < count; ++a)
                rotation[U(i) * U(count) + U(a)] /= eps_mo(i) - eps_mo(first + a);
        }
        gemm('N', 'N', n_ao, columns, count, 1., target, n_ao, rotation, count, 1., H.data(), n_ao);
    };
    if (occupied < n_ao)
        rotate(occupied, n_ao - occupied, occupied);
    // Each separate channel has unit occupations.
    if (polarized())
        return;
    const int singles = occupied - n_paired;
    if (n_paired > 0 && singles > 0)
    {
        rotate(n_paired, singles, n_paired);
        gemm('N', 'T', n_ao, singles, n_paired, -1., occ, n_ao, rotation, singles, 1., H.data() + U(n_paired) * U(n_ao),
             n_ao);
    }
}

/// Linear response of the Fermi matrix at fixed electron count.
/// In the orbital basis δP_ij = f[ε_i,ε_j] (δH_ij − δμ δ_ij), with the
/// derivative replacing the divided difference at degeneracy. The trace
/// constraint fixes δμ. Only a trial uses this density, never the gradient.
void GFN2::Evaluation::thermal_response()
{
    const auto& C = alpha_channel.orbitals;
    const auto& eps = alpha_channel.energies;
    auto& H = alpha_channel.fock;
    double* lower = m.work_.data();
    const auto slope = [&](std::size_t spin, int i) {
        const double f = spin_occupations[spin][U(i)];
        return -f * (1. - f) / width_eh;
    };
    // P holds ΔH C. Project just the lower triangle in column panels.
    constexpr int panel = 128;
    std::array<double, 2> trace{};
    std::array<double, 2> susceptibility{};
    for (int j = 0; j < n_ao; j += panel)
    {
        const int count = std::min(n_ao - j, panel);
        linalg::internal::gemm('T', 'N', n_ao - j, count, n_ao, 1., &C(0, j), n_ao, &P(0, j), n_ao, 0.,
                               lower + U(j) * U(n_ao + 1), n_ao);
        for (int k = j; k < j + count; ++k)
        {
            double* column = lower + U(k) * U(n_ao);
            for (std::size_t spin = 0; spin < 2; ++spin)
            {
                const double df = slope(spin, k);
                trace[spin] += df * column[k];
                susceptibility[spin] += df;
            }
            for (int i = k + 1; i < n_ao; ++i)
            {
                const double gap = eps(i) - eps(k);
                column[i] *= gap < 1e-6 * width_eh ? 0.5 * (slope(0, k) + slope(1, k) + slope(0, i) + slope(1, i))
                                                   : (occupations[U(i)] - occupations[U(k)]) / gap;
            }
        }
    }
    // Each spin has its own chemical potential. A full or empty channel has zero response.
    std::array<double, 2> shifts{};
    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        if (susceptibility[spin] != 0.)
            shifts[spin] = trace[spin] / susceptibility[spin];
    }
    // Store half the diagonal so C L Cᵀ plus its transpose gives P + δP.
    for (int i = 0; i < n_ao; ++i)
    {
        double& diag = lower[U(i) * U(n_ao + 1)];
        diag = 0.5 * (occupations[U(i)] + slope(0, i) * (diag - shifts[0]) + slope(1, i) * (diag - shifts[1]));
    }
    std::copy_n(C.data(), C.size(), H.data());
    const double one = 1.;
    dtrmm_("R", "L", "N", "N", &n_ao, &n_ao, &one, lower, &n_ao, H.data(), &n_ao);
}

/// Refresh the dispersion shift at least once per decade of residual
/// reduction so the predictor does not converge to stale charges. Every
/// diagonalization includes the charge response at its own SCC input.
void GFN2::Evaluation::shift(bool trial)
{
    aes_eval(mom_in);
    add_field(mom_in);
    if (solvent)
        solvent->add_potential(mom_in.q, vq);
    else if (screening)
        conductor->polarize(mom_in.q, vq);
    if (!trial || previous <= update_dispersion)
    {
        d4_of(mom_in, false); // neutral ATM has zero charge derivative
        update_dispersion = 0.1 * previous;
    }
    for (int a = 0; a < n_at; ++a)
        vq[U(a)] += dEdq_d4[U(a)];
    shell_potential(dn_in);
    if (polarized())
        spin_energy(x_in);
    build_fock();
}

/// P = C diag(f) Cᵀ. Both spin populations
/// contribute to the same shell populations and multipoles.
void GFN2::Evaluation::update_density()
{
    using linalg::internal::gemm;
    const double* c = predicting ? alpha_channel.fock.data() : alpha_channel.orbitals.data();
    const int singles = n_occ - n_paired;
    if (width_eh > 0. && !predicting)
    {
        for (int o = 0; o < active; ++o)
        {
            const double weight = std::sqrt(occupations[U(o)]);
            for (int mu = 0; mu < n_ao; ++mu)
                alpha_channel.fock(mu, o) = weight * alpha_channel.orbitals(mu, o);
        }
        c = alpha_channel.fock.data();
    }
    tiles([&](int i, int rows, int lo, int width) {
        if (polarized())
        {
            // Form Pα and Pβ only where the overlap or its derivatives survive.
            const double* d = predicting ? beta_channel.fock.data() : beta_channel.orbitals.data();
            gemm('N', 'T', rows, width, n_occ, 1., c + i, n_ao, c + lo, n_ao, 0., &P(i, lo), n_ao);
            gemm('N', 'T', rows, width, n_paired, 1., d + i, n_ao, d + lo, n_ao, 0., &difference(i, lo), n_ao);
            for (int col = lo; col < lo + width; ++col)
            {
                for (int row = i; row < i + rows; ++row)
                {
                    const double a = P(row, col);
                    const double b = difference(row, col);
                    P(row, col) = a + b;
                    difference(row, col) = a - b;
                }
            }
            return;
        }
        if (width_eh > 0.)
        {
            if (predicting)
            {
                const auto* orbitals = alpha_channel.orbitals.data();
                gemm('N', 'T', rows, width, active, 1., c + i, n_ao, orbitals + lo, n_ao, 0., &P(i, lo), n_ao);
                gemm('N', 'T', rows, width, active, 1., orbitals + i, n_ao, c + lo, n_ao, 1., &P(i, lo), n_ao);
            }
            else
            {
                gemm('N', 'T', rows, width, active, 1., c + i, n_ao, c + lo, n_ao, 0., &P(i, lo), n_ao);
            }
            return;
        }
        if (n_paired || !singles)
            gemm('N', 'T', rows, width, n_paired, 2., c + i, n_ao, c + lo, n_ao, 0., &P(i, lo), n_ao);
        if (singles)
        {
            const double* single = c + U(n_paired) * U(n_ao);
            gemm('N', 'T', rows, width, singles, 1., single + i, n_ao, single + lo, n_ao, n_paired ? 1. : 0., &P(i, lo),
                 n_ao);
        }
    });
    moments_of_density();
    pack();
}

double GFN2::Evaluation::residual_of_step() const
{
    double residual = 0;
    for (std::size_t i = 0; i < x_in.size(); ++i)
    {
        const double delta = std::abs(m.packed_[i] - x_in[i]);
        if (!std::isfinite(delta))
            throw std::runtime_error("GFN2: non-finite SCC residual");
        residual = std::max(residual, delta);
    }
    return residual;
}

/// Density at the current SCC input, from the predictor or a diagonalization.
void GFN2::Evaluation::solve_density()
{
    for (;;)
    {
        const bool split = n_paired > 0 && n_paired < n_occ;
        const bool reference = !predicting && previous < local_residual && n_occ > 0 && (n_virt > 0 || split);
        if (predicting)
        {
            predict(alpha_channel, width_eh > 0. ? n_ao : n_occ);
            if (polarized() && n_paired)
                predict(beta_channel, n_paired);
        }
        else
        {
            if (reference)
            {
                std::copy_n(alpha_channel.fock.data(), alpha_channel.fock.size(), alpha_channel.reference.data());
                if (polarized())
                    std::copy_n(beta_channel.fock.data(), beta_channel.fock.size(), beta_channel.reference.data());
            }
            diagonalize(alpha_channel, reference ? n_ao : n_occ);
            if (polarized() && n_paired)
            {
                const int columns = reference ? n_ao : n_paired;
                if (std::ranges::all_of(spin_shift, [](double x) { return x == 0.; }))
                {
                    std::copy_n(alpha_channel.orbitals.data(), U(columns) * U(n_ao), beta_channel.orbitals.data());
                    std::copy_n(alpha_channel.energies.data(), n_ao, beta_channel.energies.data());
                }
                else
                {
                    diagonalize(beta_channel, columns);
                }
            }
        }
        update_density();
        const double residual = residual_of_step();
        // Refresh at quadratic error scale or if the predictor
        // leaves its local regime. Recheck the same SCC input.
        if (predicting && (residual <= refresh || residual > 2 * previous))
        {
            predicting = false;
            shift(false);
            continue;
        }
        // Only unequal occupations require a gap (Hartree).
        const auto separated = [&](const Channel& channel, int i) {
            return i == 0 || i == n_ao || channel.energies(i) - channel.energies(i - 1) > 0.01;
        };
        if (reference && (width_eh > 0. || (separated(alpha_channel, n_occ) &&
                                            separated(polarized() ? beta_channel : alpha_channel, n_paired))))
        {
            refresh = std::max(m.tol(), residual * residual);
            predicting = residual < local_residual;
        }
        previous = residual;
        break;
    }
}

/// Energy [Eh] and potentials of the converged density.
double GFN2::Evaluation::energy()
{
    const double e_aes = aes_eval(mom);
    const double e_field = add_field(mom);
    const double solvation = solvent ? solvent->add_potential(mom.q, vq) : 0.;
    m.solvation_ev_ = solvation * units::kHartreeInEv;
    d4 = d4_of(mom, true);
    for (int a = 0; a < n_at; ++a)
        vq[U(a)] += dEdq_d4[U(a)];
    shell_potential(dn);
    double e_h0 = 0;
    for (int mu = 0; mu < n_ao; ++mu)
    {
        const Shell& shell = shells[U(ao_shell[U(mu)])];
        for (int nu = shell.partner_begin; nu < shell.partner_end; ++nu)
            e_h0 += P(mu, nu) * H0(mu, nu);
    }
    double e_ies = 0;
    double e3 = 0;
    for (int ish = 0; ish < n_sh; ++ish)
    {
        for (int jsh = 0; jsh < n_sh; ++jsh)
            e_ies += 0.5 * dn[U(ish)] * gamma[U(ish) * U(n_sh) + U(jsh)] * dn[U(jsh)];
        e3 -= dn[U(ish)] * dn[U(ish)] * dn[U(ish)] * gam3[U(ish)] / 3.0;
    }
    const double e_rep = lattice ? rep : repulsion();

    return e_h0 + e_ies + e3 + e_rep + d4.energy + e_aes + e_field + solvation +
           (polarized() ? spin_energy(m.packed_) : 0.);
}

/// ∂CN_c/∂R_moved, stored at [moved * n_at + c].
std::vector<Grad3> GFN2::Evaluation::coordination_gradient() const
{
    std::vector<Grad3> dcndr(nat * nat, Grad3{0, 0, 0});
    for (int a = 0; a < n_at; ++a)
    {
        const double rca = el[U(a)]->rcov * kBohr;
        for (int b = 0; b < a; ++b)
        {
            const double rcb = el[U(b)]->rcov * kBohr;
            double dv[3]{};
            const double r = internal::distance(xyz[a], xyz[b], dv);
            if (r < 1e-12)
                continue;
            const double dc = dcn_count_dr(r, rca + rcb) / r;
            for (int k = 0; k < 3; ++k)
            {
                dcndr[U(a) * nat + U(a)][U(k)] += dv[k] * dc;
                dcndr[U(b) * nat + U(a)][U(k)] -= dv[k] * dc;
                dcndr[U(a) * nat + U(b)][U(k)] += dv[k] * dc;
                dcndr[U(b) * nat + U(b)][U(k)] -= dv[k] * dc;
            }
        }
    }
    return dcndr;
}

/// Overlap, H⁰, anisotropic potential, Coulomb and repulsion terms at fixed P.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel contracts every AO derivative of the pair
void GFN2::Evaluation::add_band_gradient()
{
    // On-site self-energy CN shift: Σ_{κ∈l} P_κκ ∂h_l/∂CN.
    for (int ish = 0; ish < n_sh; ++ish)
    {
        const Shell& sh = shells[U(ish)];
        const auto& e = *el[U(sh.atom)];
        const int s = ish - sh0[U(sh.atom)];
        double pop = 0;
        for (int u = 0; u < 2 * sh.l + 1; ++u)
        {
            pop += P(sh.ao0 + u, sh.ao0 + u);
        }
        dEdcn[U(sh.atom)] += -e.kcn[s] * kXtbEvInHartree * pop;
    }

    for (int a = 0; a < n_at; ++a)
    {
        if (lattice)
        {
            const Grad3 zero{};
            lattice->row(a, 30., [&](const internal::Image& image) {
                band_pair(a, image.atom, image.r.data(), zero.data(), internal::Gfn2Lattice::weight(a, image.atom));
            });
        }
        else
        {
            for (int b = 0; b < a; ++b)
            {
                band_pair(a, b, xyz[a].data(), xyz[b].data(), 1.);
            }
        }
    }
}

void GFN2::Evaluation::scatter(int a, int b, const Grad3& r, const Grad3& dg, double weight)
{
    for (int k = 0; k < 3; ++k)
    {
        g[a][k] += weight * dg[k];
        g[b][k] -= weight * dg[k];
    }
    if (lattice)
        internal::add_dyad(strain, dg, r, weight);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): contract all derivatives of one shell block together
void GFN2::Evaluation::band_pair(int a, int b, const double* Ai, const double* Aj, double weight)
{
    const auto& W = m.core_;
    const auto& ea = *el[a];
    const auto& eb = *el[b];
    const int is0 = sh0[a];
    const int js0 = sh0[b];
    const Grad3 vec = {Ai[0] - Aj[0], Ai[1] - Aj[1], Ai[2] - Aj[2]};
    const double r2 = dot3(vec.data(), vec.data());
    if (r2 < 1e-16)
        return;
    const double r = std::sqrt(r2);
    const double rr = std::sqrt(r / (rpoly_of(ea) + rpoly_of(eb)));
    const double den = ea.en - eb.en;
    const double enp = 1.0 + kGfn2Enscale * den * den;

    Grad3 dG{0, 0, 0};
    double dcni = 0;
    double dcnj = 0;
    for (int sa = 0; sa < ea.n_shell; ++sa)
    {
        const int ish = is0 + sa;
        const Shell& si = shells[U(ish)];
        const double kpi = ea.shpoly[sa];
        const double shpi = 1.0 + kpi * rr;
        for (int sb = 0; sb < eb.n_shell; ++sb)
        {
            const int jsh = js0 + sb;
            const Shell& sj = shells[U(jsh)];
            if (si.vanishes_with(sj, r2) ||
                (lattice && si.min_alpha * sj.min_alpha * r2 > 40 * (si.min_alpha + sj.min_alpha)))
                continue;
            const double kpj = eb.shpoly[sb];
            const double shpj = 1.0 + kpj * rr;
            const double shpoly = shpi * shpj;
            const double zij = std::pow(2.0 * std::sqrt(si.zeta * sj.zeta) / (si.zeta + sj.zeta), kGfn2Wexp);
            const double scale = zij * basis_data::kGfn2Coupling[si.l][sj.l] * enp;
            const double hs = scale * shpoly;
            const double level = 0.5 * (selfe[U(ish)] + selfe[U(jsh)]) * scale;
            const double hij = level * shpoly;
            // Differentiate the product directly, including at its zeros.
            const double dh = level * (kpi * shpj + kpj * shpi) * 0.5 * rr / r2;
            const bool has_d = si.l == 2 || sj.l == 2;
            using Block = internal::MultipoleBlock<true>;
            Block block;
            if (has_d)
                block.contract(si, Ai, sj, Aj, r2);
            const double dsed_i = -ea.kcn[sa] * kXtbEvInHartree * hs;
            const double dsed_j = -eb.kcn[sb] * kXtbEvInHartree * hs;
            const double vscale = 0.5 * (vsh[U(ish)] + vsh[U(jsh)]);
            for (int u = 0; u < 2 * si.l + 1; ++u)
            {
                const int mu = si.ao0 + u;
                for (int v = 0; v < 2 * sj.l + 1; ++v)
                {
                    const int nu = sj.ao0 + v;
                    double sij = 0;
                    double ds[3];
                    double Dip[3];
                    double dDip[3][3];
                    double Qint[6];
                    double dQint[6][3];
                    if (has_d)
                    {
                        const auto& raw = block.ao[u][v];
                        sij = raw[Block::kOverlap];
                        std::copy_n(raw.begin() + Block::kDipole, 3, Dip);
                        std::copy_n(raw.begin() + Block::kQuadrupole, 6, Qint);
                        std::copy_n(raw.begin() + Block::derivative_offset(Block::kOverlap), 3, ds);
                        for (int k = 0; k < 3; ++k)
                            std::copy_n(raw.begin() + Block::derivative_offset(Block::kDipole + k), 3, dDip[k]);
                        for (int k = 0; k < 6; ++k)
                        {
                            std::copy_n(raw.begin() + Block::derivative_offset(Block::kQuadrupole + k), 3, dQint[k]);
                        }
                    }
                    else
                    {
                        shell_sdq_grad(si, Ai, u, sj, Aj, v, sij, ds, Dip, dDip, Qint, dQint);
                    }
                    const double pij = P(mu, nu);
                    double sval = 2.0 * (pij * (hij + vscale) - W(mu, nu));
                    // The two symmetric off-site entries cancel the half in the spin potential.
                    if (polarized())
                        sval += difference(mu, nu) * (spin_shift[U(ish)] + spin_shift[U(jsh)]);
                    const double dRa[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                    const double dRb[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                    double tq[6];
                    double dtqA[6][3];
                    double dtqB[6][3];
                    origin_shift_quad_grad(Qint, dQint, Dip, dDip, Ai, dRa, sij, ds, tq, dtqA);
                    origin_shift_quad_grad(Qint, dQint, Dip, dDip, Aj, dRb, sij, ds, tq, dtqB);
                    for (int k = 0; k < 3; ++k)
                    {
                        double gk = sval * ds[k] + 2.0 * pij * sij * dh * vec[k];
                        // μ_a ∋ −P d(a), μ_b ∋ −P d(b); d(X)=D−R_X S.
                        double dm = 0;
                        for (int al = 0; al < 3; ++al)
                        {
                            const double dDa = dDip[al][k] - ((al == k) ? sij : 0.0) - Ai[al] * ds[k];
                            const double dDb = dDip[al][k] - Aj[al] * ds[k];
                            dm += vmu[U(a)][U(al)] * dDa + vmu[U(b)][U(al)] * dDb;
                        }
                        for (int c = 0; c < 6; ++c)
                            dm += vth[U(a)][U(c)] * dtqA[c][k] + vth[U(b)][U(c)] * dtqB[c][k];
                        gk -= pij * dm;
                        dG[U(k)] += gk;
                    }
                    dcni += dsed_i * pij * sij;
                    dcnj += dsed_j * pij * sij;
                }
            }
        }
    }

    double dEies_dr = 0;
    if (!lattice)
    {
        for (int sa = 0; sa < ea.n_shell; ++sa)
        {
            for (int sb = 0; sb < eb.n_shell; ++sb)
            {
                dEies_dr +=
                    dn[U(is0 + sa)] * dn[U(js0 + sb)] * dgamma_dr(r, hardness[U(is0 + sa)], hardness[U(js0 + sb)]);
            }
        }
    }
    const double kexp = (ea.z > 2 || eb.z > 2) ? kGfn2Kexp : kGfn2KexpLight;
    const double al = std::sqrt(ea.alpha_rep * eb.alpha_rep);
    const double erep = ea.zeff * eb.zeff * std::exp(-al * std::pow(r, kexp)) / std::pow(r, kGfn2Rexp);
    const double dErep_dr = erep * (-al * kexp * std::pow(r, kexp - 1.0) - kGfn2Rexp / r);
    for (int k = 0; k < 3; ++k)
    {
        dG[U(k)] += (dEies_dr + dErep_dr) * vec[k] / r;
    }

    dEdcn[a] += weight * dcni;
    dEdcn[b] += weight * dcnj;
    scatter(a, b, vec, dG, weight);
}

/// Geometry dependence of the multipole energy at frozen multipoles.
void GFN2::Evaluation::add_multipole_gradient()
{
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            const double R[3] = {xyz[U(a)][0] - xyz[U(b)][0], xyz[U(a)][1] - xyz[U(b)][1], xyz[U(a)][2] - xyz[U(b)][2]};
            const double r2 = dot3(R, R);
            const double r = std::sqrt(r2);
            const double rr0 = 0.5 * (r0[U(a)] + r0[U(b)]);
            double f3 = 0;
            double df3 = 0;
            double df3r0 = 0;
            double f5 = 0;
            double df5 = 0;
            double df5r0 = 0;
            damp(r, rr0, kGfn2AesDmp3, f3, df3, df3r0);
            damp(r, rr0, kGfn2AesDmp5, f5, df5, df5r0);
            const double r3 = r2 * r;
            const double r5 = r3 * r2;
            const double g3 = f3 / r3;
            const double g5 = f5 / r5;
            const double dg3 = (df3 - 3.0 * f3 / r) / r3; // ∂g3/∂R
            const double dg5 = (df5 - 5.0 * f5 / r) / r5;
            const auto& ma = mom.mu[U(a)];
            const auto& mb = mom.mu[U(b)];
            const double qa = mom.q[U(a)];
            const double qb = mom.q[U(b)];
            double w[3];
            for (int k = 0; k < 3; ++k)
                w[k] = qa * mb[U(k)] - qb * ma[U(k)];
            const double e3p = dot3(w, R);
            double ta[3];
            double tb[3];
            thv(mom.th[U(a)], R, ta);
            thv(mom.th[U(b)], R, tb);
            const double mar = dot3(ma.data(), R);
            const double mbr = dot3(mb.data(), R);
            const double mab = dot3(ma.data(), mb.data());
            const double e5p = (qa * dot3(tb, R) + qb * dot3(ta, R)) + (mab * r2 - 3.0 * mar * mbr);
            for (int k = 0; k < 3; ++k)
            {
                const double gk = e3p * dg3 * R[k] / r + g3 * w[k] + e5p * dg5 * R[k] / r +
                                  g5 * (2.0 * (qa * tb[k] + qb * ta[k]) +
                                        (2.0 * mab * R[k] - 3.0 * ma[U(k)] * mbr - 3.0 * mb[U(k)] * mar));
                g[U(a)][U(k)] += gk;
                g[U(b)][U(k)] -= gk;
            }
            const double dEdr0 = 0.5 * (e3p * df3r0 / r3 + e5p * df5r0 / r5);
            dEdcn[U(a)] += dEdr0 * dr0dcn[U(a)];
            dEdcn[U(b)] += dEdr0 * dr0dcn[U(b)];
        }
    }
}

/// ∇A [Eh/Bohr]. At fixed electron count the occupation response
/// cancels T dS, so dA/dR = ∂E/∂R|_P − Tr(W ∂S/∂R), W = Σ_occ f_i ε_i c_i c_iᵀ.
void GFN2::Evaluation::gradient()
{
    // X = Σσ Cσ diag(fσ εσ) Cσᵀ. Reuse the Focks for weighted columns
    // and the dead core Hamiltonian for the sum.
    auto& W = m.core_;
    const auto accumulate = [&](Channel& channel, int occupied, double prior) {
        for (int o = 0; o < occupied; ++o)
        {
            const double weight = (polarized() ? 1. : occupations[U(o)]) * channel.energies(o);
            for (int mu = 0; mu < n_ao; ++mu)
                channel.fock(mu, o) = weight * channel.orbitals(mu, o);
        }
        tiles([&](int i, int rows, int lo, int width) {
            linalg::internal::gemm('N', 'T', rows, width, occupied, 1., channel.fock.data() + i, n_ao,
                                   channel.orbitals.data() + lo, n_ao, prior, &W(i, lo), n_ao);
        });
    };
    accumulate(alpha_channel, active, 0.);
    if (polarized() && n_paired)
        accumulate(beta_channel, n_paired, 1.);

    g.assign(nat, Grad3{0, 0, 0});
    dEdcn.assign(nat, 0.0);
    add_band_gradient();
    if (lattice)
    {
        electrostatics<true>();
        for (int i = 0; i < n_at; ++i)
        {
            lattice->row(i, 30., [&](const internal::Image& image) {
                const int j = image.atom;
                const double r = std::sqrt(image.squared);
                const double derivative = dcn_count_dr(r, (el[i]->rcov + el[j]->rcov) * kBohr);
                scatter(i, j, image.r, image.r,
                        internal::Gfn2Lattice::weight(i, j) * (dEdcn[i] + dEdcn[j]) * derivative / r);
            });
        }
        dispersion->gradient(g, strain);
        return;
    }
    add_multipole_gradient();
    if (solvent)
        solvent->add_gradient(xyz, g);
    const std::vector<Grad3> dcndr = coordination_gradient();
    for (int moved = 0; moved < n_at; ++moved)
    {
        for (int c = 0; c < n_at; ++c)
        {
            for (int k = 0; k < 3; ++k)
                g[U(moved)][U(k)] += dcndr[U(moved) * nat + U(c)][U(k)] * dEdcn[U(c)];
        }
    }

    for (int a = 0; a < n_at; ++a)
    {
        for (int k = 0; k < 3; ++k)
            g[U(a)][U(k)] -= d4.forces[U(a)][U(k)] + mom.q[U(a)] * m.electric_field_[U(k)];
    }
}

// The finite r^-5 charge tail uses a single cell of representatives.
// Only a cluster spanning less than half a period in all three directions
// has a unique contiguous image up to translation. For a crystal, including
// a layer or chain, keep the primary-cell origin on every axis. Moving just
// one projection changes which terms enter the finite three-dimensional sum.
// Only the Ewald coordinates change. The full list owns the real-space images.
void GFN2::Evaluation::lattice_positions(const Frame& frame)
{
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto& box = frame.box;
    const auto origin = box.to_fractional({x[0], y[0], z[0]});
    Vec3 lower = Vec3::zeros();
    Vec3 upper = Vec3::zeros();
    for (std::size_t a = 0; a < nat; ++a)
    {
        const auto s = box.to_fractional({x[a], y[a], z[a]});
        for (int d = 0; d < 3; ++d)
        {
            xyz[a][d] = s[d];
            const double offset = std::remainder(s[d] - origin[d], 1.);
            lower[d] = std::min(lower[d], offset);
            upper[d] = std::max(upper[d], offset);
        }
    }
    // A point on a skew face can wrap to 1 - roundoff instead of 0.
    constexpr double roundoff = 16 * std::numeric_limits<double>::epsilon();
    const Vec3 extent = upper - lower;
    const bool compact = std::max({extent[0], extent[1], extent[2]}) < 0.5 - roundoff;
    for (auto& r : xyz)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (compact)
            {
                r[d] = std::remainder(r[d] - origin[d], 1.);
            }
            else
            {
                r[d] -= std::floor(r[d] + roundoff);
            }
        }
        const auto point = box.to_cartesian({r[0], r[1], r[2]}) * (angstrom * kBohr);
        r = {point[0], point[1], point[2]};
    }
}

void GFN2::Evaluation::periodic_geometry()
{
    dispersion->reset(Z);
    rep = 0;
    strain.fill(0.);
    cn.assign(nat, 0.);
    for (int i = 0; i < n_at; ++i)
    {
        lattice->row(i, 50., [&](const internal::Image& image) {
            if (image.squared < 1.e-20)
            {
                throw std::invalid_argument("GFN2 lattice: coincident atoms");
            }
            dispersion->count(i, image);
            if (image.squared > 900.)
            {
                return;
            }
            const int j = image.atom;
            const auto& a = *el[i];
            const auto& b = *el[j];
            const double r = std::sqrt(image.squared);
            const double weight = internal::Gfn2Lattice::weight(i, j);
            const double c = weight * cn_count(r, (a.rcov + b.rcov) * kBohr);
            cn[i] += c;
            cn[j] += c;
            const double power = (a.z > 2 || b.z > 2) ? kGfn2Kexp : kGfn2KexpLight;
            rep += weight * a.zeff * b.zeff * std::exp(-std::sqrt(a.alpha_rep * b.alpha_rep) * std::pow(r, power)) / r;
        });
    }
    dispersion->prepare();
    for (int i = 0; i < n_at; ++i)
    {
        dispersion->accumulate(i, lattice->dispersion_row(i));
    }
}

namespace
{
constexpr int first_axis[] = {0, 0, 1, 0, 1, 2};
constexpr int second_axis[] = {0, 1, 1, 2, 2, 2};

// Contraction with a symmetric tensor T. Since the quadrupoles are traceless,
// their interaction with the dipole-dipole kernel is -Q:T/3.
struct Projection
{
    Grad3 vector{};
    std::array<double, 6> tensor{};
    double trace = 0;
    Projection(double qa, double qb, const Grad3& ma, const Grad3& mb, const std::array<double, 6>& ta,
               const std::array<double, 6>& tb)
    {
        for (int d = 0; d < 3; ++d)
            vector[d] = qa * mb[d] - qb * ma[d];
        for (int k = 0; k < 6; ++k)
        {
            const int i = first_axis[k];
            const int j = second_axis[k];
            tensor[k] = 0.5 * (ma[i] * mb[j] + ma[j] * mb[i]) - (qa * tb[k] + qb * ta[k]) / 3.;
        }
        trace = dot3(ma.data(), mb.data());
    }
};
} // namespace

double GFN2::Evaluation::periodic_aes(const Moments& q)
{
    double energy = 0;
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            const auto& p = tensors[a * nat + b];
            const double scale = internal::Gfn2Lattice::weight(a, b);
            const auto& ma = q.mu[a];
            const auto& mb = q.mu[b];
            double va = dot3(mb.data(), p.field.data());
            double vb = -dot3(ma.data(), p.field.data());
            for (int k = 0; k < 6; ++k)
            {
                const double value = -p.hessian[k] * (first_axis[k] == second_axis[k] ? 1. : 2.) / 3.;
                va += value * q.th[b][k];
                vb += value * q.th[a][k];
                vth[a][k] += scale * q.q[b] * value;
                vth[b][k] += scale * q.q[a] * value;
            }
            vq[a] += scale * va;
            vq[b] += scale * vb;
            Grad3 da{};
            Grad3 db{};
            thv(p.hessian, mb.data(), da.data());
            thv(p.hessian, ma.data(), db.data());
            for (int k = 0; k < 3; ++k)
            {
                vmu[a][k] += scale * (da[k] - q.q[b] * p.field[k]);
                vmu[b][k] += scale * (db[k] + q.q[a] * p.field[k]);
            }
            energy += scale * (q.q[a] * va + q.q[b] * vb + dot3(ma.data(), da.data()));
        }
    }
    return energy;
}

// Outside 40 Bohr the erfc part is below 2e-12. Complete the two
// algebraic tails on the Ewald translation grids, separately from the
// neighbor sum. The 1/r^5 remainder uses one common cell of representatives.
// The multipole remainder uses a normalized partition over the closest
// images. All origins have the same inner sphere, whose weight is one.
template <bool derivative>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the value and derivative use the same two Ewald grids
void GFN2::Evaluation::far_field(int a, int b, const Grad3& delta)
{
    const double weight = internal::Gfn2Lattice::weight(a, b);
    const auto plus = [](const Grad3& v, const Grad3& t) { return Grad3{v[0] + t[0], v[1] + t[1], v[2] + t[2]}; };
    for (const auto& t : lattice->charge_translations())
    {
        const auto r = plus(delta, t);
        const double r2 = dot3(r.data(), r.data());
        if (r2 <= 1600.)
        {
            continue;
        }
        const double inv = 1 / std::sqrt(r2);
        const double inv3 = inv / r2;
        double dr = 0;
        for (int i = sh0[a]; i < sh0[a + 1]; ++i)
        {
            for (int j = sh0[b]; j < sh0[b + 1]; ++j)
            {
                const double h = 2 / (hardness[i] + hardness[j]);
                const double ko = 1 / std::sqrt(r2 + h * h);
                if constexpr (derivative)
                {
                    dr += dn[i] * dn[j] * (inv3 - ko * ko * ko - 1.5 * h * h * inv3 / r2);
                }
                else
                {
                    gamma[U(i) * n_sh + j] += ko - inv + 0.5 * h * h * inv3;
                }
            }
        }
        if constexpr (derivative)
        {
            scatter(a, b, r, r, weight * dr);
        }
    }
    Grad3 nearest{};
    double best = std::numeric_limits<double>::infinity();
    for (const auto& t : lattice->origins())
    {
        const auto r = plus(delta, t);
        const double r2 = dot3(r.data(), r.data());
        if (r2 > 1.e-12 && r2 < best)
        {
            best = r2;
            nearest = r;
        }
    }
    constexpr double width = 0.3;
    const auto shape = [&](const Grad3& r) {
        const double x = std::clamp((dot3(r.data(), r.data()) - best) / width, 0., 1.);
        const double y = 1 - x;
        return std::pair{y * y * y * (1 + 3 * x + 6 * x * x), -30 * x * x * y * y / width};
    };
    double total = 0;
    for (const auto& t : lattice->origins())
    {
        const auto r = plus(delta, t);
        if (dot3(r.data(), r.data()) > 1.e-12)
        {
            total += shape(r).first;
        }
    }
    const double radius = (r0[a] + r0[b]) * 0.5;
    const Projection p(mom.q[a], mom.q[b], mom.mu[a], mom.mu[b], mom.th[a], mom.th[b]);
    double average = 0;
    std::array<double, 27> energies{};
    int index = 0;
    for (const auto& offset : lattice->origins())
    {
        const auto origin = plus(delta, offset);
        if (dot3(origin.data(), origin.data()) < 1.e-12)
        {
            continue;
        }
        const double fraction = shape(origin).first / total;
        if (fraction == 0.)
        {
            continue;
        }
        double energy = 0;
        for (const auto& t : lattice->moment_translations())
        {
            const auto r = plus(origin, t);
            const double r2 = dot3(r.data(), r.data());
            if (r2 <= 1600.)
            {
                continue;
            }
            const double inv = 1 / std::sqrt(r2);
            const double inv3 = inv / r2;
            const double inv5 = inv3 / r2;
            double f3 = 0;
            double f5 = 0;
            double d3 = 0;
            double d5 = 0;
            double c3 = 0;
            double c5 = 0;
            damp(1 / inv, radius, kGfn2AesDmp3, f3, d3, c3);
            damp(1 / inv, radius, kGfn2AesDmp5, f5, d5, c5);
            const double field = (f3 - 1) * inv3;
            const double axial = (f5 - 1) * inv5;
            if constexpr (!derivative)
            {
                auto& pair = tensors[a * nat + b];
                for (int k = 0; k < 3; ++k)
                {
                    pair.field[k] += fraction * field * r[k];
                }
                for (int k = 0; k < 6; ++k)
                {
                    const int i = first_axis[k];
                    const int j = second_axis[k];
                    pair.hessian[k] += fraction * axial * ((i == j ? r2 : 0.) - 3 * r[i] * r[j]);
                }
            }
            else
            {
                const double v = dot3(p.vector.data(), r.data());
                const double q = rthr(p.tensor, r.data());
                const double m5 = r2 * p.trace - 3 * q;
                energy += field * v + axial * m5;
                const double chain = 0.5 * weight * fraction * (v * c3 * inv3 + m5 * c5 * inv5);
                dEdcn[a] += chain * dr0dcn[a];
                dEdcn[b] += chain * dr0dcn[b];
                const double radial = v * (d3 * inv * inv3 - 3 * field / r2) + m5 * (d5 * inv * inv5 - 5 * axial / r2) +
                                      2 * p.trace * axial;
                Grad3 dg{};
                thv(p.tensor, r.data(), dg.data());
                for (int k = 0; k < 3; ++k)
                {
                    dg[k] = radial * r[k] + field * p.vector[k] - 6 * axial * dg[k];
                }
                scatter(a, b, r, dg, weight * fraction);
            }
        }
        if constexpr (derivative)
        {
            energies[index++] = energy;
            average += fraction * energy;
        }
    }
    if constexpr (derivative)
    {
        // d(sum s_i E_i / sum s_i) includes (E_i - average) ds_i / sum s_i.
        if (index <= 1)
        {
            return;
        }
        index = 0;
        for (const auto& t : lattice->origins())
        {
            const auto r = plus(delta, t);
            const auto [value, slope] = shape(r);
            if (dot3(r.data(), r.data()) < 1.e-12 || value == 0.)
            {
                continue;
            }
            const double c = 2 * weight * slope * (energies[index++] - average) / total;
            scatter(a, b, r, r, c);
            scatter(a, b, nearest, nearest, -c);
        }
    }
}

// Split the generalized Ohno interaction at r^-3. In the real sum the
// inverse-power terms cancel analytically against the short correction.
// In reciprocal space the weights are 4π exp(-x)/(VG²) and 2π E1(x)/V.
// Field and Hessian use the same Gaussian split as the point kernel.
template <bool derivative>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the two passes share radial factors and shell weights
void GFN2::Evaluation::electrostatics()
{
    const double alpha = lattice->alpha();
    const double a2 = alpha * alpha;
    const double u0 = 2 * alpha / std::sqrt(kPi);
    if constexpr (!derivative)
    {
        gamma.assign(U(n_sh) * n_sh, 0.);
        tensors.assign(nat * nat, Multipole{});
    }
    for (int a = 0; a < n_at; ++a)
    {
        lattice->row(a, 40., [&](const internal::Image& image) {
            const int b = image.atom;
            const double weight = internal::Gfn2Lattice::weight(a, b);
            const auto& r = image.r;
            const double r2 = image.squared;
            const double length = std::sqrt(r2);
            const double inv = 1 / length;
            const double inv3 = inv / r2;
            const double inv5 = inv3 / r2;
            const double u = u0 * std::exp(-a2 * r2);
            const double erf = std::erf(alpha * length);
            const double long3 = erf * inv3 - u / r2;
            const double long5 = (long3 - 2. / 3. * a2 * u) / r2;
            const double radius = 0.5 * (r0[a] + r0[b]);
            double f3 = 0;
            double f5 = 0;
            double d3 = 0;
            double d5 = 0;
            double c3 = 0;
            double c5 = 0;
            damp(length, radius, kGfn2AesDmp3, f3, d3, c3);
            damp(length, radius, kGfn2AesDmp5, f5, d5, c5);
            const double field = f3 * inv3 - long3;
            const double diagonal = f5 * inv3 - long3;
            const double axial = f5 * inv5 - long5;
            double radial = 0;
            for (int i = sh0[a]; i < sh0[a + 1]; ++i)
            {
                for (int j = sh0[b]; j < sh0[b + 1]; ++j)
                {
                    const double h = 2 / (hardness[i] + hardness[j]);
                    const double ko = 1 / std::sqrt(r2 + h * h);
                    if constexpr (derivative)
                    {
                        radial += dn[i] * dn[j] * (-ko * ko * ko + long3 - 1.5 * h * h * long5);
                    }
                    else
                    {
                        gamma[U(i) * n_sh + j] += ko - erf * inv + 0.5 * h * h * long3;
                    }
                }
            }
            if constexpr (!derivative)
            {
                auto& p = tensors[a * nat + b];
                for (int k = 0; k < 3; ++k)
                {
                    p.field[k] += field * r[k];
                }
                for (int k = 0; k < 6; ++k)
                {
                    const int i = first_axis[k];
                    const int j = second_axis[k];
                    p.hessian[k] += (i == j ? diagonal : 0.) - 3 * axial * r[i] * r[j];
                }
            }
            else
            {
                const Projection p(mom.q[a], mom.q[b], mom.mu[a], mom.mu[b], mom.th[a], mom.th[b]);
                const double v = dot3(p.vector.data(), r.data());
                const double t = rthr(p.tensor, r.data());
                const double chain = 0.5 * weight * (c3 * inv3 * v + c5 * (inv3 * p.trace - 3 * inv5 * t));
                dEdcn[a] += chain * dr0dcn[a];
                dEdcn[b] += chain * dr0dcn[b];
                radial += v * (d3 * inv * inv3 - 3 * f3 * inv5 + 3 * long5) + p.trace * (d5 * inv * inv3 - 3 * axial) -
                          3 * t * (d5 * inv * inv5 - 5 * axial / r2 - 4. / 3. * a2 * a2 * u / r2);
                Grad3 dg{};
                thv(p.tensor, r.data(), dg.data());
                for (int k = 0; k < 3; ++k)
                {
                    dg[k] = radial * r[k] + field * p.vector[k] - 6 * axial * dg[k];
                }
                scatter(a, b, r, dg, weight);
            }
        });

        for (int b = 0; b <= a; ++b)
        {
            const auto delta = Grad3{xyz[a][0] - xyz[b][0], xyz[a][1] - xyz[b][1], xyz[a][2] - xyz[b][2]};
            far_field<derivative>(a, b, delta);
        }
    }
    const std::span waves{lattice->waves()};
    // The zero mode and self terms also apply to an empty reciprocal grid.
    for (std::size_t offset = 0; offset < waves.size() || offset == 0; offset += wave_block)
    {
        reciprocal_block<derivative>(waves.subspan(offset, std::min(wave_block, waves.size() - offset)), offset == 0);
    }
}

// exp(i G·(Ra-Rb)) = za conj(zb). Evaluate the trigonometric functions
// O(atoms * waves) times per pass. Tiling keeps scratch linear in atoms.
template <bool derivative>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): both passes contract the same phase and shell pairs
void GFN2::Evaluation::reciprocal_block(std::span<const internal::Wave> waves, bool first)
{
    const double alpha = lattice->alpha();
    const double a2 = alpha * alpha;
    const double u0 = 2 * alpha / std::sqrt(kPi);
    const double volume = lattice->volume();
    const double zero1 = first ? -kPi / (volume * a2) : 0.;
    // Finite part of 1/Gamma(s) at s=3/2 after removing the pole of
    // the zero Fourier mode: -psi(3/2) = EulerGamma + 2 log(2) - 2.
    const double zero3 = first ? 2 * kPi * (2 * std::log(2 * alpha) + std::numbers::egamma - 2) / volume : 0.;
    for (int a = 0; a < n_at; ++a)
    {
        const Grad3 r{xyz[a][0] - xyz[0][0], xyz[a][1] - xyz[0][1], xyz[a][2] - xyz[0][2]};
        for (std::size_t t = 0; t < waves.size(); ++t)
        {
            phases[a][t] = std::polar(1., dot3(waves[t].g.data(), r.data()));
        }
        for (int b = 0; b <= a; ++b)
        {
            const double weight = internal::Gfn2Lattice::weight(a, b);
            auto& pair = tensors[a * nat + b];
            const double self = first && a == b ? u0 : 0.;
            double sum1 = zero1 - self;
            double sum3 = zero3 - 2 * a2 * self / 3.;
            double charge = 0;
            double soft = 0;
            if constexpr (derivative)
            {
                for (int i = sh0[a]; i < sh0[a + 1]; ++i)
                {
                    for (int j = sh0[b]; j < sh0[b + 1]; ++j)
                    {
                        const double h = 2 / (hardness[i] + hardness[j]);
                        charge += dn[i] * dn[j];
                        soft += 0.5 * h * h * dn[i] * dn[j];
                    }
                }
                for (int d = 0; d < 3; ++d)
                {
                    strain[d] -= weight * (charge * zero1 - soft * zero3);
                }
            }
            else
            {
                for (int k : {0, 2, 5})
                {
                    pair.hessian[k] -= 2 * a2 * self / 3.;
                }
            }
            const Projection p(mom.q[a], mom.q[b], mom.mu[a], mom.mu[b], mom.th[a], mom.th[b]);
            for (std::size_t t = 0; t < waves.size(); ++t)
            {
                const auto& wave = waves[t];
                const auto& k = wave.g;
                const auto phase = phases[a][t] * std::conj(phases[b][t]);
                const double cs = phase.real();
                const double sn = phase.imag();
                if constexpr (!derivative)
                {
                    sum1 += wave.w * cs;
                    sum3 += wave.w3 * cs;
                    for (int d = 0; d < 3; ++d)
                    {
                        pair.field[d] += wave.w * sn * k[d];
                    }
                    for (int d = 0; d < 6; ++d)
                    {
                        pair.hessian[d] += wave.w * cs * k[first_axis[d]] * k[second_axis[d]];
                    }
                }
                else
                {
                    const double v = dot3(p.vector.data(), k.data());
                    const double q = charge + rthr(p.tensor, k.data());
                    const double amp = cs * q + sn * v;
                    const double phase_derivative = weight * (wave.w * (cs * v - sn * q) + sn * soft * wave.w3);
                    Grad3 dg{};
                    thv(p.tensor, k.data(), dg.data());
                    for (int d = 0; d < 3; ++d)
                    {
                        g[a][d] += phase_derivative * k[d];
                        g[b][d] -= phase_derivative * k[d];
                        strain[d] -= weight * (wave.w * amp - soft * wave.w3 * cs);
                        dg[d] = (amp * wave.slope - soft * wave.w * cs) * k[d] -
                                wave.w * (sn * p.vector[d] + 2 * cs * dg[d]);
                    }
                    internal::add_dyad(strain, dg, k, weight);
                }
            }
            if constexpr (!derivative)
            {
                for (int i = sh0[a]; i < sh0[a + 1]; ++i)
                {
                    for (int j = sh0[b]; j < sh0[b + 1]; ++j)
                    {
                        const double h = 2 / (hardness[i] + hardness[j]);
                        gamma[U(i) * n_sh + j] += sum1 - 0.5 * h * h * sum3 + (first && a == b ? 1 / h : 0.);
                        if (a != b)
                        {
                            gamma[U(j) * n_sh + i] = gamma[U(i) * n_sh + j];
                        }
                    }
                }
            }
        }
    }
}

void GFN2::Evaluation::prepare(const BuildContext& ctx, std::size_t nsh, std::size_t nbf)
{
    // Retain more charge modes when thermal occupations couple distant shells.
    if (width_eh > 0.)
        mixer = internal::ChargeMixer(m.mix_beta(), internal::gfn1_history_depth(static_cast<int>(nsh)));
    occupations.resize(nbf);
    for (auto& spin : spin_occupations)
        spin.resize(nbf);
    m.orbital_energies_.reserve(nbf);
    m.occupations_.reserve(nbf);
    m.alpha_occupations_.reserve(nbf);
    m.beta_occupations_.reserve(nbf);
    if (m.uses_cpcmx_())
        conductor = std::make_unique<internal::Conductor>(nat);
    else if (m.solvation_)
    {
        if (const auto* alpb = std::get_if<ALPB>(&*m.solvation_))
            solvent.emplace(internal::AlpbFit::gfn2, alpb->solvent(), n_at);
        else
        {
            const auto& gbsa = std::get<GBSA>(*m.solvation_);
            if (!gbsa.solvent)
                throw std::logic_error("GFN2: a fitted GBSA solvent name is required");
            solvent.emplace(*gbsa.solvent, n_at);
        }
    }
    xyz.resize(nat);
    shells.resize(nsh);
    ao_shell.resize(nbf);
    ao_atom.resize(nbf);
    for (auto* buffer : {&cn, &r0, &dr0dcn, &dEdcn})
        buffer->resize(nat);
    for (auto* buffer : {&selfe, &hardness, &gam3, &n0sh})
        buffer->resize(nsh);
    gamma.resize(nsh * nsh);
    const std::array shape{nbf, nbf};
    for (auto* channel : {&alpha_channel, &beta_channel})
    {
        if (channel == &beta_channel && !polarized())
            break;
        channel->fock.resize(shape);
        channel->orbitals.resize(shape);
        channel->reference.resize(shape);
        channel->energies.resize({nbf});
    }
    if (polarized())
    {
        difference.resize(shape);
        spin_shift.resize(nsh);
    }
    x_in.resize(nsh + 9 * nat + spin_shift.size());
    m.packed_.resize(x_in.size());
    g.resize(nat);
    mixer.reset(x_in.size(), m.mix_beta());
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        const auto run =
            units::PhysicalUnits::from_style(units::frame_profile(ctx.frame), units::reduced_reference(ctx.frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        angstrom = units::convert(1., run.length(), native.length());
        charge_scale = units::convert(1., native.charge(), run.charge());
        force_scale = units::convert(1., native.force(), run.force());
    }
    if (m.provides_system_stress())
    {
        lattice = std::make_unique<internal::Gfn2Lattice>(ctx.frame.box, n_at, angstrom);
        scf::internal::D4Parameters damping;
        damping.set_damping(kGfn2D4S6, kGfn2D4S8, kGfn2D4A1, kGfn2D4A2);
        damping.set_three_body(kGfn2D4S9);
        dispersion = std::make_unique<scf::internal::LatticeDispersion>(Z, damping);
        tensors.resize(nat * nat);
        phases.resize(nat);
    }
    using ATV::scc::Phase;
    using internal::SccStep;
    scc.on(Phase::shift).add(SccStep{Phase::shift, "scc_shift", [this] {
                                         unpack();
                                         shift(predicting);
                                     }});
    scc.on(Phase::diagonalize).add(SccStep{Phase::diagonalize, "scc_diagonalize", [this] { solve_density(); }});
    scc.on(Phase::mix).add(SccStep{Phase::mix, "scc_mix", [this] {
                                       if (!criterion.accepts())
                                           x_in = mixer.next(x_in, m.packed_);
                                   }});
    scc.add_criterion_ref(criterion);
    auto* host = ctx.runtime.exec.runtime;
    if (!host)
    {
        host = &local.emplace();
        host->init();
        binding.emplace(*host, ctx.frame);
    }
    scc.build_on(*host);
    Runtime::ScopedPlan sites(*host, scc.plan());
}

GFN2::SolveOut GFN2::Evaluation::run(const LaunchContext& ctx)
{
    if (n_at != ctx.frame.nlocal())
        throw std::logic_error("GFN2: rebuild after a basis size change");
    std::copy_n(ctx.frame.span(kAtom_atomic_number).data(), n_at, Z.begin());
    if (lattice)
    {
        lattice->update(ctx);
        lattice_positions(ctx.frame);
    }
    else
    {
        const auto xA = ctx.frame.span(kAtom_x);
        const auto yA = ctx.frame.span(kAtom_y);
        const auto zA = ctx.frame.span(kAtom_z);
        for (int a = 0; a < n_at; ++a)
        {
            xyz[static_cast<std::size_t>(a)] = {static_cast<double>(xA[a]) * angstrom * kBohr,
                                                static_cast<double>(yA[a]) * angstrom * kBohr,
                                                static_cast<double>(zA[a]) * angstrom * kBohr};
        }
    }
    assign_basis();
    if (solvent)
        solvent->update(ctx, Z, xyz, ctx.forces_requested);
    if (lattice)
    {
        periodic_geometry();
    }
    else
    {
        coordination_numbers();
    }
    shell_parameters();
    integrals();
    if (lattice)
    {
        electrostatics<false>();
    }
    else
    {
        coulomb_matrix();
    }
    factor_overlap();

    screening = conductor != nullptr;
    if (!screening)
        return converge(ctx);
    const auto& md = ctx.runtime.md;
    if (ctx.frame.nghost() && (!md.image_owner || md.image_owner_rows != ctx.frame.n_total()))
        throw std::invalid_argument("GFN2: CPCM-X requires a single-process image owner map");
    const std::span<const int> owners(md.image_owner, static_cast<std::size_t>(md.image_owner_rows));
    conductor->prepare(md.full_pair_list, owners, angstrom, Z, xyz);
    const auto screened = converge(ctx);
    const double conductor_energy = screened.energy_eh + conductor->polarize(mom.q, vq);
    const double solution = conductor_energy + conductor->correction();
    screening = false;
    auto gas = converge(ctx);
    m.gas_ev_ = gas.energy_eh * units::kHartreeInEv;
    m.screened_ev_ = conductor_energy * units::kHartreeInEv;
    gas.energy_eh = solution;
    gas.iterations += screened.iterations;
    gas.residual = std::max(gas.residual, screened.residual);
    return gas;
}

GFN2::SolveOut GFN2::Evaluation::converge(const LaunchContext& ctx)
{
    mixer.reset(x_in.size(), m.mix_beta());
    std::ranges::fill(x_in, 0.);
    previous = 1.;
    refresh = update_dispersion = 0.;
    predicting = false;
    tolerance = m.tol();
    if (!local && !ctx.runtime.exec.runtime)
    {
        throw std::logic_error("GFN2: launch requires the runtime supplied at build");
    }
    auto& host = local ? *local : *ctx.runtime.exec.runtime;
    SolveOut out;
    out.iterations = static_cast<int>(scc.run_nested(host.context(), ctx.frame, m.max_iter()));
    out.residual = previous;
    if (!scc.converged())
    {
        throw std::runtime_error("GFN2: SCC did not converge in max_iter=" + std::to_string(m.max_iter()) +
                                 " (residual=" + std::to_string(out.residual) +
                                 "); increase max_iter or lower the mixing fraction");
    }

    if (polarized())
    {
        // Only exact S-orthonormal orbitals have integer traces. Check the
        // final density, never a linearized trial or a mixed input.
        const auto spin = std::span(m.packed_).last(U(n_sh));
        const double magnetization = std::accumulate(spin.begin(), spin.end(), 0.);
        const double charge = std::accumulate(mom.q.begin(), mom.q.end(), 0.);
        if (std::abs(magnetization - (n_occ - n_paired)) > 1e-8 || std::abs(charge - m.charge_) > 1e-8)
            throw std::runtime_error("GFN2: inconsistent spin or charge after final diagonalization");
    }
    out.energy_eh = energy();
    if (ctx.forces_requested || (lattice && ctx.stress_requested))
    {
        gradient();
        out.grad = g;
        out.strain = strain;
    }
    return out;
}

std::vector<double> GFN2::last_bond_orders() const
{
    const auto atoms = last_charges().size();
    std::vector<double> orders(atoms * atoms);
    if (atoms == 0 || n_occ_ == 0)
        return orders;

    // Mayer extension of the Wiberg index in a nonorthogonal basis.
    // The SCC density is tiled for local integrals. Form the full Pσ S
    // as Cσ diag(fσ) (S Cσ)ᵀ here so even distant orbital blocks contribute.
    const auto n = ao_atom_.size();
    const int dim = static_cast<int>(n);
    // Thermal populations can extend past n_occ_ in either channel.
    const bool closed = spin_scale_ == 0. && n_occ_ == n_paired_;
    linalg::RealMatrix sc({n, static_cast<std::size_t>(active_columns(occupations_))});
    linalg::RealMatrix ps({n, n});
    const auto accumulate = [&](const linalg::RealMatrix& c, std::span<const double> f, double weight) {
        using linalg::internal::gemm;
        const int occupied = active_columns(f);
        gemm('N', 'N', dim, occupied, dim, 1., overlap_.data(), dim, c.data(), dim, 0., sc.data(), dim);
        for (int j = 0; j < occupied; ++j)
        {
            const double occupation = f[static_cast<std::size_t>(j)];
            if (occupation != 1.)
            {
                for (int i = 0; i < dim; ++i)
                    sc(i, j) *= occupation;
            }
        }
        gemm('N', 'T', dim, dim, occupied, 1., c.data(), dim, sc.data(), dim, 0., ps.data(), dim);
        for (std::size_t mu = 0; mu < n; ++mu)
        {
            const auto a = static_cast<std::size_t>(ao_atom_[mu]);
            for (std::size_t nu = 0; nu < mu; ++nu)
            {
                const auto b = static_cast<std::size_t>(ao_atom_[nu]);
                if (a == b)
                    continue;
                const double term = weight * ps(mu, nu) * ps(nu, mu);
                orders[a * atoms + b] += term;
                orders[b * atoms + a] += term;
            }
        }
    };
    // 2 (Wα + Wβ) includes the spin density even for shared orbitals.
    if (closed)
    {
        accumulate(alpha_, occupations_, 1.); // occupations_ holds both spins
    }
    else
    {
        accumulate(alpha_, alpha_occupations_, 2.);
        if (n_paired_)
            accumulate(spin_scale_ == 0. ? alpha_ : beta_, beta_occupations_, 2.);
    }
    return orders;
}

void GFN2::destroy(const DestroyContext& ctx)
{
    if (evaluation_ && evaluation_->scc.execution_plan())
        evaluation_->scc.destroy_on(evaluation_->local ? *evaluation_->local : *ctx.runtime.exec.runtime);
    evaluation_.reset();
}

GFN2::GFN2(int charge, int multiplicity, DftbBoundary boundary, double spin_scale, double electronic_temperature)
    : SccControls("GFN2", 50, 0.4), charge_(charge), multiplicity_(multiplicity), boundary_(boundary),
      spin_scale_(spin_scale), electronic_temperature_(electronic_temperature)
{
    validate_spin_and_temperature(spin_scale, boundary, electronic_temperature);
    if (multiplicity < 1)
        throw std::invalid_argument("GFN2: multiplicity must be positive");
    if (boundary != DftbBoundary::cluster && boundary != DftbBoundary::lattice)
        throw std::invalid_argument("GFN2: unknown boundary");
    if (boundary == DftbBoundary::lattice && charge != 0)
        throw std::invalid_argument("GFN2 lattice requires a neutral cell");
    if (boundary == DftbBoundary::lattice && multiplicity != 1)
        throw std::invalid_argument("GFN2 lattice requires multiplicity one");
}

AccReal GFN2::neighbor_cutoff() const
{
    if (uses_cpcmx_())
        return internal::Conductor::cutoff / (evaluation_ ? evaluation_->angstrom : 1.);
    return evaluation_ && evaluation_->lattice ? internal::Gfn2Lattice::range / kBohr / evaluation_->angstrom : 0.;
}

std::optional<double> GFN2::native_neighbor_cutoff_() const
{
    if (uses_cpcmx_())
        return internal::Conductor::cutoff;
    if (!provides_system_stress())
        return reach_;
    return internal::Gfn2Lattice::range / kBohr;
}

std::span<const GhostField> GFN2::declare_ghosts() const
{
    static constexpr std::array fields{GhostField::read_each_step(kAtom_x, "GFN2"),
                                       GhostField::read_each_step(kAtom_y, "GFN2"),
                                       GhostField::read_each_step(kAtom_z, "GFN2")};
    if (!provides_system_stress())
        return {};
    return fields;
}

std::array<double, 6> GFN2::calc_stress(Frame& frame)
{
    if (!provides_system_stress())
        throw std::invalid_argument("GFN2 stress requires lattice boundary");
    evaluate_alone_(frame, false, true);
    auto tensor = frame.meta.get(kStress);
    double volume = frame.box.volume();
    if (units::has_frame_units(frame))
    {
        const auto origin =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        const double length = units::convert(1., origin.length(), native.length());
        volume *= length * length * length;
    }
    const double factor = internal::pressure_per_ev_a3(frame) / (volume * internal::energy_per_ev(frame));
    for (auto& value : tensor)
        value *= factor;
    return tensor;
}

void GFN2::build(const BuildContext& ctx)
{
    clear_results_();
    if (solvation_ || provides_system_stress())
    {
        if (!ctx.runtime.exec.runtime && !ctx.runtime.md.full_pair_list)
            throw std::invalid_argument("GFN2 lattice and solvation require a registered full NeighborList");
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto values = ctx.frame.span(key);
            if (!std::all_of(values.data(), values.data() + ctx.frame.nlocal(), is_finite))
                throw std::invalid_argument("GFN2 requires finite coordinates");
        }
    }
    const int n = ctx.frame.nlocal();
    if (n < 1)
        throw std::invalid_argument("GFN2: empty frame");
    const auto type = ctx.frame.span(kAtom_atomic_number);
    int n_ao = 0;
    std::size_t shells = 0;
    for (int a = 0; a < n; ++a)
    {
        const auto& row = element_row(type[a]);
        n_ao += n_ao_of(row);
        shells += row.n_shell;
    }
    // Explicit DSTEDC('I') workspace plus room for blocked SYTRD/ORMTR.
    const auto nbf = static_cast<std::size_t>(n_ao);
    if (nbf == 0 || 1.0 + 6.0 * n_ao + 2.0 * n_ao * n_ao > std::numeric_limits<int>::max())
        throw std::invalid_argument("GFN2: invalid basis dimension");
    const std::array<std::size_t, 2> shape{nbf, nbf};
    cholesky_.resize(shape);
    off_diagonal_.resize(nbf);
    reflectors_.resize(nbf);
    work_.resize(std::max(1 + 4 * nbf + nbf * nbf, 64 * nbf));
    iwork_.resize(3 + 5 * nbf);
    overlap_.resize(shape);
    core_.resize(shape);
    density_.resize(shape);
    dip_.resize(nbf * nbf);
    quad_.resize(nbf * nbf);
    for (auto* m : {&input_, &output_})
    {
        m->q.resize(n);
        m->mu.resize(n);
        m->th.resize(n);
    }
    vq_.resize(n);
    vmu_.resize(n);
    vth_.resize(n);
    dEdq_d4_.resize(n);
    dn_in_.resize(shells);
    dn_.resize(shells);
    vsh_.resize(shells);
    mutable_charges_().reserve(n);
    evaluation_ = std::make_shared<Evaluation>(*this, ctx.frame);
    evaluation_->prepare(ctx, shells, nbf);
}

void GFN2::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    clear_results_();
    if (evaluation_ && evaluation_->lattice && has_input_change(changes, InputChange::Cell))
        evaluation_->lattice->prepare(ctx.frame.box);
}

double GFN2::last_homo_lumo_gap() const
{
    const auto alpha = static_cast<std::size_t>(n_occ_);
    if (alpha == 0 || alpha >= orbital_energies_.size())
        return std::numeric_limits<double>::quiet_NaN();
    return orbital_energies_[alpha] - orbital_energies_[alpha - 1];
}

double GFN2::last_electron_count() const { return std::accumulate(occupations_.begin(), occupations_.end(), 0.); }

void GFN2::clear_results_()
{
    Semiempirical::clear_results_();
    gas_ev_ = screened_ev_ = std::numeric_limits<double>::quiet_NaN();
    mutable_scc_iterations_() = 0;
    orbital_energies_.clear();
    occupations_.clear();
    alpha_occupations_.clear();
    beta_occupations_.clear();
    entropy_ = 0.;
    scc_residual_ = 0.;
}

void GFN2::launch(const LaunchContext& ctx)
{
    clear_results_();
    std::optional<cpu::internal::OpenPositions> open;
    if (!provides_system_stress())
        open.emplace(ctx.frame);

    if (uses_cpcmx_() && (ctx.forces_requested || ctx.stress_requested))
        throw std::invalid_argument("GFN2: CPCM-X gradients and stress are unavailable, use calc_energy");
    auto& f = ctx.frame;
    if (f.nlocal() < 1)
        throw std::invalid_argument("GFN2: empty frame");

    if (!evaluation_)
        throw std::logic_error("GFN2: build before launch");
    const auto out = evaluation_->run(ctx);
    // The final diagonalization gives every level even when only occupied
    // vectors were back-transformed. Undo the parameter conversion for spectra.
    const auto& levels = evaluation_->alpha_channel.energies;
    orbital_energies_.resize(levels.size());
    std::ranges::transform(levels, orbital_energies_.begin(), [](double eh) { return eh / kXtbEvInHartree; });
    occupations_ = evaluation_->occupations;
    alpha_occupations_ = evaluation_->spin_occupations[0];
    beta_occupations_ = evaluation_->spin_occupations[1];
    entropy_ = evaluation_->entropy;
    internal_energy_ = out.energy_eh * units::kHartreeInEv;
    set_energy_ev_((out.energy_eh - evaluation_->width_eh * entropy_) * units::kHartreeInEv);
    scc_residual_ = out.residual;
    mutable_scc_iterations_() = out.iterations;
    if (!evaluation_->lattice)
        evaluation_->molecular_moments();
    mutable_charges_() = output_.q;
    accept_results_(f);
    f.meta.get(kEnergy) += last_energy();
    f.meta.get(kEnergyElectronic) += last_energy();
    StorageReal* qcol = f.span(kAtom_charge);
    const int n = f.nlocal();
    for (int a = 0; a < n; ++a)
        qcol[a] = static_cast<StorageReal>(last_charges()[static_cast<std::size_t>(a)] * evaluation_->charge_scale);
    if (ctx.stress_requested && provides_system_stress())
    {
        auto& virial = f.meta.get(kStress);
        for (int k = 0; k < 6; ++k)
            virial[k] -= in_frame_units_(out.strain[k] * units::kHartreeInEv);
    }
    if (ctx.forces_requested)
    {
        AccReal* fx = f.span(kAtom_fx);
        AccReal* fy = f.span(kAtom_fy);
        AccReal* fz = f.span(kAtom_fz);
        const double fac = units::kHartreePerBohrInEvPerAngstrom * evaluation_->force_scale;
        for (int a = 0; a < n; ++a)
        {
            fx[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}

} // namespace ATV::cpu::semiempirical
