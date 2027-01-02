/// @file src/cpu/semiempirical/gfn2_band_gradient.cpp
/// @brief GFN2-xTB shell integral derivatives and band forces.
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <cmath>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2Enscale;
using basis_data::kGfn2Gexp;
using basis_data::kGfn2Kexp;
using basis_data::kGfn2KexpLight;
using basis_data::kGfn2Rexp;
using basis_data::kGfn2Wexp;
using basis_data::kXtbEvInHartree;
using internal::gfn2::dot3;
using internal::gfn2::primitive_ss;
using internal::gfn2::rpoly_of;
using internal::gfn2::traceless_quad;

namespace
{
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
} // namespace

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
            for (const int b : molecule.lower(a))
            {
                band_pair(a, b, xyz[a].data(), xyz[b].data(), 1.);
            }
        }
    }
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
} // namespace ATV::cpu::semiempirical
