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
using internal::gfn2::rpoly_of;
using internal::gfn2::traceless_quad;

namespace
{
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
            using Block = internal::MultipoleBlock<true>;
            Block block;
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
                    const auto& raw = block.ao[u][v];
                    const double sij = raw[Block::kOverlap];
                    const auto* Dip = raw.data() + Block::kDipole;
                    const auto* Qint = raw.data() + Block::kQuadrupole;
                    const auto* ds = raw.data() + Block::derivative_offset(Block::kOverlap);
                    double dDip[3][3];
                    double dQint[6][3];
                    for (int k = 0; k < 3; ++k)
                        std::copy_n(raw.begin() + Block::derivative_offset(Block::kDipole + k), 3, dDip[k]);
                    for (int k = 0; k < 6; ++k)
                        std::copy_n(raw.begin() + Block::derivative_offset(Block::kQuadrupole + k), 3, dQint[k]);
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
