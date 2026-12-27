/// @file cpu/scf/internal/two_electron_hessian.cpp
/// @brief Direct contraction of second ERI derivatives for the nuclear Hessian.

#include "atomiverse/core/gto.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV {
namespace cpu {
namespace scf {

// ── Two-electron second-derivative direct contraction ────────────────

namespace {

/// t-index dimension of the local Hermite E tables: t ≤ ai + bj with
/// ai ≤ kMaxLOrbital + 2 (second-derivative raise) and bj ≤ kMaxLOrbital.
constexpr int kD2EDim = 2 * kMaxLOrbital + 3 + 2; // 11 for f-shells

/// Supermatrix dimension of one quartet's second-derivative block:
/// 4 centers × 3 axes.
constexpr int kSuper = 12;

/// @brief Local McMurchie-Davidson Hermite coefficients E^{ai,bj}_t
///        supporting ai, bj ≤ kMaxLOrbital + 2 (the +2 derivative raise).
///        Zero-fills all kD2EDim entries; populated for t = 0..ai+bj.
/// @param ai,bj  Cartesian powers on the two centers (one axis).
/// @param PA,PB  Gaussian-product offsets P−A, P−B on this axis [Bohr].
/// @param inv2g  1/(2γ) [1/Bohr²-exponent units].
/// @param E      Output, length kD2EDim.
void md_e_table(int ai, int bj, double PA, double PB, double inv2g, double* E) {
    for (int t = 0; t < kD2EDim; ++t)
        E[t] = 0.0;

    double E_buf[kMaxLOrbital + 3][kD2EDim] = {};
    E_buf[0][0] = 1.0;
    for (int i = 0; i < ai; ++i) {
        const int tmax = i + 1;
        for (int t = 0; t <= tmax; ++t) {
            const double etm1 = (t > 0) ? E_buf[i][t - 1] : 0.0;
            const double et = E_buf[i][t];
            const double etp1 = (t + 1 < kD2EDim) ? E_buf[i][t + 1] : 0.0;
            E_buf[i + 1][t] = inv2g * etm1 + PA * et + (t + 1) * etp1;
        }
    }

    double W[2][kD2EDim] = {};
    int cur = 0;
    for (int t = 0; t < kD2EDim; ++t)
        W[cur][t] = E_buf[ai][t];
    for (int jj = 0; jj < bj; ++jj) {
        const int nxt = 1 - cur;
        for (int t = 0; t < kD2EDim; ++t)
            W[nxt][t] = 0.0;
        const int tmax = ai + jj + 1;
        for (int t = 0; t <= tmax && t < kD2EDim; ++t) {
            const double etm1 = (t > 0) ? W[cur][t - 1] : 0.0;
            const double et = W[cur][t];
            const double etp1 = (t + 1 < kD2EDim) ? W[cur][t + 1] : 0.0;
            W[nxt][t] = inv2g * etm1 + PB * et + (t + 1) * etp1;
        }
        cur = nxt;
    }
    for (int t = 0; t <= ai + bj && t < kD2EDim; ++t)
        E[t] = W[cur][t];
}

/// Max per-axis contraction index of one side (bra or ket) after a +2
/// raise: l + l + 2 ≤ 2·kMaxLOrbital + 2, so dimension 2·kMaxLOrbital + 3.
constexpr int kSideDim = 2 * kMaxLOrbital + 3; // 9 for f-shells

/// @brief All second derivatives of one contracted shell-block quartet.
///
/// Fills `out[combo * 144 + su * 12 + sv]` with ∂²(AB|CD)/∂(su)∂(sv)
/// [Hartree/Bohr²], where su = center·3 + axis over the supermatrix order
/// (A, B, C, D) × (x, y, z) and `combo` is the AO tuple
/// ((ia·nb + ib)·nc + ic)·nd + id. Center-D rows/columns follow from
/// translational invariance. One shared R-table (built to Ltot+2) and the
/// bumped Hermite E tables serve every element; nothing four-index is
/// materialized beyond this quartet block.
void quartet_second_derivatives(const native::ShellBlock& A,
                                const native::ShellBlock& B,
                                const native::ShellBlock& C,
                                const native::ShellBlock& D,
                                std::vector<double>& out,
                                std::vector<double>& R_scratch) {
    const int na = A.n_cart, nb = B.n_cart, nc = C.n_cart, nd = D.n_cart;
    const int n_combo = na * nb * nc * nd;
    out.assign(static_cast<std::size_t>(n_combo) * kSuper * kSuper, 0.0);

    int compsA[kMaxNCart][3], compsB[kMaxNCart][3], compsC[kMaxNCart][3],
        compsD[kMaxNCart][3];
    fill_cart_comps(A.l, compsA);
    fill_cart_comps(B.l, compsB);
    fill_cart_comps(C.l, compsC);
    fill_cart_comps(D.l, compsD);

    const int Ltot = A.l + B.l + C.l + D.l;
    const int Lmax2 = Ltot + 2; // deepest Boys order / R index sum
    const int Ldim = Ltot + 3;  // per-axis + m dimension of the R table
    const std::size_t Rsz = static_cast<std::size_t>(Ldim) * Ldim * Ldim * Ldim;
    R_scratch.resize(Rsz);
    const auto Rat = [&](int m, int t, int u, int v) -> double& {
        return R_scratch[((static_cast<std::size_t>(m) * Ldim + t) * Ldim + u)
                             * Ldim
                         + v];
    };

    // Hermite E tables, bra and ket, with both indices extended by +2.
    const int adim = A.l + 3, bdim = B.l + 3, cdim = C.l + 3, ddim = D.l + 3;
    std::vector<double> Ebra(static_cast<std::size_t>(3) * adim * bdim
                             * kD2EDim);
    std::vector<double> Eket(static_cast<std::size_t>(3) * cdim * ddim
                             * kD2EDim);
    const auto EB = [&](int d, int ia, int jb) -> const double* {
        return &Ebra[((static_cast<std::size_t>(d) * adim + ia) * bdim + jb)
                     * kD2EDim];
    };
    const auto EK = [&](int d, int ic, int jd) -> const double* {
        return &Eket[((static_cast<std::size_t>(d) * cdim + ic) * ddim + jd)
                     * kD2EDim];
    };

    for (int p = 0; p < A.n_prim; ++p) {
        for (int q = 0; q < B.n_prim; ++q) {
            for (int r = 0; r < C.n_prim; ++r) {
                for (int s = 0; s < D.n_prim; ++s) {
                    const double aa = A.alpha[p], ab = B.alpha[q],
                                 ac = C.alpha[r], ad = D.alpha[s];
                    const double coeff =
                        A.coeff[p] * B.coeff[q] * C.coeff[r] * D.coeff[s];
                    const double g1 = aa + ab, g2 = ac + ad;
                    const double delta = g1 + g2;
                    const double rho = g1 * g2 / delta;
                    const double inv2g1 = 0.5 / g1, inv2g2 = 0.5 / g2;

                    double P[3], Q[3], PA[3], PB[3], QC[3], QD[3], PQ[3];
                    double R2_AB = 0.0, R2_CD = 0.0, PQ2 = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        P[d] = (aa * A.center[d] + ab * B.center[d]) / g1;
                        Q[d] = (ac * C.center[d] + ad * D.center[d]) / g2;
                        PA[d] = P[d] - A.center[d];
                        PB[d] = P[d] - B.center[d];
                        QC[d] = Q[d] - C.center[d];
                        QD[d] = Q[d] - D.center[d];
                        PQ[d] = P[d] - Q[d];
                        const double dAB = A.center[d] - B.center[d];
                        const double dCD = C.center[d] - D.center[d];
                        R2_AB += dAB * dAB;
                        R2_CD += dCD * dCD;
                        PQ2 += PQ[d] * PQ[d];
                    }
                    const double K_AB = std::exp(-aa * ab / g1 * R2_AB);
                    const double K_CD = std::exp(-ac * ad / g2 * R2_CD);
                    const double T = rho * PQ2;
                    const double pref = 2.0 * std::pow(units::pi, 2.5)
                                        / (g1 * g2 * std::sqrt(delta)) * K_AB
                                        * K_CD * coeff;

                    // Shared R-table to order Ltot + 2.
                    std::fill(R_scratch.begin(), R_scratch.end(), 0.0);
                    {
                        double neg2rho = -2.0 * rho;
                        double pw = 1.0;
                        for (int m = 0; m <= Lmax2; ++m) {
                            Rat(m, 0, 0, 0) = pw * native::boys_fn(m, T);
                            pw *= neg2rho;
                        }
                        for (int m = Lmax2 - 1; m >= 0; --m) {
                            const int max_tuv = Lmax2 - m;
                            for (int t = 1; t <= max_tuv; ++t) {
                                double v0 = PQ[0] * Rat(m + 1, t - 1, 0, 0);
                                if (t >= 2)
                                    v0 += (t - 1) * Rat(m + 1, t - 2, 0, 0);
                                Rat(m, t, 0, 0) = v0;
                            }
                            for (int t = 0; t <= max_tuv; ++t) {
                                for (int u = 1; t + u <= max_tuv; ++u) {
                                    double v0 = PQ[1] * Rat(m + 1, t, u - 1, 0);
                                    if (u >= 2)
                                        v0 += (u - 1) * Rat(m + 1, t, u - 2, 0);
                                    Rat(m, t, u, 0) = v0;
                                }
                            }
                            for (int t = 0; t <= max_tuv; ++t) {
                                for (int u = 0; t + u <= max_tuv; ++u) {
                                    for (int v = 1; t + u + v <= max_tuv; ++v) {
                                        double v0 =
                                            PQ[2] * Rat(m + 1, t, u, v - 1);
                                        if (v >= 2)
                                            v0 += (v - 1)
                                                  * Rat(m + 1, t, u, v - 2);
                                        Rat(m, t, u, v) = v0;
                                    }
                                }
                            }
                        }
                    }

                    // Bumped Hermite E tables for this primitive quartet.
                    for (int d = 0; d < 3; ++d) {
                        for (int ia = 0; ia < adim; ++ia)
                            for (int jb = 0; jb < bdim; ++jb)
                                md_e_table(ia, jb, PA[d], PB[d], inv2g1,
                                           const_cast<double*>(EB(d, ia, jb)));
                        for (int ic = 0; ic < cdim; ++ic)
                            for (int jd = 0; jd < ddim; ++jd)
                                md_e_table(ic, jd, QC[d], QD[d], inv2g2,
                                           const_cast<double*>(EK(d, ic, jd)));
                    }

                    // Per-AO-combo assembly.
                    for (int ia = 0; ia < na; ++ia) {
                        const int* a = compsA[ia];
                        for (int ib = 0; ib < nb; ++ib) {
                            const int* b = compsB[ib];
                            for (int ic = 0; ic < nc; ++ic) {
                                const int* c = compsC[ic];
                                for (int id = 0; id < nd; ++id) {
                                    const int* dd = compsD[id];
                                    const int combo =
                                        ((ia * nb + ib) * nc + ic) * nd + id;
                                    double* M =
                                        &out[static_cast<std::size_t>(combo)
                                             * kSuper * kSuper];

                                    // Per-axis vectors: base + derivatives.
                                    double vA[3][kD2EDim], vB[3][kD2EDim],
                                        vAA[3][kD2EDim], vBB[3][kD2EDim],
                                        vAB[3][kD2EDim], vC[3][kD2EDim],
                                        vCC[3][kD2EDim];
                                    const double* Eb0[3];
                                    const double* Ek0[3];
                                    for (int d = 0; d < 3; ++d) {
                                        const int ax = a[d], bx = b[d];
                                        const int cx = c[d], dx = dd[d];
                                        Eb0[d] = EB(d, ax, bx);
                                        Ek0[d] = EK(d, cx, dx);
                                        const double* Ap1 = EB(d, ax + 1, bx);
                                        const double* Am1 =
                                            (ax > 0) ? EB(d, ax - 1, bx)
                                                     : nullptr;
                                        const double* Bp1 = EB(d, ax, bx + 1);
                                        const double* Bm1 =
                                            (bx > 0) ? EB(d, ax, bx - 1)
                                                     : nullptr;
                                        const double* Ap2 = EB(d, ax + 2, bx);
                                        const double* Am2 =
                                            (ax > 1) ? EB(d, ax - 2, bx)
                                                     : nullptr;
                                        const double* Bp2 = EB(d, ax, bx + 2);
                                        const double* Bm2 =
                                            (bx > 1) ? EB(d, ax, bx - 2)
                                                     : nullptr;
                                        const double* ApBp =
                                            EB(d, ax + 1, bx + 1);
                                        const double* ApBm =
                                            (bx > 0) ? EB(d, ax + 1, bx - 1)
                                                     : nullptr;
                                        const double* AmBp =
                                            (ax > 0) ? EB(d, ax - 1, bx + 1)
                                                     : nullptr;
                                        const double* AmBm =
                                            (ax > 0 && bx > 0)
                                                ? EB(d, ax - 1, bx - 1)
                                                : nullptr;
                                        const double* Cp1 = EK(d, cx + 1, dx);
                                        const double* Cm1 =
                                            (cx > 0) ? EK(d, cx - 1, dx)
                                                     : nullptr;
                                        const double* Cp2 = EK(d, cx + 2, dx);
                                        const double* Cm2 =
                                            (cx > 1) ? EK(d, cx - 2, dx)
                                                     : nullptr;
                                        for (int t = 0; t < kD2EDim; ++t) {
                                            vA[d][t] =
                                                2.0 * aa * Ap1[t]
                                                - (Am1 ? ax * Am1[t] : 0.0);
                                            vB[d][t] =
                                                2.0 * ab * Bp1[t]
                                                - (Bm1 ? bx * Bm1[t] : 0.0);
                                            vAA[d][t] =
                                                4.0 * aa * aa * Ap2[t]
                                                - 2.0 * aa * (2 * ax + 1)
                                                      * Eb0[d][t]
                                                + (Am2 ? ax * (ax - 1) * Am2[t]
                                                       : 0.0);
                                            vBB[d][t] =
                                                4.0 * ab * ab * Bp2[t]
                                                - 2.0 * ab * (2 * bx + 1)
                                                      * Eb0[d][t]
                                                + (Bm2 ? bx * (bx - 1) * Bm2[t]
                                                       : 0.0);
                                            vAB[d][t] =
                                                4.0 * aa * ab * ApBp[t]
                                                - (ApBm
                                                       ? 2.0 * aa * bx * ApBm[t]
                                                       : 0.0)
                                                - (AmBp
                                                       ? 2.0 * ab * ax * AmBp[t]
                                                       : 0.0)
                                                + (AmBm ? static_cast<double>(
                                                              ax * bx)
                                                              * AmBm[t]
                                                        : 0.0);
                                            vC[d][t] =
                                                2.0 * ac * Cp1[t]
                                                - (Cm1 ? cx * Cm1[t] : 0.0);
                                            vCC[d][t] =
                                                4.0 * ac * ac * Cp2[t]
                                                - 2.0 * ac * (2 * cx + 1)
                                                      * Ek0[d][t]
                                                + (Cm2 ? cx * (cx - 1) * Cm2[t]
                                                       : 0.0);
                                        }
                                    }

                                    const int braP[3] = {
                                        a[0] + b[0], a[1] + b[1], a[2] + b[2]};
                                    const int ketP[3] = {c[0] + dd[0],
                                                         c[1] + dd[1],
                                                         c[2] + dd[2]};

                                    // Ket-contracted partial (plain ket,
                                    // sign folded in): Gket[t][u][v].
                                    double Gket[kSideDim][kSideDim][kSideDim];
                                    for (int t = 0; t <= braP[0] + 2; ++t)
                                        for (int u = 0; u <= braP[1] + 2; ++u)
                                            for (int v = 0; v <= braP[2] + 2;
                                                 ++v) {
                                                double acc = 0.0;
                                                for (int tau = 0;
                                                     tau <= ketP[0]; ++tau)
                                                    for (int nu = 0;
                                                         nu <= ketP[1]; ++nu)
                                                        for (int ph = 0;
                                                             ph <= ketP[2];
                                                             ++ph) {
                                                            const double e2 =
                                                                Ek0[0][tau]
                                                                * Ek0[1][nu]
                                                                * Ek0[2][ph];
                                                            if (e2 == 0.0)
                                                                continue;
                                                            const int sg =
                                                                ((tau + nu + ph)
                                                                 & 1)
                                                                    ? -1
                                                                    : 1;
                                                            acc +=
                                                                sg * e2
                                                                * Rat(0,
                                                                      t + tau,
                                                                      u + nu,
                                                                      v + ph);
                                                        }
                                                Gket[t][u][v] = acc;
                                            }

                                    // Bra-contracted partial (plain bra, no
                                    // sign): Hbra[tau][nu][phi].
                                    double Hbra[kSideDim][kSideDim][kSideDim];
                                    for (int tau = 0; tau <= ketP[0] + 2; ++tau)
                                        for (int nu = 0; nu <= ketP[1] + 2;
                                             ++nu)
                                            for (int ph = 0; ph <= ketP[2] + 2;
                                                 ++ph) {
                                                double acc = 0.0;
                                                for (int t = 0; t <= braP[0];
                                                     ++t)
                                                    for (int u = 0;
                                                         u <= braP[1]; ++u)
                                                        for (int v = 0;
                                                             v <= braP[2];
                                                             ++v) {
                                                            const double e1 =
                                                                Eb0[0][t]
                                                                * Eb0[1][u]
                                                                * Eb0[2][v];
                                                            if (e1 == 0.0)
                                                                continue;
                                                            acc +=
                                                                e1
                                                                * Rat(0,
                                                                      t + tau,
                                                                      u + nu,
                                                                      v + ph);
                                                        }
                                                Hbra[tau][nu][ph] = acc;
                                            }

                                    // Bra-derivative partials K[X][i]
                                    // (X = A(0) or B(1), first-derivative
                                    // vector on axis i; ket indices free
                                    // to +1).
                                    static thread_local std::vector<double>
                                        Kbuf;
                                    Kbuf.assign(static_cast<std::size_t>(2) * 3
                                                    * kSideDim * kSideDim
                                                    * kSideDim,
                                                0.0);
                                    const auto Kat = [&](int X, int i, int tau,
                                                         int nu,
                                                         int ph) -> double& {
                                        return Kbuf[(
                                            (((static_cast<std::size_t>(X) * 3
                                               + i)
                                                  * kSideDim
                                              + tau)
                                                 * kSideDim
                                             + nu)
                                                * kSideDim
                                            + ph)];
                                    };
                                    for (int X = 0; X < 2; ++X) {
                                        for (int i = 0; i < 3; ++i) {
                                            const double* wx =
                                                (i == 0)
                                                    ? (X == 0 ? vA[0] : vB[0])
                                                    : Eb0[0];
                                            const double* wy =
                                                (i == 1)
                                                    ? (X == 0 ? vA[1] : vB[1])
                                                    : Eb0[1];
                                            const double* wz =
                                                (i == 2)
                                                    ? (X == 0 ? vA[2] : vB[2])
                                                    : Eb0[2];
                                            const int bx =
                                                braP[0] + (i == 0 ? 1 : 0);
                                            const int by =
                                                braP[1] + (i == 1 ? 1 : 0);
                                            const int bz =
                                                braP[2] + (i == 2 ? 1 : 0);
                                            for (int tau = 0;
                                                 tau <= ketP[0] + 1; ++tau)
                                                for (int nu = 0;
                                                     nu <= ketP[1] + 1; ++nu)
                                                    for (int ph = 0;
                                                         ph <= ketP[2] + 1;
                                                         ++ph) {
                                                        double acc = 0.0;
                                                        for (int t = 0; t <= bx;
                                                             ++t)
                                                            for (int u = 0;
                                                                 u <= by; ++u)
                                                                for (int v = 0;
                                                                     v <= bz;
                                                                     ++v) {
                                                                    const double e1 =
                                                                        wx[t]
                                                                        * wy[u]
                                                                        * wz[v];
                                                                    if (e1
                                                                        == 0.0)
                                                                        continue;
                                                                    acc +=
                                                                        e1
                                                                        * Rat(
                                                                            0,
                                                                            t + tau,
                                                                            u + nu,
                                                                            v + ph);
                                                                }
                                                        Kat(X, i, tau, nu, ph) =
                                                            acc;
                                                    }
                                        }
                                    }

                                    // ── Elements among {A, B} (bra side) ──
                                    const auto bra_elem = [&](const double* wx,
                                                              int bx,
                                                              const double* wy,
                                                              int by,
                                                              const double* wz,
                                                              int bz) {
                                        double acc = 0.0;
                                        for (int t = 0; t <= bx; ++t)
                                            for (int u = 0; u <= by; ++u)
                                                for (int v = 0; v <= bz; ++v) {
                                                    const double e1 =
                                                        wx[t] * wy[u] * wz[v];
                                                    if (e1 != 0.0)
                                                        acc +=
                                                            e1 * Gket[t][u][v];
                                                }
                                        return acc;
                                    };
                                    // ── Elements among {C} (ket side) ──
                                    const auto ket_elem = [&](const double* wx,
                                                              int kx,
                                                              const double* wy,
                                                              int ky,
                                                              const double* wz,
                                                              int kz) {
                                        double acc = 0.0;
                                        for (int tau = 0; tau <= kx; ++tau)
                                            for (int nu = 0; nu <= ky; ++nu)
                                                for (int ph = 0; ph <= kz;
                                                     ++ph) {
                                                    const double e2 = wx[tau]
                                                                      * wy[nu]
                                                                      * wz[ph];
                                                    if (e2 == 0.0)
                                                        continue;
                                                    const int sg =
                                                        ((tau + nu + ph) & 1)
                                                            ? -1
                                                            : 1;
                                                    acc += sg * e2
                                                           * Hbra[tau][nu][ph];
                                                }
                                        return acc;
                                    };
                                    // ── Mixed bra-ket elements ──
                                    const auto mixed_elem = [&](int X, int i,
                                                                int j) {
                                        const double* wx =
                                            (j == 0) ? vC[0] : Ek0[0];
                                        const double* wy =
                                            (j == 1) ? vC[1] : Ek0[1];
                                        const double* wz =
                                            (j == 2) ? vC[2] : Ek0[2];
                                        const int kx =
                                            ketP[0] + (j == 0 ? 1 : 0);
                                        const int ky =
                                            ketP[1] + (j == 1 ? 1 : 0);
                                        const int kz =
                                            ketP[2] + (j == 2 ? 1 : 0);
                                        double acc = 0.0;
                                        for (int tau = 0; tau <= kx; ++tau)
                                            for (int nu = 0; nu <= ky; ++nu)
                                                for (int ph = 0; ph <= kz;
                                                     ++ph) {
                                                    const double e2 = wx[tau]
                                                                      * wy[nu]
                                                                      * wz[ph];
                                                    if (e2 == 0.0)
                                                        continue;
                                                    const int sg =
                                                        ((tau + nu + ph) & 1)
                                                            ? -1
                                                            : 1;
                                                    acc += sg * e2
                                                           * Kat(X, i, tau, nu,
                                                                 ph);
                                                }
                                        return acc;
                                    };

                                    for (int su = 0; su < 9; ++su) {
                                        const int cX = su / 3, i = su % 3;
                                        for (int sv = su; sv < 9; ++sv) {
                                            const int cY = sv / 3, j = sv % 3;
                                            double val = 0.0;
                                            if (cY <= 1) {
                                                // (A,A), (A,B), (B,B)
                                                const double* wx = Eb0[0];
                                                const double* wy = Eb0[1];
                                                const double* wz = Eb0[2];
                                                const double* w[3] = {wx, wy,
                                                                      wz};
                                                int bnd[3] = {braP[0], braP[1],
                                                              braP[2]};
                                                if (i == j && cX == cY) {
                                                    w[i] = (cX == 0) ? vAA[i]
                                                                     : vBB[i];
                                                    bnd[i] += 2;
                                                } else if (i == j) {
                                                    // cX = A, cY = B
                                                    w[i] = vAB[i];
                                                    bnd[i] += 2;
                                                } else {
                                                    w[i] = (cX == 0) ? vA[i]
                                                                     : vB[i];
                                                    w[j] = (cY == 0) ? vA[j]
                                                                     : vB[j];
                                                    bnd[i] += 1;
                                                    bnd[j] += 1;
                                                }
                                                val = bra_elem(w[0], bnd[0],
                                                               w[1], bnd[1],
                                                               w[2], bnd[2]);
                                            } else if (cX == 2) {
                                                // (C,C)
                                                const double* w[3] = {
                                                    Ek0[0], Ek0[1], Ek0[2]};
                                                int bnd[3] = {ketP[0], ketP[1],
                                                              ketP[2]};
                                                if (i == j) {
                                                    w[i] = vCC[i];
                                                    bnd[i] += 2;
                                                } else {
                                                    w[i] = vC[i];
                                                    w[j] = vC[j];
                                                    bnd[i] += 1;
                                                    bnd[j] += 1;
                                                }
                                                val = ket_elem(w[0], bnd[0],
                                                               w[1], bnd[1],
                                                               w[2], bnd[2]);
                                            } else {
                                                // (A,C) or (B,C)
                                                val = mixed_elem(cX, i, j);
                                            }
                                            val *= pref;
                                            M[su * kSuper + sv] += val;
                                            if (su != sv)
                                                M[sv * kSuper + su] += val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Translational-invariance completion: center-D rows and columns.
    for (int combo = 0; combo < n_combo; ++combo) {
        double* M = &out[static_cast<std::size_t>(combo) * kSuper * kSuper];
        for (int i = 0; i < 3; ++i) {
            for (int sv = 0; sv < 9; ++sv) {
                double acc = 0.0;
                for (int cX = 0; cX < 3; ++cX)
                    acc += M[(cX * 3 + i) * kSuper + sv];
                M[(9 + i) * kSuper + sv] = -acc;
                M[sv * kSuper + (9 + i)] = -acc;
            }
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double acc = 0.0;
                for (int cX = 0; cX < 3; ++cX)
                    acc += M[(cX * 3 + i) * kSuper + (9 + j)];
                M[(9 + i) * kSuper + (9 + j)] = -acc;
            }
    }
}

} // namespace

void accumulate_two_electron_hessian(xt::xtensor<double, 2>& hess,
                                     const internal::IntegralView& integrals,
                                     const xt::xtensor<double, 2>& P_total,
                                     double alpha_hf) {
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const int n = integrals.n_basis;
    (void)n;
    if (alpha_hf < 0.0 || alpha_hf > 1.0 + 1e-14)
        throw std::invalid_argument(
            "accumulate_two_electron_hessian: alpha_hf = "
            + std::to_string(alpha_hf) + " outside [0, 1]");

    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_bpairs = static_cast<int>(bpl.pairs.size());

    std::vector<int> block_to_atom(bpl.blocks.size(), -1);
    for (std::size_t b = 0; b < bpl.blocks.size(); ++b) {
        const auto& Bl = bpl.blocks[b];
        for (int a = 0; a < natm; ++a) {
            const double dx = Bl.center[0] - integrals.atoms[a].pos[0];
            const double dy = Bl.center[1] - integrals.atoms[a].pos[1];
            const double dz = Bl.center[2] - integrals.atoms[a].pos[2];
            if (dx * dx + dy * dy + dz * dz < 1e-20) {
                block_to_atom[b] = a;
                break;
            }
        }
    }

    double D_max = 0.0;
    for (std::size_t i = 0; i < P_total.size(); ++i)
        D_max = std::max(D_max, std::abs(P_total.data()[i]));
    if (D_max < 1.0)
        D_max = 1.0;
    const double schwarz_tol = 1e-14;

    const int nT =
#ifdef _OPENMP
        omp_get_max_threads();
#else
        1;
#endif
    std::vector<xt::xtensor<double, 2>> hess_local(
        nT, xt::zeros<double>({3 * natm, 3 * natm}));

    ATV_DEBUG("[hessian] two_e second-derivative start blocks={} "
              "block_pairs={}",
              bpl.blocks.size(), n_bpairs);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int left = 0; left < n_bpairs; ++left) {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        auto& Hl = hess_local[tid];
        std::vector<double> d2buf;
        std::vector<double> R_scratch;
        const auto& bp_l = bpl.pairs[left];
        const auto& BA = bpl.blocks[bp_l.si];
        const auto& BB = bpl.blocks[bp_l.sj];
        const int na = BA.n_cart, nb = BB.n_cart;
        const int i0 = BA.ao_start, j0 = BB.ao_start;
        const bool diag_bra = (bp_l.si == bp_l.sj);

        for (int right = 0; right <= left; ++right) {
            const auto& bp_r = bpl.pairs[right];
            if (bp_l.schwarz * bp_r.schwarz * D_max < schwarz_tol)
                continue;

            const auto& BC = bpl.blocks[bp_r.si];
            const auto& BD = bpl.blocks[bp_r.sj];
            const int nc = BC.n_cart, nd = BD.n_cart;
            const int k0 = BC.ao_start, l0 = BD.ao_start;
            const bool diag_ket = (bp_r.si == bp_r.sj);
            const bool same_pair = (left == right);
            const int mult =
                (diag_bra ? 1 : 2) * (diag_ket ? 1 : 2) * (same_pair ? 1 : 2);

            const int atom_of[4] = {
                block_to_atom[bp_l.si], block_to_atom[bp_l.sj],
                block_to_atom[bp_r.si], block_to_atom[bp_r.sj]};

            quartet_second_derivatives(BA, BB, BC, BD, d2buf, R_scratch);

            for (int ia = 0; ia < na; ++ia) {
                const int i = i0 + ia;
                for (int ib = 0; ib < nb; ++ib) {
                    const int j = j0 + ib;
                    for (int ic = 0; ic < nc; ++ic) {
                        const int k = k0 + ic;
                        for (int id = 0; id < nd; ++id) {
                            const int l = l0 + id;
                            const double factor_J =
                                0.5 * mult * P_total(i, j) * P_total(k, l);
                            const double factor_K =
                                alpha_hf == 0.0
                                    ? 0.0
                                    : -0.25 * mult * 0.5 * alpha_hf
                                          * (P_total(i, k) * P_total(j, l)
                                             + P_total(j, k) * P_total(i, l));
                            const double factor = factor_J + factor_K;
                            if (std::abs(factor) < 1e-18)
                                continue;
                            const int combo =
                                ((ia * nb + ib) * nc + ic) * nd + id;
                            const double* M =
                                &d2buf[static_cast<std::size_t>(combo) * kSuper
                                       * kSuper];
                            for (int su = 0; su < kSuper; ++su) {
                                const int row = 3 * atom_of[su / 3] + su % 3;
                                for (int sv = 0; sv < kSuper; ++sv) {
                                    const int col =
                                        3 * atom_of[sv / 3] + sv % 3;
                                    Hl(row, col) +=
                                        factor * M[su * kSuper + sv];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (const auto& Hl : hess_local)
        hess += Hl;

    ATV_DEBUG("[hessian] two_e second-derivative done ms={:.1f}",
              elapsed_ms(t_total));
}

void accumulate_two_electron_hessian_uhf(
    xt::xtensor<double, 2>& hess, const internal::IntegralView& integrals,
    const xt::xtensor<double, 2>& Pa, const xt::xtensor<double, 2>& Pb) {
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const int n = integrals.n_basis;
    (void)n;
    const xt::xtensor<double, 2> P_total = Pa + Pb;

    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_bpairs = static_cast<int>(bpl.pairs.size());

    std::vector<int> block_to_atom(bpl.blocks.size(), -1);
    for (std::size_t b = 0; b < bpl.blocks.size(); ++b) {
        const auto& Bl = bpl.blocks[b];
        for (int a = 0; a < natm; ++a) {
            const double dx = Bl.center[0] - integrals.atoms[a].pos[0];
            const double dy = Bl.center[1] - integrals.atoms[a].pos[1];
            const double dz = Bl.center[2] - integrals.atoms[a].pos[2];
            if (dx * dx + dy * dy + dz * dz < 1e-20) {
                block_to_atom[b] = a;
                break;
            }
        }
    }

    double D_max = 0.0;
    for (std::size_t i = 0; i < P_total.size(); ++i)
        D_max = std::max(D_max, std::abs(P_total.data()[i]));
    for (std::size_t i = 0; i < Pa.size(); ++i)
        D_max = std::max(D_max, std::abs(Pa.data()[i]));
    for (std::size_t i = 0; i < Pb.size(); ++i)
        D_max = std::max(D_max, std::abs(Pb.data()[i]));
    if (D_max < 1.0)
        D_max = 1.0;
    const double schwarz_tol = 1e-14;

    const int nT =
#ifdef _OPENMP
        omp_get_max_threads();
#else
        1;
#endif
    std::vector<xt::xtensor<double, 2>> hess_local(
        nT, xt::zeros<double>({3 * natm, 3 * natm}));

    ATV_DEBUG("[hessian] two_e second-derivative UHF start blocks={} "
              "block_pairs={}",
              bpl.blocks.size(), n_bpairs);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int left = 0; left < n_bpairs; ++left) {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        auto& Hl = hess_local[tid];
        std::vector<double> d2buf;
        std::vector<double> R_scratch;
        const auto& bp_l = bpl.pairs[left];
        const auto& BA = bpl.blocks[bp_l.si];
        const auto& BB = bpl.blocks[bp_l.sj];
        const int na = BA.n_cart, nb = BB.n_cart;
        const int i0 = BA.ao_start, j0 = BB.ao_start;
        const bool diag_bra = (bp_l.si == bp_l.sj);

        for (int right = 0; right <= left; ++right) {
            const auto& bp_r = bpl.pairs[right];
            if (bp_l.schwarz * bp_r.schwarz * D_max < schwarz_tol)
                continue;

            const auto& BC = bpl.blocks[bp_r.si];
            const auto& BD = bpl.blocks[bp_r.sj];
            const int nc = BC.n_cart, nd = BD.n_cart;
            const int k0 = BC.ao_start, l0 = BD.ao_start;
            const bool diag_ket = (bp_r.si == bp_r.sj);
            const bool same_pair = (left == right);
            const int mult =
                (diag_bra ? 1 : 2) * (diag_ket ? 1 : 2) * (same_pair ? 1 : 2);

            const int atom_of[4] = {
                block_to_atom[bp_l.si], block_to_atom[bp_l.sj],
                block_to_atom[bp_r.si], block_to_atom[bp_r.sj]};

            quartet_second_derivatives(BA, BB, BC, BD, d2buf, R_scratch);

            for (int ia = 0; ia < na; ++ia) {
                const int i = i0 + ia;
                for (int ib = 0; ib < nb; ++ib) {
                    const int j = j0 + ib;
                    for (int ic = 0; ic < nc; ++ic) {
                        const int k = k0 + ic;
                        for (int id = 0; id < nd; ++id) {
                            const int l = l0 + id;
                            // ½ Σ P P ĵ − ½ Σ_σ P^σ P^σ k̂ (factor-1 spins).
                            const double factor_J =
                                0.5 * mult * P_total(i, j) * P_total(k, l);
                            const double factor_K =
                                -0.5 * mult * 0.5
                                * (Pa(i, k) * Pa(j, l) + Pa(j, k) * Pa(i, l)
                                   + Pb(i, k) * Pb(j, l) + Pb(j, k) * Pb(i, l));
                            const double factor = factor_J + factor_K;
                            if (std::abs(factor) < 1e-18)
                                continue;
                            const int combo =
                                ((ia * nb + ib) * nc + ic) * nd + id;
                            const double* M =
                                &d2buf[static_cast<std::size_t>(combo) * kSuper
                                       * kSuper];
                            for (int su = 0; su < kSuper; ++su) {
                                const int row = 3 * atom_of[su / 3] + su % 3;
                                for (int sv = 0; sv < kSuper; ++sv) {
                                    const int col =
                                        3 * atom_of[sv / 3] + sv % 3;
                                    Hl(row, col) +=
                                        factor * M[su * kSuper + sv];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (const auto& Hl : hess_local)
        hess += Hl;

    ATV_DEBUG("[hessian] two_e second-derivative UHF done ms={:.1f}",
              elapsed_ms(t_total));
}

} // namespace scf
} // namespace cpu
} // namespace ATV
