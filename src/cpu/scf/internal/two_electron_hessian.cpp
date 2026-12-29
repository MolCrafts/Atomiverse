/// @file cpu/scf/internal/two_electron_hessian.cpp
/// @brief Direct contraction of second ERI derivatives for the nuclear Hessian.

#include "atomiverse/core/gto.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"

#include "derivative_basis.h"
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu::scf
{

// ── Two-electron second-derivative direct contraction ────────────────

namespace
{

/// t-index dimension of the local Hermite E tables: t ≤ ai + bj with
/// ai ≤ kMaxLOrbital + 2 (second-derivative raise) and bj ≤ kMaxLOrbital.
constexpr int kD2EDim = 2 * kMaxLOrbital + 3 + 2; // 11 for f-shells

/// Supermatrix dimension of one quartet's second-derivative block:
/// 4 centers × 3 axes.
constexpr int kSuper = 12;

// McMurchie-Davidson coefficients depend only on a primitive pair, not
// the other two centers. Tabulate up to two raises once per pair and
// share the immutable rows across all quartets in this geometry.
class HermitePair
{
  public:
    HermitePair(const native::ShellBlock& a, const native::ShellBlock& b)
        : na_(a.l + 3), nb_(b.l + 3), rows_(static_cast<std::size_t>(a.n_prim) * b.n_prim * 3 * na_ * nb_ * kD2EDim, 0.)
    {
        for (int i = 0; i < a.n_prim; ++i)
        {
            for (int j = 0; j < b.n_prim; ++j)
            {
                const double gamma = a.alpha[i] + b.alpha[j];
                for (int d = 0; d < 3; ++d)
                {
                    const double center = (a.alpha[i] * a.center[d] + b.alpha[j] * b.center[d]) / gamma;
                    auto* base = rows_.data() + offset(i * b.n_prim + j, d);
                    base[0] = 1.;
                    for (int u = 0; u < na_; ++u)
                    {
                        for (int v = 0; v < nb_; ++v)
                        {
                            if ((u == 0 && v == 0) || u + v > a.l + b.l + 2)
                                continue;
                            auto* row = base + (u * nb_ + v) * std::ptrdiff_t{kD2EDim};
                            const auto* prev = row - (v ? 1 : nb_) * std::ptrdiff_t{kD2EDim};
                            const double shift = center - (v ? b.center[d] : a.center[d]);
                            for (int t = 0; t <= u + v; ++t)
                                row[t] = (t ? 0.5 / gamma * prev[t - 1] : 0.) + shift * prev[t] + (t + 1) * prev[t + 1];
                        }
                    }
                }
            }
        }
    }
    const double* operator()(int primitive, int axis, int i, int j) const
    {
        return rows_.data() + offset(primitive, axis) + (i * nb_ + j) * std::ptrdiff_t{kD2EDim};
    }

  private:
    [[nodiscard]] std::size_t offset(int primitive, int axis) const
    {
        return (static_cast<std::size_t>(primitive) * 3 + axis) * na_ * nb_ * std::ptrdiff_t{kD2EDim};
    }
    int na_, nb_;
    std::vector<double> rows_;
};

/// Max per-axis contraction index of one side (bra or ket) after a +2
/// raise: l + l + 2 ≤ 2·kMaxLOrbital + 2, so dimension 2·kMaxLOrbital + 3.
constexpr int kSideDim = 2 * kMaxLOrbital + 3; // 9 for f-shells

/// @brief Density-weighted second derivatives of one shell quartet.
/// Weight each AO tuple once and contract into the 45 independent A/B/C
/// entries before completing D by translation. Linearity reduces storage
/// from 144 doubles per tuple to one weight per tuple and one 12 × 12 block.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the primitives, Cartesian components and Hermite indices of one quartet
void quartet_second_derivatives(const native::ShellBlock& A, const native::ShellBlock& B, const native::ShellBlock& C,
                                const native::ShellBlock& D, const HermitePair& bra, const HermitePair& ket,
                                const std::vector<double>& weights, double* M, std::vector<double>& R_scratch)
{
    const int na = A.n_cart;
    const int nb = B.n_cart;
    const int nc = C.n_cart;
    const int nd = D.n_cart;
    int compsA[kMaxNCart][3] = {};
    int compsB[kMaxNCart][3] = {};
    int compsC[kMaxNCart][3] = {};
    int compsD[kMaxNCart][3] = {};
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
        return R_scratch[((static_cast<std::size_t>(m) * Ldim + t) * Ldim + u) * Ldim + v];
    };

    for (int p = 0; p < A.n_prim; ++p)
    {
        for (int q = 0; q < B.n_prim; ++q)
        {
            for (int r = 0; r < C.n_prim; ++r)
            {
                for (int s = 0; s < D.n_prim; ++s)
                {
                    const double aa = A.alpha[p];
                    const double ab = B.alpha[q];
                    const double ac = C.alpha[r];
                    const double ad = D.alpha[s];
                    const double coeff = A.coeff[p] * B.coeff[q] * C.coeff[r] * D.coeff[s];
                    const double g1 = aa + ab;
                    const double g2 = ac + ad;
                    const double delta = g1 + g2;
                    const double rho = g1 * g2 / delta;
                    double P[3];
                    double Q[3];
                    double PQ[3];
                    double R2_AB = 0.0;
                    double R2_CD = 0.0;
                    double PQ2 = 0.0;
                    for (int d = 0; d < 3; ++d)
                    {
                        P[d] = (aa * A.center[d] + ab * B.center[d]) / g1;
                        Q[d] = (ac * C.center[d] + ad * D.center[d]) / g2;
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
                    const double pref =
                        2.0 * std::pow(units::pi, 2.5) / (g1 * g2 * std::sqrt(delta)) * K_AB * K_CD * coeff;

                    // Shared R-table to order Ltot + 2.

                    {
                        double neg2rho = -2.0 * rho;
                        double pw = 1.0;
                        for (int m = 0; m <= Lmax2; ++m)
                        {
                            Rat(m, 0, 0, 0) = pw * native::boys_fn(m, T);
                            pw *= neg2rho;
                        }
                        for (int m = Lmax2 - 1; m >= 0; --m)
                        {
                            const int max_tuv = Lmax2 - m;
                            for (int t = 1; t <= max_tuv; ++t)
                            {
                                double v0 = PQ[0] * Rat(m + 1, t - 1, 0, 0);
                                if (t >= 2)
                                    v0 += (t - 1) * Rat(m + 1, t - 2, 0, 0);
                                Rat(m, t, 0, 0) = v0;
                            }
                            for (int t = 0; t <= max_tuv; ++t)
                            {
                                for (int u = 1; t + u <= max_tuv; ++u)
                                {
                                    double v0 = PQ[1] * Rat(m + 1, t, u - 1, 0);
                                    if (u >= 2)
                                        v0 += (u - 1) * Rat(m + 1, t, u - 2, 0);
                                    Rat(m, t, u, 0) = v0;
                                }
                            }
                            for (int t = 0; t <= max_tuv; ++t)
                            {
                                for (int u = 0; t + u <= max_tuv; ++u)
                                {
                                    for (int v = 1; t + u + v <= max_tuv; ++v)
                                    {
                                        double v0 = PQ[2] * Rat(m + 1, t, u, v - 1);
                                        if (v >= 2)
                                            v0 += (v - 1) * Rat(m + 1, t, u, v - 2);
                                        Rat(m, t, u, v) = v0;
                                    }
                                }
                            }
                        }
                    }

                    const auto EB = [&](int axis, int i, int j) { return bra(p * B.n_prim + q, axis, i, j); };
                    const auto EK = [&](int axis, int i, int j) { return ket(r * D.n_prim + s, axis, i, j); };

                    // Per-AO-combo assembly.
                    for (int ia = 0; ia < na; ++ia)
                    {
                        const int* a = compsA[ia];
                        for (int ib = 0; ib < nb; ++ib)
                        {
                            const int* b = compsB[ib];
                            for (int ic = 0; ic < nc; ++ic)
                            {
                                const int* c = compsC[ic];
                                for (int id = 0; id < nd; ++id)
                                {
                                    const int* dd = compsD[id];
                                    const int combo = ((ia * nb + ib) * nc + ic) * nd + id;
                                    const double weight = weights[combo] * pref;
                                    if (weight == 0.0)
                                        continue;

                                    // Per-axis vectors: base + derivatives.
                                    double vA[3][kD2EDim];
                                    double vB[3][kD2EDim];
                                    double vAA[3][kD2EDim];
                                    double vBB[3][kD2EDim];
                                    double vAB[3][kD2EDim];
                                    double vC[3][kD2EDim];
                                    double vCC[3][kD2EDim];
                                    const double* Eb0[3];
                                    const double* Ek0[3];
                                    for (int d = 0; d < 3; ++d)
                                    {
                                        const int ax = a[d];
                                        const int bx = b[d];
                                        const int cx = c[d];
                                        const int dx = dd[d];
                                        Eb0[d] = EB(d, ax, bx);
                                        Ek0[d] = EK(d, cx, dx);
                                        const double* Ap1 = EB(d, ax + 1, bx);
                                        const double* Am1 = (ax > 0) ? EB(d, ax - 1, bx) : nullptr;
                                        const double* Bp1 = EB(d, ax, bx + 1);
                                        const double* Bm1 = (bx > 0) ? EB(d, ax, bx - 1) : nullptr;
                                        const double* Ap2 = EB(d, ax + 2, bx);
                                        const double* Am2 = (ax > 1) ? EB(d, ax - 2, bx) : nullptr;
                                        const double* Bp2 = EB(d, ax, bx + 2);
                                        const double* Bm2 = (bx > 1) ? EB(d, ax, bx - 2) : nullptr;
                                        const double* ApBp = EB(d, ax + 1, bx + 1);
                                        const double* ApBm = (bx > 0) ? EB(d, ax + 1, bx - 1) : nullptr;
                                        const double* AmBp = (ax > 0) ? EB(d, ax - 1, bx + 1) : nullptr;
                                        const double* AmBm = (ax > 0 && bx > 0) ? EB(d, ax - 1, bx - 1) : nullptr;
                                        const double* Cp1 = EK(d, cx + 1, dx);
                                        const double* Cm1 = (cx > 0) ? EK(d, cx - 1, dx) : nullptr;
                                        const double* Cp2 = EK(d, cx + 2, dx);
                                        const double* Cm2 = (cx > 1) ? EK(d, cx - 2, dx) : nullptr;
                                        for (int t = 0; t < kD2EDim; ++t)
                                        {
                                            vA[d][t] = 2.0 * aa * Ap1[t] - (Am1 ? ax * Am1[t] : 0.0);
                                            vB[d][t] = 2.0 * ab * Bp1[t] - (Bm1 ? bx * Bm1[t] : 0.0);
                                            vAA[d][t] = 4.0 * aa * aa * Ap2[t] - 2.0 * aa * (2 * ax + 1) * Eb0[d][t] +
                                                        (Am2 ? ax * (ax - 1) * Am2[t] : 0.0);
                                            vBB[d][t] = 4.0 * ab * ab * Bp2[t] - 2.0 * ab * (2 * bx + 1) * Eb0[d][t] +
                                                        (Bm2 ? bx * (bx - 1) * Bm2[t] : 0.0);
                                            vAB[d][t] = 4.0 * aa * ab * ApBp[t] -
                                                        (ApBm ? 2.0 * aa * bx * ApBm[t] : 0.0) -
                                                        (AmBp ? 2.0 * ab * ax * AmBp[t] : 0.0) +
                                                        (AmBm ? static_cast<double>(ax * bx) * AmBm[t] : 0.0);
                                            vC[d][t] = 2.0 * ac * Cp1[t] - (Cm1 ? cx * Cm1[t] : 0.0);
                                            vCC[d][t] = 4.0 * ac * ac * Cp2[t] - 2.0 * ac * (2 * cx + 1) * Ek0[d][t] +
                                                        (Cm2 ? cx * (cx - 1) * Cm2[t] : 0.0);
                                        }
                                    }

                                    const int braP[3] = {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
                                    const int ketP[3] = {c[0] + dd[0], c[1] + dd[1], c[2] + dd[2]};

                                    // Ket-contracted partial (plain ket,
                                    // sign folded in): Gket[t][u][v].
                                    double Gket[kSideDim][kSideDim][kSideDim];
                                    for (int t = 0; t <= braP[0] + 2; ++t)
                                    {
                                        for (int u = 0; u <= braP[1] + 2; ++u)
                                        {
                                            for (int v = 0; v <= braP[2] + 2 && t + u + v <= A.l + B.l + 2; ++v)
                                            {
                                                double acc = 0.0;
                                                for (int tau = 0; tau <= ketP[0]; ++tau)
                                                {
                                                    for (int nu = 0; nu <= ketP[1]; ++nu)
                                                    {
                                                        for (int ph = 0; ph <= ketP[2]; ++ph)
                                                        {
                                                            const double e2 = Ek0[0][tau] * Ek0[1][nu] * Ek0[2][ph];
                                                            if (e2 == 0.0)
                                                                continue;
                                                            const int sg = ((tau + nu + ph) & 1) ? -1 : 1;
                                                            acc += sg * e2 * Rat(0, t + tau, u + nu, v + ph);
                                                        }
                                                    }
                                                }
                                                Gket[t][u][v] = acc;
                                            }
                                        }
                                    }

                                    // Bra-contracted partial (plain bra, no
                                    // sign): Hbra[tau][nu][phi].
                                    double Hbra[kSideDim][kSideDim][kSideDim];
                                    for (int tau = 0; tau <= ketP[0] + 2; ++tau)
                                    {
                                        for (int nu = 0; nu <= ketP[1] + 2; ++nu)
                                        {
                                            for (int ph = 0; ph <= ketP[2] + 2 && tau + nu + ph <= C.l + D.l + 2; ++ph)
                                            {
                                                double acc = 0.0;
                                                for (int t = 0; t <= braP[0]; ++t)
                                                {
                                                    for (int u = 0; u <= braP[1]; ++u)
                                                    {
                                                        for (int v = 0; v <= braP[2]; ++v)
                                                        {
                                                            const double e1 = Eb0[0][t] * Eb0[1][u] * Eb0[2][v];
                                                            if (e1 == 0.0)
                                                                continue;
                                                            acc += e1 * Rat(0, t + tau, u + nu, v + ph);
                                                        }
                                                    }
                                                }
                                                Hbra[tau][nu][ph] = acc;
                                            }
                                        }
                                    }

                                    // Bra-derivative partials K[X][i]
                                    // (X = A(0) or B(1), first-derivative
                                    // vector on axis i; ket indices free
                                    // to +1).
                                    double Kbuf[2][3][kSideDim][kSideDim][kSideDim];
                                    for (int X = 0; X < 2; ++X)
                                    {
                                        for (int i = 0; i < 3; ++i)
                                        {
                                            const double* wx = (i == 0) ? (X == 0 ? vA[0] : vB[0]) : Eb0[0];
                                            const double* wy = (i == 1) ? (X == 0 ? vA[1] : vB[1]) : Eb0[1];
                                            const double* wz = (i == 2) ? (X == 0 ? vA[2] : vB[2]) : Eb0[2];
                                            const int bx = braP[0] + (i == 0 ? 1 : 0);
                                            const int by = braP[1] + (i == 1 ? 1 : 0);
                                            const int bz = braP[2] + (i == 2 ? 1 : 0);
                                            for (int tau = 0; tau <= ketP[0] + 1; ++tau)
                                            {
                                                for (int nu = 0; nu <= ketP[1] + 1; ++nu)
                                                {
                                                    for (int ph = 0;
                                                         ph <= ketP[2] + 1 && tau + nu + ph <= C.l + D.l + 1; ++ph)
                                                    {
                                                        double acc = 0.0;
                                                        for (int t = 0; t <= bx; ++t)
                                                        {
                                                            for (int u = 0; u <= by; ++u)
                                                            {
                                                                for (int v = 0; v <= bz; ++v)
                                                                {
                                                                    const double e1 = wx[t] * wy[u] * wz[v];
                                                                    if (e1 == 0.0)
                                                                        continue;
                                                                    acc += e1 * Rat(0, t + tau, u + nu, v + ph);
                                                                }
                                                            }
                                                        }
                                                        Kbuf[X][i][tau][nu][ph] = acc;
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    // ── Elements among {A, B} (bra side) ──
                                    const auto bra_elem = [&](const double* wx, int bx, const double* wy, int by,
                                                              const double* wz, int bz) {
                                        double acc = 0.0;
                                        for (int t = 0; t <= bx; ++t)
                                        {
                                            for (int u = 0; u <= by; ++u)
                                            {
                                                for (int v = 0; v <= bz; ++v)
                                                {
                                                    const double e1 = wx[t] * wy[u] * wz[v];
                                                    if (e1 != 0.0)
                                                        acc += e1 * Gket[t][u][v];
                                                }
                                            }
                                        }
                                        return acc;
                                    };
                                    // ── Elements among {C} (ket side) ──
                                    const auto ket_elem = [&](const double* wx, int kx, const double* wy, int ky,
                                                              const double* wz, int kz) {
                                        double acc = 0.0;
                                        for (int tau = 0; tau <= kx; ++tau)
                                        {
                                            for (int nu = 0; nu <= ky; ++nu)
                                            {
                                                for (int ph = 0; ph <= kz; ++ph)
                                                {
                                                    const double e2 = wx[tau] * wy[nu] * wz[ph];
                                                    if (e2 == 0.0)
                                                        continue;
                                                    const int sg = ((tau + nu + ph) & 1) ? -1 : 1;
                                                    acc += sg * e2 * Hbra[tau][nu][ph];
                                                }
                                            }
                                        }
                                        return acc;
                                    };
                                    // ── Mixed bra-ket elements ──
                                    const auto mixed_elem = [&](int X, int i, int j) {
                                        const double* wx = (j == 0) ? vC[0] : Ek0[0];
                                        const double* wy = (j == 1) ? vC[1] : Ek0[1];
                                        const double* wz = (j == 2) ? vC[2] : Ek0[2];
                                        const int kx = ketP[0] + (j == 0 ? 1 : 0);
                                        const int ky = ketP[1] + (j == 1 ? 1 : 0);
                                        const int kz = ketP[2] + (j == 2 ? 1 : 0);
                                        double acc = 0.0;
                                        for (int tau = 0; tau <= kx; ++tau)
                                        {
                                            for (int nu = 0; nu <= ky; ++nu)
                                            {
                                                for (int ph = 0; ph <= kz; ++ph)
                                                {
                                                    const double e2 = wx[tau] * wy[nu] * wz[ph];
                                                    if (e2 == 0.0)
                                                        continue;
                                                    const int sg = ((tau + nu + ph) & 1) ? -1 : 1;
                                                    acc += sg * e2 * Kbuf[X][i][tau][nu][ph];
                                                }
                                            }
                                        }
                                        return acc;
                                    };

                                    for (int su = 0; su < 9; ++su)
                                    {
                                        const int cX = su / 3;
                                        const int i = su % 3;
                                        for (int sv = su; sv < 9; ++sv)
                                        {
                                            const int cY = sv / 3;
                                            const int j = sv % 3;
                                            double val = 0.0;
                                            if (cY <= 1)
                                            {
                                                // (A,A), (A,B), (B,B)
                                                const double* wx = Eb0[0];
                                                const double* wy = Eb0[1];
                                                const double* wz = Eb0[2];
                                                const double* w[3] = {wx, wy, wz};
                                                int bnd[3] = {braP[0], braP[1], braP[2]};
                                                if (i == j && cX == cY)
                                                {
                                                    w[i] = (cX == 0) ? vAA[i] : vBB[i];
                                                    bnd[i] += 2;
                                                }
                                                else if (i == j)
                                                {
                                                    // cX = A, cY = B
                                                    w[i] = vAB[i];
                                                    bnd[i] += 2;
                                                }
                                                else
                                                {
                                                    w[i] = (cX == 0) ? vA[i] : vB[i];
                                                    w[j] = (cY == 0) ? vA[j] : vB[j];
                                                    bnd[i] += 1;
                                                    bnd[j] += 1;
                                                }
                                                val = bra_elem(w[0], bnd[0], w[1], bnd[1], w[2], bnd[2]);
                                            }
                                            else if (cX == 2)
                                            {
                                                // (C,C)
                                                const double* w[3] = {Ek0[0], Ek0[1], Ek0[2]};
                                                int bnd[3] = {ketP[0], ketP[1], ketP[2]};
                                                if (i == j)
                                                {
                                                    w[i] = vCC[i];
                                                    bnd[i] += 2;
                                                }
                                                else
                                                {
                                                    w[i] = vC[i];
                                                    w[j] = vC[j];
                                                    bnd[i] += 1;
                                                    bnd[j] += 1;
                                                }
                                                val = ket_elem(w[0], bnd[0], w[1], bnd[1], w[2], bnd[2]);
                                            }
                                            else
                                            {
                                                // (A,C) or (B,C)
                                                val = mixed_elem(cX, i, j);
                                            }
                                            M[su * kSuper + sv] += weight * val;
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
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < i; ++j)
            M[i * kSuper + j] = M[j * kSuper + i];
    }
    {
        for (int i = 0; i < 3; ++i)
        {
            for (int sv = 0; sv < 9; ++sv)
            {
                double acc = 0.0;
                for (int cX = 0; cX < 3; ++cX)
                    acc += M[(cX * 3 + i) * kSuper + sv];
                M[(9 + i) * kSuper + sv] = -acc;
                M[sv * kSuper + (9 + i)] = -acc;
            }
        }
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                double acc = 0.0;
                for (int cX = 0; cX < 3; ++cX)
                    acc += M[(cX * 3 + i) * kSuper + (9 + j)];
                M[(9 + i) * kSuper + (9 + j)] = -acc;
            }
        }
    }
}

/// Adds Σ pair_factor(mult, i, j, k, l) ∂²(ij|kl) over the unique shell quartets.
/// @param density_bound Largest density element, for the Schwarz screen.
template <class PairFactor>
void accumulate_quartets(xt::xtensor<double, 2>& hess, const internal::IntegralView& integrals, double density_bound,
                         const PairFactor& pair_factor)
{
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_bpairs = static_cast<int>(bpl.pairs.size());
    const auto atom_of_block = [&](int block) { return integrals.shell_atom[bpl.blocks[block].ao_start]; };
    const double schwarz_tol = 1e-14;
    std::vector<HermitePair> hermite;
    hermite.reserve(bpl.pairs.size());
    for (const auto& pair : bpl.pairs)
        hermite.emplace_back(bpl.blocks[pair.si], bpl.blocks[pair.sj]);
    std::vector<xt::xtensor<double, 2>> hess_local(omp_get_max_threads(), xt::zeros<double>({3 * natm, 3 * natm}));

    // Scatter once per contracted shell quartet.
    const auto scatter = [](xt::xtensor<double, 2>& H, const std::array<int, 4>& atoms, const double* M) {
        for (int su = 0; su < kSuper; ++su)
        {
            const int row = 3 * atoms[su / 3] + su % 3;
            for (int sv = 0; sv < kSuper; ++sv)
                H(row, 3 * atoms[sv / 3] + sv % 3) += M[su * kSuper + sv];
        }
    };

#pragma omp parallel for schedule(dynamic)
    for (int left = 0; left < n_bpairs; ++left)
    {
        auto& Hl = hess_local[omp_get_thread_num()];
        std::vector<double> weights;
        std::vector<double> R_scratch;
        const auto& bra = bpl.pairs[left];
        const auto& BA = bpl.blocks[bra.si];
        const auto& BB = bpl.blocks[bra.sj];
        for (int right = 0; right <= left; ++right)
        {
            const auto& ket = bpl.pairs[right];
            if (bra.schwarz * ket.schwarz * density_bound < schwarz_tol)
                continue;
            const auto& BC = bpl.blocks[ket.si];
            const auto& BD = bpl.blocks[ket.sj];
            const int mult = (bra.si == bra.sj ? 1 : 2) * (ket.si == ket.sj ? 1 : 2) * (left == right ? 1 : 2);
            const std::array atoms{atom_of_block(bra.si), atom_of_block(bra.sj), atom_of_block(ket.si),
                                   atom_of_block(ket.sj)};
            if (atoms[0] == atoms[1] && atoms[0] == atoms[2] && atoms[0] == atoms[3])
                continue;
            weights.clear();
            for (int i = BA.ao_start; i < BA.ao_start + BA.n_cart; ++i)
                for (int j = BB.ao_start; j < BB.ao_start + BB.n_cart; ++j)
                    for (int k = BC.ao_start; k < BC.ao_start + BC.n_cart; ++k)
                        for (int l = BD.ao_start; l < BD.ao_start + BD.n_cart; ++l)
                            weights.push_back(pair_factor(mult, i, j, k, l));
            if (std::ranges::all_of(weights, [](double w) { return w == 0.; }))
                continue;
            double block[kSuper * kSuper] = {};
            quartet_second_derivatives(BA, BB, BC, BD, hermite[left], hermite[right], weights, block, R_scratch);
            scatter(Hl, atoms, block);
        }
    }

    for (const auto& Hl : hess_local)
        hess += Hl;

    ATV_DEBUG("[hessian] two_e second-derivative done blocks={} block_pairs={} ms={:.1f}", bpl.blocks.size(), n_bpairs,
              elapsed_ms(t_total));
}

double largest_element(const xt::xtensor<double, 2>& P, double bound)
{
    for (const double x : P)
        bound = std::max(bound, std::abs(x));
    return bound;
}

} // namespace

void accumulate_two_electron_hessian(xt::xtensor<double, 2>& hess, const internal::IntegralView& integrals,
                                     const xt::xtensor<double, 2>& P_total, double alpha_hf)
{
    if (alpha_hf < 0.0 || alpha_hf > 1.0 + 1e-14)
    {
        throw std::invalid_argument("accumulate_two_electron_hessian: alpha_hf = " + std::to_string(alpha_hf) +
                                    " outside [0, 1]");
    }
    xt::xtensor<double, 2> storage;
    const auto& total = internal::cartesian_density(integrals, P_total, storage);
    accumulate_quartets(hess, integrals, largest_element(total, 1.0), [&](int mult, int i, int j, int k, int l) {
        const double factor_J = 0.5 * mult * total(i, j) * total(k, l);
        const double factor_K =
            alpha_hf == 0.0 ? 0.0
                            : -0.25 * mult * 0.5 * alpha_hf * (total(i, k) * total(j, l) + total(j, k) * total(i, l));
        return factor_J + factor_K;
    });
}

void accumulate_two_electron_hessian_uhf(xt::xtensor<double, 2>& hess, const internal::IntegralView& integrals,
                                         const xt::xtensor<double, 2>& Pa, const xt::xtensor<double, 2>& Pb)
{
    xt::xtensor<double, 2> ca;
    xt::xtensor<double, 2> cb;
    const auto& a_cart = internal::cartesian_density(integrals, Pa, ca);
    const auto& b_cart = internal::cartesian_density(integrals, Pb, cb);
    const xt::xtensor<double, 2> total = a_cart + b_cart;
    const double bound = largest_element(b_cart, largest_element(a_cart, largest_element(total, 1.0)));
    accumulate_quartets(hess, integrals, bound, [&](int mult, int i, int j, int k, int l) {
        // ½ Σ P P ĵ − ½ Σ_σ P^σ P^σ k̂ (factor-1 spins).
        const double factor_J = 0.5 * mult * total(i, j) * total(k, l);
        const double factor_K = -0.5 * mult * 0.5 *
                                (a_cart(i, k) * a_cart(j, l) + a_cart(j, k) * a_cart(i, l) +
                                 b_cart(i, k) * b_cart(j, l) + b_cart(j, k) * b_cart(i, l));
        return factor_J + factor_K;
    });
}

} // namespace ATV::cpu::scf
