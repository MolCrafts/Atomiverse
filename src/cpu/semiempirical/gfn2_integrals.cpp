/// @file src/cpu/semiempirical/gfn2_integrals.cpp
/// @brief GFN2-xTB overlap, multipole integrals and core Hamiltonian.
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2Enscale;
using basis_data::kGfn2Wexp;
using internal::gfn2::primitive_ss;
using internal::gfn2::rpoly_of;
using internal::gfn2::traceless_quad;

namespace
{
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
} // namespace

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
} // namespace ATV::cpu::semiempirical
