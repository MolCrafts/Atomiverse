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
using internal::gfn2::origin_shift_quad;
using internal::gfn2::rpoly_of;

void GFN2::Evaluation::integrals()
{
    S.fill(0.0);
    H0.fill(0.0);
    // A screened pair can have been nonzero at the preceding geometry.
    std::ranges::fill(dip, std::array<double, 3>{});
    std::ranges::fill(quad, std::array<double, 6>{});
    for (int a = 0; a < n_at; ++a)
    {
        const auto block = [&](int b, const Grad3& ai, const Grad3& aj, bool onsite) {
            for (int i = sh0[a]; i < sh0[a + 1]; ++i)
            {
                for (int j = sh0[b]; j < std::min(i + 1, sh0[b + 1]); ++j)
                    integral_pair(i, j, ai.data(), aj.data(), onsite);
            }
        };
        block(a, xyz[a], xyz[a], true);
        if (lattice)
        {
            lattice->row(a, 30., [&](const internal::Image& image) { block(image.atom, image.r, {}, false); });
        }
        else
        {
            for (const int b : molecule.lower(a))
                block(b, xyz[a], xyz[b], false);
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
    using Block = internal::MultipoleBlock<false>;
    Block block;
    block.contract(si, Ai, sj, Aj, r2);
    for (int u = 0; u < nai; ++u)
    {
        for (int v = 0; v < (ish == jsh ? u + 1 : naj); ++v)
        {
            const int mu = si.ao0 + u;
            const int nu = sj.ao0 + v;
            const auto& raw = block.ao[u][v];
            const double overlap = raw[Block::kOverlap];
            const auto* d = raw.data() + Block::kDipole;
            const auto* q = raw.data() + Block::kQuadrupole;
            S(mu, nu) += overlap;
            H0(mu, nu) += overlap * hij;
            S(nu, mu) = S(mu, nu);
            H0(nu, mu) = H0(mu, nu);
            const auto center = [&](std::size_t index, const double* origin) {
                double shifted[6];
                origin_shift_quad(q, d, origin, overlap, shifted);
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
