/// @file cpu/scf/internal/two_electron_fock_derivative.cpp
/// @brief Two-electron contributions to first nuclear derivatives of the Fock matrix.

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/rys_eri_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rys_eri.h"

#include <omp.h>

#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu::scf
{

namespace
{
// For J alone each canonical quartet updates two symmetric blocks. A
// diagonal shell pair contains both AO orders, a distinct pair only one.
void coulomb_derivative(xt::xtensor<double, 4>& f, const internal::IntegralView& pack, const xt::xtensor<double, 2>& p)
{
    const ShellBlockPairList list(pack, 1e-15);
    const native::internal::RysDerivativePairs derivatives(list);
    const auto& blocks = list.blocks;
    const int count = static_cast<int>(list.pairs.size());
    std::vector<xt::xtensor<double, 4>> partial(omp_get_max_threads(), xt::zeros<double>(f.shape()));
    std::vector<std::exception_ptr> failures(partial.size());
#pragma omp parallel
    {
        auto& local = partial[omp_get_thread_num()];
        std::vector<double> buffer;
#pragma omp for schedule(dynamic)
        for (int left = 0; left < count; ++left)
        {
            try
            {
                const auto& bra = list.pairs[left];
                const auto& a = blocks[bra.si];
                const auto& b = blocks[bra.sj];
                for (int right = 0; right <= left; ++right)
                {
                    const auto& ket = list.pairs[right];
                    const auto& c = blocks[ket.si];
                    const auto& d = blocks[ket.sj];
                    const int stride = a.n_cart * b.n_cart * c.n_cart * d.n_cart;
                    const std::array atoms{pack.shell_atom[a.ao_start], pack.shell_atom[b.ao_start],
                                           pack.shell_atom[c.ao_start], pack.shell_atom[d.ao_start]};
                    buffer.assign(std::size_t{9} * stride, 0.);
                    derivatives.accumulate_abc(left, right, buffer.data(), buffer.data() + std::ptrdiff_t{3} * stride,
                                               buffer.data() + std::ptrdiff_t{6} * stride);
                    for (int u = 0; u < stride; ++u)
                    {
                        int idx = u;
                        const int l = d.ao_start + idx % d.n_cart;
                        idx /= d.n_cart;
                        const int k = c.ao_start + idx % c.n_cart;
                        idx /= c.n_cart;
                        const int j = b.ao_start + idx % b.n_cart;
                        const int i = a.ao_start + idx / b.n_cart;
                        // Express center D by translation, including coincident centers.
                        for (int x = 0; x < 9; ++x)
                        {
                            const int atom = atoms[x / 3];
                            if (atom == atoms[3])
                                continue;
                            const double value = buffer[x * stride + u];
                            const auto update = [&](int m, int n, double scale) {
                                local(atom, x % 3, m, n) += scale * value;
                                local(atoms[3], x % 3, m, n) -= scale * value;
                            };
                            const double cd = (ket.si == ket.sj ? 1. : 2.) * p(k, l);
                            update(i, j, cd);
                            if (bra.si != bra.sj)
                                update(j, i, cd);
                            if (left == right)
                                continue;
                            const double ab = (bra.si == bra.sj ? 1. : 2.) * p(i, j);
                            update(k, l, ab);
                            if (ket.si != ket.sj)
                                update(l, k, ab);
                        }
                    }
                }
            }
            catch (...)
            {
                failures[omp_get_thread_num()] = std::current_exception();
            }
        }
    }
    for (std::size_t t = 0; t < partial.size(); ++t)
    {
        if (failures[t])
            std::rethrow_exception(failures[t]);
        f += partial[t];
    }
}
} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested loops over a shell quartet and its centers
void accumulate_two_electron_fock_derivative(xt::xtensor<double, 4>& dF, const internal::IntegralView& integrals,
                                             const xt::xtensor<double, 2>& P_total, double alpha_hf)
{
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const int n = integrals.n_basis;
    if (alpha_hf < 0.0 || alpha_hf > 1.0 + 1e-14)
    {
        throw std::invalid_argument("accumulate_two_electron_fock_derivative: alpha_hf = " + std::to_string(alpha_hf) +
                                    " outside [0, 1]");
    }

    if (alpha_hf == 0.)
    {
        coulomb_derivative(dF, integrals, P_total);
        return;
    }
    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_blocks = static_cast<int>(bpl.blocks.size());

    std::vector<int> block_to_atom(bpl.blocks.size(), -1);
    for (std::size_t b = 0; b < bpl.blocks.size(); ++b)
    {
        const auto& Bl = bpl.blocks[b];
        for (int a = 0; a < natm; ++a)
        {
            const double dx = Bl.center[0] - integrals.atoms[a].pos[0];
            const double dy = Bl.center[1] - integrals.atoms[a].pos[1];
            const double dz = Bl.center[2] - integrals.atoms[a].pos[2];
            if (dx * dx + dy * dy + dz * dz < 1e-20)
            {
                block_to_atom[b] = a;
                break;
            }
        }
    }

    const int nT = omp_get_max_threads();
    std::vector<xt::xtensor<double, 4>> dF_local(nT, xt::zeros<double>({natm, 3, n, n}));

    ATV_DEBUG("[hessian] two_e fock-derivative start blocks={} basis={}", n_blocks, n);

    // Full ORDERED block-quartet enumeration: every AO quartet (ij|kl)
    // appears exactly once, so no permutational multiplicities are needed.
    // Coulomb feeds dJ(i,j) += P(k,l)·dg; exchange dK(i,k) −= ½·P(j,l)·dg
    // (closed-shell G = J − ½K contraction with the total density).
    // O(n_blocks⁴) without Schwarz screening — Hessian-assembly scale,
    // executed once per Hessian<RHF>::run() call.
#pragma omp parallel for schedule(dynamic)
    for (int bi = 0; bi < n_blocks; ++bi)
    {
        const int tid = omp_get_thread_num();
        auto& dFl = dF_local[tid];
        const auto& BA = bpl.blocks[bi];
        std::vector<double> deriv(0);
        for (int bj = 0; bj < n_blocks; ++bj)
        {
            const auto& BB = bpl.blocks[bj];
            for (int bk = 0; bk < n_blocks; ++bk)
            {
                const auto& BC = bpl.blocks[bk];
                for (int bl = 0; bl < n_blocks; ++bl)
                {
                    const auto& BD = bpl.blocks[bl];
                    const int na = BA.n_cart;
                    const int nb = BB.n_cart;
                    const int nc = BC.n_cart;
                    const int nd = BD.n_cart;
                    const int block_n = na * nb * nc * nd;
                    const int atom_of[4] = {block_to_atom[bi], block_to_atom[bj], block_to_atom[bk], block_to_atom[bl]};

                    deriv.assign(static_cast<std::size_t>(4) * 3 * block_n, 0.0);
                    for (int ctr = 0; ctr < 3; ++ctr)
                    {
                        native::rys_eri_block_deriv(BA, BB, BC, BD, ctr,
                                                    deriv.data() + static_cast<std::size_t>(ctr) * 3 * block_n);
                    }
                    // ∂/∂R_D = −(∂A + ∂B + ∂C).
                    for (int k = 0; k < 3 * block_n; ++k)
                    {
                        deriv[static_cast<std::size_t>(3) * 3 * block_n + k] =
                            -(deriv[k] + deriv[static_cast<std::size_t>(1) * 3 * block_n + k] +
                              deriv[static_cast<std::size_t>(2) * 3 * block_n + k]);
                    }

                    for (int ia = 0; ia < na; ++ia)
                    {
                        const int i = BA.ao_start + ia;
                        for (int ib = 0; ib < nb; ++ib)
                        {
                            const int j = BB.ao_start + ib;
                            for (int ic = 0; ic < nc; ++ic)
                            {
                                const int k = BC.ao_start + ic;
                                for (int id = 0; id < nd; ++id)
                                {
                                    const int l = BD.ao_start + id;
                                    const int ao = ((ia * nb + ib) * nc + ic) * nd + id;
                                    const double pj = P_total(k, l);
                                    const double pk = P_total(j, l);
                                    for (int ctr = 0; ctr < 4; ++ctr)
                                    {
                                        const int X = atom_of[ctr];
                                        for (int ax = 0; ax < 3; ++ax)
                                        {
                                            const double dg =
                                                deriv[(static_cast<std::size_t>(ctr) * 3 + ax) * block_n + ao];
                                            if (dg == 0.0)
                                                continue;
                                            dFl(X, ax, i, j) += pj * dg;
                                            dFl(X, ax, i, k) -= 0.5 * alpha_hf * pk * dg;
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

    for (const auto& dFl : dF_local)
        dF += dFl;

    ATV_DEBUG("[hessian] two_e fock-derivative done ms={:.1f}", elapsed_ms(t_total));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested loops over a shell quartet and its centers
void accumulate_two_electron_fock_derivative_uhf(xt::xtensor<double, 4>& dFa, xt::xtensor<double, 4>& dFb,
                                                 const internal::IntegralView& integrals,
                                                 const xt::xtensor<double, 2>& Pa, const xt::xtensor<double, 2>& Pb)
{
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const int n = integrals.n_basis;
    const xt::xtensor<double, 2> P = Pa + Pb;

    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_blocks = static_cast<int>(bpl.blocks.size());

    std::vector<int> block_to_atom(bpl.blocks.size(), -1);
    for (std::size_t b = 0; b < bpl.blocks.size(); ++b)
    {
        const auto& Bl = bpl.blocks[b];
        for (int a = 0; a < natm; ++a)
        {
            const double dx = Bl.center[0] - integrals.atoms[a].pos[0];
            const double dy = Bl.center[1] - integrals.atoms[a].pos[1];
            const double dz = Bl.center[2] - integrals.atoms[a].pos[2];
            if (dx * dx + dy * dy + dz * dz < 1e-20)
            {
                block_to_atom[b] = a;
                break;
            }
        }
    }

    const int nT = omp_get_max_threads();
    std::vector<xt::xtensor<double, 4>> dFa_local(nT, xt::zeros<double>({natm, 3, n, n}));
    std::vector<xt::xtensor<double, 4>> dFb_local(nT, xt::zeros<double>({natm, 3, n, n}));

    ATV_DEBUG("[hessian] two_e fock-derivative UHF start blocks={} basis={}", n_blocks, n);

    // Full ordered block-quartet enumeration. Coulomb with total density;
    // exchange with factor-1 spin densities (F^σ = h + J[P] − K[P^σ]).
#pragma omp parallel for schedule(dynamic)
    for (int bi = 0; bi < n_blocks; ++bi)
    {
        const int tid = omp_get_thread_num();
        auto& dFal = dFa_local[tid];
        auto& dFbl = dFb_local[tid];
        const auto& BA = bpl.blocks[bi];
        std::vector<double> deriv(0);
        for (int bj = 0; bj < n_blocks; ++bj)
        {
            const auto& BB = bpl.blocks[bj];
            for (int bk = 0; bk < n_blocks; ++bk)
            {
                const auto& BC = bpl.blocks[bk];
                for (int bl = 0; bl < n_blocks; ++bl)
                {
                    const auto& BD = bpl.blocks[bl];
                    const int na = BA.n_cart;
                    const int nb = BB.n_cart;
                    const int nc = BC.n_cart;
                    const int nd = BD.n_cart;
                    const int block_n = na * nb * nc * nd;
                    const int atom_of[4] = {block_to_atom[bi], block_to_atom[bj], block_to_atom[bk], block_to_atom[bl]};

                    deriv.assign(static_cast<std::size_t>(4) * 3 * block_n, 0.0);
                    for (int ctr = 0; ctr < 3; ++ctr)
                    {
                        native::rys_eri_block_deriv(BA, BB, BC, BD, ctr,
                                                    deriv.data() + static_cast<std::size_t>(ctr) * 3 * block_n);
                    }
                    for (int k = 0; k < 3 * block_n; ++k)
                    {
                        deriv[static_cast<std::size_t>(3) * 3 * block_n + k] =
                            -(deriv[k] + deriv[static_cast<std::size_t>(1) * 3 * block_n + k] +
                              deriv[static_cast<std::size_t>(2) * 3 * block_n + k]);
                    }

                    for (int ia = 0; ia < na; ++ia)
                    {
                        const int i = BA.ao_start + ia;
                        for (int ib = 0; ib < nb; ++ib)
                        {
                            const int j = BB.ao_start + ib;
                            for (int ic = 0; ic < nc; ++ic)
                            {
                                const int k = BC.ao_start + ic;
                                for (int id = 0; id < nd; ++id)
                                {
                                    const int l = BD.ao_start + id;
                                    const int ao = ((ia * nb + ib) * nc + ic) * nd + id;
                                    const double pj = P(k, l);
                                    const double pka = Pa(j, l);
                                    const double pkb = Pb(j, l);
                                    for (int ctr = 0; ctr < 4; ++ctr)
                                    {
                                        const int X = atom_of[ctr];
                                        for (int ax = 0; ax < 3; ++ax)
                                        {
                                            const double dg =
                                                deriv[(static_cast<std::size_t>(ctr) * 3 + ax) * block_n + ao];
                                            if (dg == 0.0)
                                                continue;
                                            dFal(X, ax, i, j) += pj * dg;
                                            dFbl(X, ax, i, j) += pj * dg;
                                            dFal(X, ax, i, k) -= pka * dg;
                                            dFbl(X, ax, i, k) -= pkb * dg;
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

    for (const auto& dFl : dFa_local)
        dFa += dFl;
    for (const auto& dFl : dFb_local)
        dFb += dFl;

    ATV_DEBUG("[hessian] two_e fock-derivative UHF done ms={:.1f}", elapsed_ms(t_total));
}

} // namespace ATV::cpu::scf
