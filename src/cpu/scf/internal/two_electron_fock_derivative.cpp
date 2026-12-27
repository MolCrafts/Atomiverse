/// @file cpu/scf/internal/two_electron_fock_derivative.cpp
/// @brief Two-electron contributions to first nuclear derivatives of the Fock matrix.

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rys_eri.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <stdexcept>
#include <string>
#include <vector>

namespace ATV {
namespace cpu {
namespace scf {

void accumulate_two_electron_fock_derivative(
    xt::xtensor<double, 4>& dF, const internal::IntegralView& integrals,
    const xt::xtensor<double, 2>& P_total, double alpha_hf) {
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const int n = integrals.n_basis;
    if (alpha_hf < 0.0 || alpha_hf > 1.0 + 1e-14)
        throw std::invalid_argument(
            "accumulate_two_electron_fock_derivative: alpha_hf = "
            + std::to_string(alpha_hf) + " outside [0, 1]");

    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_blocks = static_cast<int>(bpl.blocks.size());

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

    const int nT =
#ifdef _OPENMP
        omp_get_max_threads();
#else
        1;
#endif
    std::vector<xt::xtensor<double, 4>> dF_local(
        nT, xt::zeros<double>({natm, 3, n, n}));

    ATV_DEBUG("[hessian] two_e fock-derivative start blocks={} basis={}",
              n_blocks, n);

    // Full ORDERED block-quartet enumeration: every AO quartet (ij|kl)
    // appears exactly once, so no permutational multiplicities are needed.
    // Coulomb feeds dJ(i,j) += P(k,l)·dg; exchange dK(i,k) −= ½·P(j,l)·dg
    // (closed-shell G = J − ½K contraction with the total density).
    // O(n_blocks⁴) without Schwarz screening — Hessian-assembly scale,
    // executed once per Hessian<RHF>::run() call.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        auto& dFl = dF_local[tid];
        const auto& BA = bpl.blocks[bi];
        std::vector<double> deriv(0);
        for (int bj = 0; bj < n_blocks; ++bj) {
            const auto& BB = bpl.blocks[bj];
            for (int bk = 0; bk < n_blocks; ++bk) {
                const auto& BC = bpl.blocks[bk];
                for (int bl = 0; bl < n_blocks; ++bl) {
                    const auto& BD = bpl.blocks[bl];
                    const int na = BA.n_cart, nb = BB.n_cart, nc = BC.n_cart,
                              nd = BD.n_cart;
                    const int block_n = na * nb * nc * nd;
                    const int atom_of[4] = {
                        block_to_atom[bi], block_to_atom[bj], block_to_atom[bk],
                        block_to_atom[bl]};

                    deriv.assign(static_cast<std::size_t>(4) * 3 * block_n,
                                 0.0);
                    for (int ctr = 0; ctr < 3; ++ctr)
                        native::rys_eri_block_deriv(
                            BA, BB, BC, BD, ctr,
                            deriv.data()
                                + static_cast<std::size_t>(ctr) * 3 * block_n);
                    // ∂/∂R_D = −(∂A + ∂B + ∂C).
                    for (int k = 0; k < 3 * block_n; ++k)
                        deriv[static_cast<std::size_t>(3) * 3 * block_n + k] =
                            -(deriv[k]
                              + deriv[static_cast<std::size_t>(1) * 3 * block_n
                                      + k]
                              + deriv[static_cast<std::size_t>(2) * 3 * block_n
                                      + k]);

                    for (int ia = 0; ia < na; ++ia) {
                        const int i = BA.ao_start + ia;
                        for (int ib = 0; ib < nb; ++ib) {
                            const int j = BB.ao_start + ib;
                            for (int ic = 0; ic < nc; ++ic) {
                                const int k = BC.ao_start + ic;
                                for (int id = 0; id < nd; ++id) {
                                    const int l = BD.ao_start + id;
                                    const int ao =
                                        ((ia * nb + ib) * nc + ic) * nd + id;
                                    const double pj = P_total(k, l);
                                    const double pk = P_total(j, l);
                                    for (int ctr = 0; ctr < 4; ++ctr) {
                                        const int X = atom_of[ctr];
                                        for (int ax = 0; ax < 3; ++ax) {
                                            const double dg =
                                                deriv[(static_cast<std::size_t>(
                                                           ctr)
                                                           * 3
                                                       + ax)
                                                          * block_n
                                                      + ao];
                                            if (dg == 0.0)
                                                continue;
                                            dFl(X, ax, i, j) += pj * dg;
                                            if (alpha_hf != 0.0)
                                                dFl(X, ax, i, k) -=
                                                    0.5 * alpha_hf * pk * dg;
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

    ATV_DEBUG("[hessian] two_e fock-derivative done ms={:.1f}",
              elapsed_ms(t_total));
}

void accumulate_two_electron_fock_derivative_uhf(
    xt::xtensor<double, 4>& dFa, xt::xtensor<double, 4>& dFb,
    const internal::IntegralView& integrals, const xt::xtensor<double, 2>& Pa,
    const xt::xtensor<double, 2>& Pb) {
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const int n = integrals.n_basis;
    const xt::xtensor<double, 2> P = Pa + Pb;

    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_blocks = static_cast<int>(bpl.blocks.size());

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

    const int nT =
#ifdef _OPENMP
        omp_get_max_threads();
#else
        1;
#endif
    std::vector<xt::xtensor<double, 4>> dFa_local(
        nT, xt::zeros<double>({natm, 3, n, n}));
    std::vector<xt::xtensor<double, 4>> dFb_local(
        nT, xt::zeros<double>({natm, 3, n, n}));

    ATV_DEBUG("[hessian] two_e fock-derivative UHF start blocks={} basis={}",
              n_blocks, n);

    // Full ordered block-quartet enumeration. Coulomb with total density;
    // exchange with factor-1 spin densities (F^σ = h + J[P] − K[P^σ]).
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        auto& dFal = dFa_local[tid];
        auto& dFbl = dFb_local[tid];
        const auto& BA = bpl.blocks[bi];
        std::vector<double> deriv(0);
        for (int bj = 0; bj < n_blocks; ++bj) {
            const auto& BB = bpl.blocks[bj];
            for (int bk = 0; bk < n_blocks; ++bk) {
                const auto& BC = bpl.blocks[bk];
                for (int bl = 0; bl < n_blocks; ++bl) {
                    const auto& BD = bpl.blocks[bl];
                    const int na = BA.n_cart, nb = BB.n_cart, nc = BC.n_cart,
                              nd = BD.n_cart;
                    const int block_n = na * nb * nc * nd;
                    const int atom_of[4] = {
                        block_to_atom[bi], block_to_atom[bj], block_to_atom[bk],
                        block_to_atom[bl]};

                    deriv.assign(static_cast<std::size_t>(4) * 3 * block_n,
                                 0.0);
                    for (int ctr = 0; ctr < 3; ++ctr)
                        native::rys_eri_block_deriv(
                            BA, BB, BC, BD, ctr,
                            deriv.data()
                                + static_cast<std::size_t>(ctr) * 3 * block_n);
                    for (int k = 0; k < 3 * block_n; ++k)
                        deriv[static_cast<std::size_t>(3) * 3 * block_n + k] =
                            -(deriv[k]
                              + deriv[static_cast<std::size_t>(1) * 3 * block_n
                                      + k]
                              + deriv[static_cast<std::size_t>(2) * 3 * block_n
                                      + k]);

                    for (int ia = 0; ia < na; ++ia) {
                        const int i = BA.ao_start + ia;
                        for (int ib = 0; ib < nb; ++ib) {
                            const int j = BB.ao_start + ib;
                            for (int ic = 0; ic < nc; ++ic) {
                                const int k = BC.ao_start + ic;
                                for (int id = 0; id < nd; ++id) {
                                    const int l = BD.ao_start + id;
                                    const int ao =
                                        ((ia * nb + ib) * nc + ic) * nd + id;
                                    const double pj = P(k, l);
                                    const double pka = Pa(j, l);
                                    const double pkb = Pb(j, l);
                                    for (int ctr = 0; ctr < 4; ++ctr) {
                                        const int X = atom_of[ctr];
                                        for (int ax = 0; ax < 3; ++ax) {
                                            const double dg =
                                                deriv[(static_cast<std::size_t>(
                                                           ctr)
                                                           * 3
                                                       + ax)
                                                          * block_n
                                                      + ao];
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

    ATV_DEBUG("[hessian] two_e fock-derivative UHF done ms={:.1f}",
              elapsed_ms(t_total));
}

} // namespace scf
} // namespace cpu
} // namespace ATV
