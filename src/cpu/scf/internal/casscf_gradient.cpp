#include "atomiverse/cpu/scf/internal/casscf_gradient.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "exact_jk_contraction.h"

namespace ATV::cpu::scf::internal {
using Matrix = xt::xtensor<double, 2>;

double casscf_weight(const Matrix& P, const Matrix& D, int p, int q, int r,
                     int s, double active) {
    // Four equivalent centres times the 1/2 energy prefactor. The ket
    // permutation supplies the other exchange orientation.
    auto product = [&](int i, int j, int k, int l) {
        return D(i, j) * P(k, l) + P(i, j) * (D(k, l) - P(k, l));
    };
    return 2 * (active + product(p, q, r, s)) - product(p, r, q, s);
}

GradientResult casscf_gradient(CasscfCycle& c, const Matrix& D) {
    using exact_jk_detail::pair_index;
    using linalg::internal::gemm;
    const auto& pack = c.ints;
    if (pack.spherical() || pack.has_ecp || !pack.embed_charges.empty()
        || pack.solvent_eps > 0
        || std::any_of(pack.external_field.begin(), pack.external_field.end(),
                       [](double x) { return x != 0; }))
        throw std::invalid_argument(
            "CASSCF forces require isolated Cartesian all-electron integrals");
    if (c.rejected || !(c.residual() <= 1e-8) || !std::isfinite(c.e_cas))
        throw std::invalid_argument(
            "CASSCF forces require orbital stationarity within 1e-8 Ha");
    // DSYEVD overwrites H. Rebuild it only for a derivative request.
    const auto& ci = c.ci.ground;
    c.ci.assemble(c.h_eff, c.g_act, 0.0);
    // The constant shift cancels from the residual. Recover the electronic
    // eigenvalue by the Rayleigh quotient.
    const auto size = ci.c.size();
    std::vector<double> hc(size);
    for (size_t i = 0; i < size; ++i)
        hc[i] = std::inner_product(ci.c.begin(), ci.c.end(), &c.ci.matrix(i, 0),
                                   0.);
    const double norm =
        std::inner_product(ci.c.begin(), ci.c.end(), ci.c.begin(), 0.);
    const double energy =
        std::inner_product(ci.c.begin(), ci.c.end(), hc.begin(), 0.);
    double err = 0;
    for (size_t i = 0; i < size; ++i) {
        double r = hc[i] - energy * ci.c(i);
        err += r * r;
    }
    if (!(std::abs(norm - 1) < 1e-12 && err <= 1e-20))
        throw std::invalid_argument(
            "CASSCF forces require a normalized stationary CI root");

    const int n = pack.n_basis, m = c.n_mo, b = c.ncore, a = c.ncas, o = b + a;
    const auto& C = c.C;
    const int width = casscf_row_width(a);
    c.integrals.resize(m * width);
    c.packed_density.resize(a * width);
    c.fock.resize(c.mo->inactive.shape());
    casscf_fock(*c.mo, c.active_density, c.active_pair_density, b, c.integrals,
                c.packed_density, c.fock, true);
    // W = O sym(F) O^T. The overlap derivative is symmetric.
    Matrix tmp = xt::zeros<double>({n, o}), W = xt::zeros<double>({n, n}),
           P = xt::zeros<double>({n, n});
    gemm('N', 'N', o, n, o, 1, c.fock.data(), m, C.data(), m, 0, tmp.data(), o);
    gemm('T', 'N', n, n, o, 1, C.data(), m, tmp.data(), o, 0, W.data(), n);
    if (b)
        gemm('T', 'N', n, n, b, 2, C.data(), m, C.data(), m, 0, P.data(), n);

    // Transform the ket once. Symmetric AO products project out both
    // antisymmetric parts of Gamma. Keep only a single AO bra row per worker.
    const int pairs = n * (n + 1) / 2, aa = a * a;
    Matrix products = xt::zeros<double>({pairs, aa}),
           half = xt::zeros<double>({pairs, aa});
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j)
            for (int u = 0; u < a; ++u)
                for (int v = 0; v < a; ++v)
                    products(pair_index(i, j), u * a + v) =
                        0.5
                        * (C(i, b + u) * C(j, b + v)
                           + C(j, b + u) * C(i, b + v));
    gemm('T', 'N', aa, pairs, aa, 1, c.active_pair_density.data(), aa,
         products.data(), aa, 0, half.data(), aa);

    IntegralDerivPack d{pack};
    Matrix de = d.dV_nuc;
    const int atoms = pack.atoms.size();
    const ShellBlockPairList list{pack, 1e-14};
    std::vector<std::vector<std::pair<int, int>>> bras(atoms);
    for (const auto& pair : list.pairs) {
        auto add = [&](int i, int j) {
            bras[pack.shell_atom[list.blocks[i].ao_start]].emplace_back(i, j);
        };
        add(pair.si, pair.sj);
        if (pair.si != pair.sj)
            add(pair.sj, pair.si);
    }
#pragma omp parallel for schedule(dynamic)
    for (int atom = 0; atom < atoms; ++atom) {
        for (int ax = 0; ax < 3; ++ax)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    de(atom, ax) +=
                        D(i, j) * (d.dT(atom, ax, i, j) + d.dV(atom, ax, i, j))
                        - W(i, j) * d.dS(atom, ax, i, j);
        std::vector<double> deriv, rows;
        for (auto [bi, bj] : bras[atom]) {
            const auto& A = list.blocks[bi];
            const auto& B = list.blocks[bj];
            const int count = A.n_cart * B.n_cart;
            rows.resize(count * pairs);
            for (int ij = 0; ij < count; ++ij) {
                int p = A.ao_start + ij / B.n_cart,
                    q = B.ao_start + ij % B.n_cart;
                gemm('T', 'N', pairs, 1, aa, 1, half.data(), aa,
                     &products(pair_index(p, q), 0), aa, 0,
                     rows.data() + ij * pairs, pairs);
            }
            for (const auto& ket : list.pairs) {
                const auto& R = list.blocks[ket.si];
                const auto& S = list.blocks[ket.sj];
                const int stride = count * R.n_cart * S.n_cart;
                deriv.assign(3 * stride, 0.);
                native::rys_eri_block_deriv(A, B, R, S, 0, deriv.data());
                for (int ij = 0; ij < count; ++ij) {
                    int p = A.ao_start + ij / B.n_cart,
                        q = B.ao_start + ij % B.n_cart;
                    for (int k = 0; k < R.n_cart; ++k)
                        for (int l = 0; l < S.n_cart; ++l) {
                            int r = R.ao_start + k, s = S.ao_start + l;
                            double active = rows[ij * pairs + pair_index(r, s)];
                            double w = casscf_weight(P, D, p, q, r, s, active);
                            if (ket.si != ket.sj)
                                w += casscf_weight(P, D, p, q, s, r, active);
                            const int index =
                                (ij * R.n_cart + k) * S.n_cart + l;
                            for (int ax = 0; ax < 3; ++ax)
                                de(atom, ax) += w * deriv[ax * stride + index];
                        }
                }
            }
        }
    }
    return GradientResult{FromHartreeBohr{}, de, c.e_cas};
}
} // namespace ATV::cpu::scf::internal
