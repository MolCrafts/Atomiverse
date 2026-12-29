#include "atomiverse/cpu/scf/internal/casscf_gradient.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/casci_gradient.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/rys_eri_derivatives.h"
#include "exact_jk_contraction.h"

namespace ATV::cpu::scf::internal
{
using Matrix = xt::xtensor<double, 2>;

double casscf_weight(const Matrix& P, const Matrix& D, int p, int q, int r, int s, double active)
{
    // Four equivalent centres times the 1/2 energy prefactor. The ket
    // permutation supplies the other exchange orientation.
    auto product = [&](int i, int j, int k, int l) { return D(i, j) * P(k, l) + P(i, j) * (D(k, l) - P(k, l)); };
    return 2 * (active + product(p, q, r, s)) - product(p, r, q, s);
}

void complete_cas_fock(CasscfCycle& c)
{
    if (!c.mo || !std::isfinite(c.e_cas))
        throw std::invalid_argument("CAS forces require exact integrals and a finite energy");
    // DSYEVD overwrites H. Rebuild it only for a derivative request.
    const auto& ci = c.ci.ground;
    c.ci.assemble(c.h_eff, c.g_act, 0.0);
    // The constant shift cancels from the residual. Recover the electronic
    // eigenvalue by the Rayleigh quotient.
    const auto size = ci.c.size();
    std::vector<double> hc(size);
    for (size_t i = 0; i < size; ++i)
        hc[i] = std::inner_product(ci.c.begin(), ci.c.end(), &c.ci.matrix(i, 0), 0.);
    const double norm = std::inner_product(ci.c.begin(), ci.c.end(), ci.c.begin(), 0.);
    const double energy = std::inner_product(ci.c.begin(), ci.c.end(), hc.begin(), 0.);
    double err = 0;
    for (size_t i = 0; i < size; ++i)
    {
        double r = hc[i] - energy * ci.c(i);
        err += r * r;
    }
    if (!(std::abs(norm - 1) < 1e-12 && err <= 1e-20))
        throw std::invalid_argument("CAS forces require a normalized stationary CI root");

    const int width = casscf_row_width(c.ncas);
    c.integrals.resize(static_cast<std::size_t>(c.n_mo) * width);
    c.packed_density.resize(static_cast<std::size_t>(c.ncas) * width);
    c.fock.resize(c.mo->inactive().shape());
    casscf_fock(*c.mo, c.active_density, c.active_pair_density, c.ncore, c.integrals, c.packed_density, c.fock, true);
}

namespace
{
/// @brief Symmetrized products of two active orbitals over the AO pairs i >= j.
Matrix active_pair_products(const Matrix& C, int b, int a)
{
    using exact_jk_detail::pair_index;
    const int n = static_cast<int>(C.shape(0));
    Matrix products = xt::zeros<double>({n * (n + 1) / 2, a * a});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            for (int u = 0; u < a; ++u)
            {
                for (int v = 0; v < a; ++v)
                {
                    products(pair_index(i, j), u * a + v) =
                        0.5 * (C(i, b + u) * C(j, b + v) + C(j, b + u) * C(i, b + v));
                }
            }
        }
    }
    return products;
}
} // namespace

GradientResult casscf_gradient(CasscfCycle& c, const Matrix& D)
{
    using linalg::internal::gemm;
    const auto& pack = c.ints;
    if (pack.spherical() || pack.has_ecp || !pack.embed_charges.empty() || pack.solvent_eps > 0 ||
        std::ranges::any_of(pack.external_field, [](double x) { return x != 0; }))
        throw std::invalid_argument("CASSCF forces require isolated Cartesian all-electron integrals");
    if (c.rejected || !(c.residual() <= 1e-8) || !std::isfinite(c.e_cas))
        throw std::invalid_argument("CASSCF forces require orbital stationarity within 1e-8 Ha");
    complete_cas_fock(c);

    const int n = pack.n_basis;
    const int m = c.n_mo;
    const int b = c.ncore;
    const int a = c.ncas;
    const int o = b + a;
    const auto& C = c.C;
    // W = O sym(F) O^T. The overlap derivative is symmetric.
    Matrix tmp = xt::zeros<double>({n, o});
    Matrix W = xt::zeros<double>({n, n});
    gemm('N', 'N', o, n, o, 1, c.fock.data(), m, C.data(), m, 0, tmp.data(), o);
    gemm('T', 'N', n, n, o, 1, C.data(), m, tmp.data(), o, 0, W.data(), n);
    return contract_cas_gradient(c, D, W, nullptr);
}

GradientResult contract_cas_gradient(const CasscfCycle& c, const Matrix& D, const Matrix& W,
                                     const CasResponse* response)
{
    using exact_jk_detail::pair_index;
    using linalg::internal::gemm;
    const auto& pack = c.ints;
    const int n = pack.n_basis;
    const int m = c.n_mo;
    const int b = c.ncore;
    const int a = c.ncas;
    const auto& C = c.C;
    Matrix P = xt::zeros<double>({n, n});
    if (b)
        gemm('T', 'N', n, n, b, 2, C.data(), m, C.data(), m, 0, P.data(), n);

    // Transform the ket once. Symmetric AO products project out both
    // antisymmetric parts of Gamma. Keep only one bra shell pair per worker.
    const int pairs = n * (n + 1) / 2;
    const int aa = a * a;
    const Matrix products = active_pair_products(C, b, a);
    Matrix half = xt::zeros<double>({pairs, aa});
    gemm('T', 'N', aa, pairs, aa, 1, c.active_pair_density.data(), aa, products.data(), aa, 0, half.data(), aa);

    Matrix one = D;
    if (response)
        one += response->relaxed_change;
    IntegralDerivPack d{pack};
    Matrix de = d.dV_nuc;
    const int atoms = static_cast<int>(pack.atoms.size());
    const ShellBlockPairList list{pack, 1e-14};
#pragma omp parallel for schedule(dynamic)
    for (int atom = 0; atom < atoms; ++atom)
    {
        for (int ax = 0; ax < 3; ++ax)
        {
            // Each coordinate owns one contiguous row-major AO panel.
            const auto* kinetic = &d.dT(atom, ax, 0, 0);
            const auto* potential = &d.dV(atom, ax, 0, 0);
            const auto* overlap = &d.dS(atom, ax, 0, 0);
            for (std::size_t ij = 0; ij < one.size(); ++ij)
                de(atom, ax) += one.data()[ij] * (kinetic[ij] + potential[ij]) - W.data()[ij] * overlap[ij];
        }
    }
    // Visit each shell quartet once. Translation fixes the fourth centre.
    double* grad = de.data();
    const native::internal::RysDerivativePairs derivatives{list};
    const int blocks = static_cast<int>(list.pairs.size());
#pragma omp parallel reduction(+ : grad[ : 3 * atoms])
    {
        std::vector<double> deriv;
        std::vector<double> rows;
#pragma omp for schedule(dynamic)
        for (int left = 0; left < blocks; ++left)
        {
            const auto& bra = list.pairs[left];
            const int bi = bra.si;
            const int bj = bra.sj;
            const auto& A = list.blocks[bi];
            const auto& B = list.blocks[bj];
            const int count = A.n_cart * B.n_cart;
            rows.resize(static_cast<std::size_t>(count) * pairs);
            for (int ij = 0; ij < count; ++ij)
            {
                int p = A.ao_start + ij / B.n_cart;
                int q = B.ao_start + ij % B.n_cart;
                gemm('T', 'N', pairs, 1, aa, 1, half.data(), aa, &products(pair_index(p, q), 0), aa, 0,
                     rows.data() + static_cast<std::ptrdiff_t>(ij) * pairs, pairs);
            }
            for (int right = 0; right <= left; ++right)
            {
                const auto& ket = list.pairs[right];
                const auto& R = list.blocks[ket.si];
                const auto& S = list.blocks[ket.sj];
                const int stride = count * R.n_cart * S.n_cart;
                const int ia = pack.shell_atom[A.ao_start];
                const int ib = pack.shell_atom[B.ao_start];
                const int ir = pack.shell_atom[R.ao_start];
                const int is = pack.shell_atom[S.ao_start];
                if (ia == ib && ia == ir && ia == is)
                    continue;
                deriv.assign(std::size_t{9} * stride, 0.);
                derivatives.accumulate_abc(left, right, deriv.data(), deriv.data() + std::ptrdiff_t{3} * stride,
                                           deriv.data() + std::ptrdiff_t{6} * stride);
                // Undo the four-centre factor and average both exchange
                // orientations. Equal blocks already enumerate both AO orders.
                const double scale = (bi == bj ? 1 : 2) * (ket.si == ket.sj ? 1 : 2) * (left == right ? 1 : 2) / 8.;
                for (int ij = 0; ij < count; ++ij)
                {
                    int p = A.ao_start + ij / B.n_cart;
                    int q = B.ao_start + ij % B.n_cart;
                    for (int k = 0; k < R.n_cart; ++k)
                    {
                        for (int l = 0; l < S.n_cart; ++l)
                        {
                            int r = R.ao_start + k;
                            int s = S.ao_start + l;
                            double active = rows[static_cast<std::size_t>(ij) * pairs + pair_index(r, s)];
                            double weight =
                                casscf_weight(P, D, p, q, r, s, active) + casscf_weight(P, D, p, q, s, r, active);
                            if (response)
                                weight += casci_weight(*response, p, q, r, s) + casci_weight(*response, p, q, s, r);
                            const double w = scale * weight;
                            const int index = (ij * R.n_cart + k) * S.n_cart + l;
                            for (int ax = 0; ax < 3; ++ax)
                            {
                                const int h = ax * stride + index;
                                const double da = w * deriv[h];
                                const double db = w * deriv[h + 3 * stride];
                                const double dr = w * deriv[h + 6 * stride];
                                grad[3 * ia + ax] += da;
                                grad[3 * ib + ax] += db;
                                grad[3 * ir + ax] += dr;
                                grad[3 * is + ax] -= da + db + dr;
                            }
                        }
                    }
                }
            }
        }
    }
    return GradientResult{FromHartreeBohr{}, de, c.e_cas};
}
} // namespace ATV::cpu::scf::internal
